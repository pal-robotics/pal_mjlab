"""Pictures that reach the policy some time after they were taken."""

import pytest
import torch
from mjlab.tasks.registry import load_env_cfg
from pal_mjlab.tasks.manipulation.packing import CAMERA_TASK
from pal_mjlab.tasks.manipulation.packing.camera import PackingCameraCfg
from pal_mjlab.tasks.manipulation.packing.hardening import Hardening
from pal_mjlab.tasks.manipulation.packing.late import LatePictures

PERIOD = 5
"""Control steps of 0.02 s from one picture to the next."""


def _picture(robots: torch.Tensor, step: int) -> torch.Tensor:
  """A picture of one pixel that tells when it was taken."""
  return torch.full((len(robots), 1), step, dtype=torch.uint8)


def _go_on(late: LatePictures) -> None:
  for _ in range(4):  # the physics steps of a control step
    late.wait(0.005)


def _run(delays: list[float], steps: int) -> tuple[torch.Tensor, torch.Tensor]:
  """Which picture each robot has, and whether it is new, (steps, robots) each."""
  everyone, delay = torch.arange(len(delays)), torch.tensor(delays)
  late = LatePictures(len(delays), (1,), most=3, device="cpu")
  seen, new = [], []
  for step in range(steps):
    if step % PERIOD == 0:
      late.send(_picture(everyone, step), everyone, delay)
    late.receive()
    seen.append(late.seen[:, 0].clone().long())
    new.append(late.new.clone())
    _go_on(late)
  return torch.stack(seen), torch.stack(new)


@pytest.mark.parametrize(
  ("delay", "steps_late"), [(0.0, 0), (0.05, 3), (0.06, 3), (0.1, 5), (0.2, 10)]
)
def test_a_picture_comes_in_at_the_first_step_after_its_delay(
  delay, steps_late
) -> None:
  seen, new = _run([delay], 40)
  for step in range(40):
    newest = (step - steps_late) // PERIOD * PERIOD
    assert seen[step, 0] == max(newest, 0), step
    due = step - steps_late
    assert new[step, 0] == (step == 0 or (due > 0 and due % PERIOD == 0)), step


def test_every_robot_waits_for_its_own_pictures() -> None:
  together, _ = _run([0.0, 0.05, 0.2], 40)
  for robot, delay in enumerate([0.0, 0.05, 0.2]):
    assert torch.equal(together[:, robot], _run([delay], 40)[0][:, 0])


def test_a_new_episode_begins_with_its_own_picture() -> None:
  everyone, delay = torch.arange(2), torch.full((2,), 0.1)
  late = LatePictures(2, (1,), most=3, device="cpu")
  for step in range(0, 10):
    if step % PERIOD == 0:
      late.send(_picture(everyone, step), everyone, delay)
    late.receive()
    _go_on(late)
  # The picture of step 5 is under way to both, and would come in now.
  someone = torch.tensor([1])
  late.forget(someone)
  late.send(_picture(someone, 100), someone, delay[:1])
  late.receive()
  assert late.seen[:, 0].tolist() == [5, 100]
  assert late.new.tolist() == [True, True]
  for _ in range(12):
    _go_on(late)
    late.receive()
    assert late.seen[1, 0] == 100 and not late.new[1]


def test_looking_twice_changes_nothing() -> None:
  everyone, delay = torch.arange(1), torch.tensor([0.04])
  once, twice = (LatePictures(1, (1,), most=3, device="cpu") for _ in range(2))
  for step in range(30):
    for late, times in ((once, 1), (twice, 2)):
      for _ in range(times):
        if step % PERIOD == 0:
          late.send(_picture(everyone, step), everyone, delay)
        late.receive()
    assert torch.equal(once.seen, twice.seen) and torch.equal(once.new, twice.new)
    _go_on(once)
    _go_on(twice)


def test_only_the_training_gets_late_pictures() -> None:
  ranges = Hardening()
  camera = load_env_cfg(CAMERA_TASK).scene.sensors[0]
  assert (camera.delay, camera.delay_spread) == (
    ranges.image_delay,
    ranges.image_delay_spread,
  )
  assert ranges.image_delay[0] == 0, "else it may come to rely on a delay"
  assert ranges.image_delay_spread > 0
  camera = load_env_cfg(CAMERA_TASK, play=True).scene.sensors[0]
  assert (camera.delay, camera.delay_spread) == ((0.0, 0.0), 0.0)


def test_pictures_may_not_overtake_each_other() -> None:
  with pytest.raises(ValueError, match="overtake"):
    PackingCameraCfg(delay=(0.1, 0.2), delay_spread=0.05).build()
