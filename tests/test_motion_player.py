"""The motions of a library are played through the action that a policy would use."""

import json

import numpy as np
import pytest
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from pal_mjlab.tasks.manipulation.mdp.controller import (
  STORED_CONTROLLERS,
  WholeBodyController,
)
from pal_mjlab.tasks.manipulation.mdp.motions import MotionPlayer
from test_upper_body_action import standing_env_cfg

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)

FRAMES = 60


def make_library(folder) -> dict[str, np.ndarray]:
  """Two clips from the controller's pose, with its joints in another order."""
  controller = WholeBodyController("wbc_v2009")
  joints = sorted(controller.joint_names)
  default = np.array([controller.default_joint_pos[name] for name in joints])
  clips = {}
  for name, joint, height in (
    ("lift", "arm_left_4_joint", 0.9),
    ("turn", "pelvis_2_joint", 0.8),
  ):
    clip = np.tile(default, (FRAMES, 1)).astype(np.float32)
    clip[:, joints.index(joint)] += 0.3 + 0.2 * np.linspace(0, 1, FRAMES)
    moved = [j for j in controller.goal_joint_names if j != "pelvis_1_joint"]
    order = [joints.index(j) for j in moved]
    clips[name] = np.column_stack([clip[:, order], np.full(FRAMES, height)])
    clips[f"{name} as stored"] = clip
  np.save(
    folder / "joint_pos.npy", np.concatenate([clips[f"{n} as stored"] for n in CLIPS])
  )
  height = np.concatenate([clips[name][:, -1] for name in CLIPS])
  np.save(folder / "root_pos_w.npy", np.outer(height, [0, 0, 1]).astype(np.float32))
  np.save(folder / "motion_ends.npy", np.array([FRAMES, 2 * FRAMES]))
  (folder / "joint_names.json").write_text(json.dumps(joints))
  (folder / "motion_names.json").write_text(json.dumps(CLIPS))
  return clips


CLIPS = ["lift", "turn"]


@pytest.fixture(scope="module")
def env():
  env = ManagerBasedRlEnv(standing_env_cfg(), get_test_device())
  yield env
  env.close()


def _targets_while(player, env, steps: int) -> np.ndarray:
  term, targets = env.action_manager.get_term("upper_body"), []
  for _ in range(steps):
    env.step(player(None))
    targets.append(term.target.cpu().numpy().copy())
  return np.stack(targets, 1)


def _start_of(clip: np.ndarray, targets: np.ndarray) -> int:
  """The step at which the targets begin to go through all of the clip."""
  far = [
    np.abs(targets[at : at + len(clip)] - clip).max()
    for at in range(len(targets) - len(clip))
  ]
  assert min(far) < 1e-3
  return int(np.argmin(far))


def test_it_goes_to_each_clip_and_plays_all_of_it(tmp_path, env) -> None:
  clips = make_library(tmp_path)
  env.reset()
  player = MotionPlayer(env, tmp_path)

  first, second = _targets_while(player, env, 400)

  assert 0 < _start_of(clips["lift"], first) < _start_of(clips["turn"], first)
  # The second robot starts with the second clip, and then plays the first.
  assert 0 < _start_of(clips["turn"], second) < _start_of(clips["lift"], second)
  assert env.scene["robot"].data.projected_gravity_b[:, 2].max() < -0.99


def test_it_goes_to_a_clip_at_half_speed_at_most(tmp_path, env) -> None:
  make_library(tmp_path)
  env.reset()
  before = env.action_manager.get_term("upper_body").target.cpu().numpy()

  targets = _targets_while(MotionPlayer(env, tmp_path), env, 10)

  steps = np.diff(targets, axis=1, prepend=before[:, None])
  assert np.abs(steps[..., :-1]).max() == pytest.approx(0.02, abs=1e-4)


def test_it_plays_only_the_clips_asked_for(tmp_path, env) -> None:
  clips = make_library(tmp_path)
  env.reset()
  player = MotionPlayer(env, tmp_path, clips=("turn",))

  for targets in _targets_while(player, env, 250):
    _start_of(clips["turn"], targets)
  assert player.playing == ["turn", "turn"]

  with pytest.raises(ValueError, match="wave.*lift, turn"):
    MotionPlayer(env, tmp_path, clips=("wave",))


def test_it_plays_the_clips_from_another_height(tmp_path, env) -> None:
  clips = make_library(tmp_path)
  env.reset()

  targets = _targets_while(MotionPlayer(env, tmp_path, height=0.7), env, 250)[0]

  lift = clips["lift"].copy()
  lift[:, -1] = 0.7
  assert _start_of(lift, targets) > 0
  assert env.scene["robot"].data.root_link_pos_w[0, 2].item() == pytest.approx(
    0.7, abs=0.03
  )


def test_a_reset_starts_over_with_the_first_clip(tmp_path, env) -> None:
  clips = make_library(tmp_path)
  env.reset()
  player = MotionPlayer(env, tmp_path)
  _targets_while(player, env, 160)
  assert player.playing == ["turn", "lift"]

  env.reset()

  again = _targets_while(player, env, 100)[0]
  assert _start_of(clips["lift"], again) < 40
