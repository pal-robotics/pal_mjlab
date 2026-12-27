"""What a real robot may do differently, and that the camera policy trains with it."""

from dataclasses import asdict

import mujoco
import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from pal_mjlab.photoreal.randomize import VARIED
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing import CAMERA_TASK, TASK
from pal_mjlab.tasks.manipulation.packing.hardening import (
  HARDER_LOOK,
  Hardening,
  hardening_events,
)
from pal_mjlab.tasks.manipulation.scenarios.table import Table
from test_eurobox import unpainted

ROBOTS = 32
RANGES = Hardening()


@pytest.fixture(scope="module")
def env():
  if not STORED_CONTROLLERS.is_dir():
    pytest.skip("needs pal_kangaroo_policies")
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = ROBOTS
  cfg.events |= hardening_events(RANGES, [Table()])
  with unpainted():
    env = ManagerBasedRlEnv(cfg, get_test_device())
  yield env
  env.close()


def _named(env, kind: mujoco.mjtObj, number: int, part: str) -> list[int]:
  names = [mujoco.mj_id2name(env.sim.mj_model, kind, i) or "" for i in range(number)]
  return [i for i, name in enumerate(names) if part in name]


def _spreads(values: torch.Tensor, low: float, high: float) -> bool:
  """Whether the robots use most of a range and never leave it."""
  within = (values >= low - 1e-5).all() and (values <= high + 1e-5).all()
  return bool(within and values.max() - values.min() > 0.7 * (high - low))


def test_every_robot_has_motors_of_its_own(env) -> None:
  model, wanted = env.sim.model, env.sim.mj_model
  arms = _named(env, mujoco.mjtObj.mjOBJ_ACTUATOR, wanted.nu, "arm_")
  usual = torch.tensor(wanted.actuator_gainprm[arms, 0], device=env.device).float()
  assert _spreads(model.actuator_gainprm[:, arms, 0] / usual, *RANGES.stiffness)
  usual = torch.tensor(wanted.actuator_biasprm[arms, 2], device=env.device).float()
  assert _spreads(model.actuator_biasprm[:, arms, 2] / usual, *RANGES.damping)
  # A position motor whose two terms differ would pull towards a wrong place.
  pull, hold = model.actuator_gainprm[:, arms, 0], model.actuator_biasprm[:, arms, 1]
  assert torch.allclose(pull, -hold)


def test_the_box_slides_differently_on_every_table(env) -> None:
  model = env.sim.mj_model
  box, table = (model.geom(name).id for name in ("box/box", "table/top"))
  assert model.geom_priority[box] == model.geom_priority[table]  # so the greater counts
  between = env.sim.model.geom_friction[:, [box, table], 0].amax(1)
  assert _spreads(between, *RANGES.box_friction)
  env.reset()
  assert torch.equal(env.sim.model.geom_friction[:, [box, table], 0].amax(1), between)


def test_the_grip_stays_as_it_was(env) -> None:
  fingers = _named(env, mujoco.mjtObj.mjOBJ_GEOM, env.sim.mj_model.ngeom, "fingertip")
  touching = [g for g in fingers if env.sim.mj_model.geom_contype[g]]
  assert touching
  assert env.sim.model.geom_friction[:, touching, 0].unique().tolist() == [
    pytest.approx(0.9)
  ]


def test_robots_are_pushed_now_and_then(env) -> None:
  env.reset()
  still = torch.zeros((ROBOTS, env.action_manager.total_action_dim), device=env.device)
  robot, jumps = env.scene["robot"], []
  before = robot.data.root_link_vel_w[:, :2].clone()
  for _ in range(round(RANGES.push_every[1] / env.step_dt) + 1):
    env.step(still)
    now = robot.data.root_link_vel_w[:, :2].clone()
    jumps.append((now - before).norm(dim=1))
    before = now
  assert (torch.stack(jumps).amax(0) > 0.2 * RANGES.push).float().mean() > 0.8


def test_only_the_training_from_images_is_hardened() -> None:
  names = set(hardening_events(RANGES, [Table()]))
  assert names <= set(load_env_cfg(CAMERA_TASK).events)
  assert not names & set(load_env_cfg(CAMERA_TASK, play=True).events)
  assert not names & set(load_env_cfg(TASK).events)


def test_the_harder_look_holds_the_usual_one() -> None:
  usual, harder = asdict(VARIED), asdict(HARDER_LOOK)
  for name, value in usual.items():
    if isinstance(value, tuple):
      assert harder[name][0] <= value[0] and harder[name][1] >= value[1], name
  assert load_env_cfg(CAMERA_TASK).events["look"].params["ranges"] == HARDER_LOOK
  assert "ranges" not in load_env_cfg(CAMERA_TASK, play=True).events["look"].params
