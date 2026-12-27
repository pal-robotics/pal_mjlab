"""A made-up second task, which holds a hand over the box: made of the same scenarios as packing,
and of nothing from packing itself."""

import subprocess
import sys

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import joint_pos_rel, time_out
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sim import SimulationCfg
from pal_mjlab.robots.pal_kangaroo.pal_pro_gripper import grasping_solver_cfg
from pal_mjlab.tasks.manipulation.mdp.actions import UpperBodyActionCfg
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.scenarios import LIBRARY
from pal_mjlab.tasks.manipulation.scenarios.places import facts, places
from pal_mjlab.tasks.manipulation.scenarios.scene import scene_cfg, scene_events
from test_eurobox import unpainted

HAND = "gripper_left_grasping_link"


def _way(env) -> torch.Tensor:
  """(n, 3) from the left hand to 10 cm over the box's upper side."""
  robot, box = env.scene["robot"].data, env.scene["box"].data.root_link_pos_w
  hand = env.scene["robot"].find_bodies(HAND)[0][0]
  goal = box + torch.nn.functional.pad(facts(env)["box_half"][:, 2:] + 0.1, (2, 0))
  return goal - robot.body_link_pos_w[:, hand]


def _near(env) -> torch.Tensor:
  return torch.exp(-_way(env).norm(dim=1) / 0.3)


def hover_env_cfg(scenarios, robots: int) -> ManagerBasedRlEnvCfg:
  terms = {
    "joints": ObservationTermCfg(func=joint_pos_rel),
    "way": ObservationTermCfg(func=_way),
  }
  return ManagerBasedRlEnvCfg(
    scene=scene_cfg(robots, scenarios),
    observations={"actor": ObservationGroupCfg(terms)},
    actions={"upper_body": UpperBodyActionCfg()},
    events=scene_events(scenarios),
    rewards={"near": RewardTermCfg(func=_near, weight=1.0)},
    terminations={"time_out": TerminationTermCfg(func=time_out, time_out=True)},
    sim=SimulationCfg(nconmax=80, njmax=400, mujoco=grasping_solver_cfg()),
    decimation=4,
    episode_length_s=5.0,
  )


@pytest.mark.skipif(not STORED_CONTROLLERS.is_dir(), reason="needs a controller")
def test_it_runs_in_every_scenario_of_the_library() -> None:
  with unpainted():
    env = ManagerBasedRlEnv(hover_env_cfg(LIBRARY, 4), "cpu")
  env.reset(seed=0)
  assert places(env).which.unique().tolist() == list(range(len(LIBRARY)))
  for _ in range(10):
    seen, reward, *_ = env.step(torch.zeros((4, env.action_manager.total_action_dim)))
  assert seen["actor"].isfinite().all() and (reward > 0).all()
  env.close()


def test_scenarios_do_not_need_the_packing_task() -> None:
  """Not even by a detour: they are imported where there is no such package."""
  code = """
import sys
sys.modules["pal_mjlab.tasks.manipulation.packing"] = None
sys.modules["pal_mjlab.tasks"] = type(sys)("pal_mjlab.tasks")
import pal_mjlab
sys.modules["pal_mjlab.tasks"].__path__ = [pal_mjlab.__path__[0] + "/tasks"]
from pal_mjlab.tasks.manipulation.scenarios import LIBRARY, background, scene
assert LIBRARY
"""
  done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
  assert done.returncode == 0, done.stderr[-2000:]
