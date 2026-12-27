"""The packing scene at the table on its controller, without a camera, for the tests."""

import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import joint_pos_rel, time_out
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from pal_mjlab.tasks.manipulation.mdp.actions import UpperBodyActionCfg
from pal_mjlab.tasks.manipulation.packing.scene import (
  packing_scene_cfg,
  packing_sim_cfg,
)
from pal_mjlab.tasks.manipulation.scenarios.places import places
from pal_mjlab.tasks.manipulation.scenarios.scene import arrange, build, scene_events
from pal_mjlab.tasks.manipulation.scenarios.table import Table, TableRanges
from test_eurobox import unpainted


def packing_env_cfg(
  num_envs: int, ranges: TableRanges | None = None
) -> ManagerBasedRlEnvCfg:
  table = Table(ranges)
  return ManagerBasedRlEnvCfg(
    scene=packing_scene_cfg(num_envs, [table]),
    observations={
      "all": ObservationGroupCfg(terms={"q": ObservationTermCfg(func=joint_pos_rel)})
    },
    actions={
      "upper_body": UpperBodyActionCfg(),
      "grippers": JointPositionActionCfg(
        entity_name="robot",
        actuator_names=("gripper_.*_finger_joint",),
        use_default_offset=True,
      ),
    },
    events=scene_events([table]),
    terminations={"time_out": TerminationTermCfg(func=time_out, time_out=True)},
    sim=packing_sim_cfg(),
    decimation=4,
    episode_length_s=60.0,
  )


def make_packing_env(
  num_envs: int, ranges: TableRanges | None = None
) -> ManagerBasedRlEnv:
  with unpainted():
    return ManagerBasedRlEnv(packing_env_cfg(num_envs, ranges), get_test_device())


def layout_at_the_table(env: ManagerBasedRlEnv) -> dict[str, torch.Tensor]:
  """A copy of the layout of every robot."""
  return {name: value.clone() for name, value in places(env).layouts["table"].items()}


def draw_again(env: ManagerBasedRlEnv, ranges: TableRanges) -> None:
  """Another table, box and crate for every robot."""
  [table] = places(env).scenarios
  arrange(env, None, table, ranges)


def build_at_the_table(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  layout: dict[str, torch.Tensor],
  box: torch.Tensor,
  crate: torch.Tensor,
) -> None:
  build(env, env_ids, layout, {"box": box, "crate": crate})
