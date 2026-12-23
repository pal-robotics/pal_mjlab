"""The packing scene on its controller, without a camera, for the tests."""

from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import joint_pos_rel, time_out
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from pal_mjlab.tasks.manipulation.mdp.actions import UpperBodyActionCfg
from pal_mjlab.tasks.manipulation.packing.scene import (
  PackingRanges,
  packing_events,
  packing_scene_cfg,
  packing_sim_cfg,
)
from test_eurobox import unpainted


def packing_env_cfg(
  num_envs: int, ranges: PackingRanges | None = None
) -> ManagerBasedRlEnvCfg:
  return ManagerBasedRlEnvCfg(
    scene=packing_scene_cfg(num_envs),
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
    events=packing_events(ranges or PackingRanges()),
    terminations={"time_out": TerminationTermCfg(func=time_out, time_out=True)},
    sim=packing_sim_cfg(),
    decimation=4,
    episode_length_s=60.0,
  )


def make_packing_env(
  num_envs: int, ranges: PackingRanges | None = None
) -> ManagerBasedRlEnv:
  with unpainted():
    return ManagerBasedRlEnv(packing_env_cfg(num_envs, ranges), get_test_device())
