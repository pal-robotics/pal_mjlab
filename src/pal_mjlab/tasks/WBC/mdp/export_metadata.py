"""WBC export metadata shared by the WBC runner and the SuperMimic WBC command.

``reference_joint_names``: the joints of the policy's ``ref_joint_pos`` / ``ref_joint_vel``
observations, in the order they are observed, so that the robot builds those terms from a
reference without guessing which joints they hold. ``reference_body_names`` (written next
to it) are the bodies of the reference the policy tracks.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

REFERENCE_JOINT_TERMS = ("ref_joint_pos", "ref_joint_vel")


def reference_joint_names(env: ManagerBasedRlEnv, groups: Iterable[str]) -> list[str]:
  """The joints of the reference joint terms of the observation ``groups`` (the policy's).

  Both terms index the reference, which holds every robot joint in the robot's order, by
  their ``asset_cfg`` joints; the names are those joints in that order.

  Raises ValueError if the groups have no reference joint term, if two of them hold
  different joints, or if a term's size is not its number of joints.
  """
  groups = tuple(groups)
  om = env.observation_manager
  found: dict[str, list[str]] = {}
  for group in groups:
    for name, dims in zip(om.active_terms[group], om.group_obs_term_dim[group], strict=True):
      if name not in REFERENCE_JOINT_TERMS:
        continue
      cfg = om.get_term_cfg(group, name)
      asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
      robot_joints = list(env.scene[asset_cfg.name].joint_names)
      ids = asset_cfg.joint_ids
      joints = robot_joints[ids] if isinstance(ids, slice) else [robot_joints[i] for i in ids]
      steps = max(cfg.history_length, 1)
      if dims[-1] // steps != len(joints):
        raise ValueError(
          f"Observation '{group}/{name}' has size {dims[-1] // steps} but "
          f"{len(joints)} joints: cannot name them for the export."
        )
      found[f"{group}/{name}"] = joints
  if not found:
    raise ValueError(f"No {REFERENCE_JOINT_TERMS} observation in the groups {list(groups)}.")
  first, *others = found.values()
  if any(joints != first for joints in others):
    raise ValueError(f"The reference joint terms hold different joints: {found}.")
  return first
