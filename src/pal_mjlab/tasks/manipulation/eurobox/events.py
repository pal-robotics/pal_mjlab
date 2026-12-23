"""How different one euro box looks from the next."""

from typing import TYPE_CHECKING

import torch
from mjlab.managers.event_manager import requires_model_fields

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_INTO_THE_WALL = 0.0012
"""Metres. The wall is 2.5 mm thick, and the paper 0.2 mm."""


def eurobox_materials(entity_name: str) -> dict[str, str]:
  """What `randomize_look` may change: any blue, any wear, and any of the labels."""
  return {
    f"{entity_name}/{part}": f"{entity_name}/{part}_.*" for part in ("plastic", "label")
  }


@requires_model_fields("geom_pos")
def randomize_label(
  env: "ManagerBasedRlEnv",
  env_ids: torch.Tensor | None,
  sensor_name: str,
  entity_name: str,
  share: float = 0.7,
) -> None:
  """Reset event: this share of the crates has a label. The others hide it in their wall."""
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  if len(env_ids) == 0:
    return
  crate = env.scene[entity_name]
  label = crate.indexing.geom_ids[crate.find_geoms("label")[0][0]]
  hidden = env.scene[sensor_name].dice.roll(env_ids, 1)[:, 0] >= share
  place = env.sim.get_default_field("geom_pos")[label].repeat(len(env_ids), 1)
  place[:, 0] += _INTO_THE_WALL * hidden  # it is on the side that faces -x
  env.sim.model.geom_pos[env_ids, label] = place
