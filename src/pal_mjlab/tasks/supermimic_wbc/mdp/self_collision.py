"""Self-collisions from geometry, as a single definition (``@imaginable``).

The WBC task penalizes the self-contacts a contact sensor finds; a predicted state has no
contacts. As the velocity task made its knee-ground contact geometric
(``links_touch_ground``), the contacts here come from FK: the distance between each pair
of the robot's collision capsules that MuJoCo collides (the closest distance between their
axis segments, minus their radii), smoothed into a contact probability. Exact for capsules;
pairs with another geom type (e.g. the grippers' finger meshes) are left out.
"""

from __future__ import annotations

import itertools

import mujoco
import numpy as np
import torch
from mjlab.utils.lab_api.math import quat_apply, quat_mul

from pal_mjlab.rl.supermimic.imagination import Batch, imaginable

__all__ = ["self_collision_capsule_pairs", "self_collision_cost"]

_CAPSULE = mujoco.mjtGeom.mjGEOM_CAPSULE


def self_collision_capsule_pairs(
  model: mujoco.MjModel, entity_name: str
) -> list[tuple[int, int]]:
  """Geom id pairs of the entity's collision capsules that MuJoCo's collision filter lets
  collide: different weld bodies, matching contype/conaffinity, not excluded, not parent
  and child (unless that filter is disabled)."""
  prefix = f"{entity_name}/"
  geoms = [
    g
    for g in range(model.ngeom)
    if model.body(model.geom_bodyid[g]).name.startswith(prefix)
    and (model.geom_contype[g] or model.geom_conaffinity[g])
    and model.geom_type[g] == _CAPSULE
  ]
  excluded = {int(s) for s in model.exclude_signature}
  filter_parent = not model.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
  pairs = []
  for a, b in itertools.combinations(geoms, 2):
    b1, b2 = int(model.geom_bodyid[a]), int(model.geom_bodyid[b])
    w1, w2 = int(model.body_weldid[b1]), int(model.body_weldid[b2])
    if w1 == w2:
      continue
    if not (
      model.geom_contype[a] & model.geom_conaffinity[b]
      or model.geom_contype[b] & model.geom_conaffinity[a]
    ):
      continue
    if (min(b1, b2) << 16) + max(b1, b2) in excluded:
      continue
    p1 = int(model.body_weldid[model.body_parentid[w1]])
    p2 = int(model.body_weldid[model.body_parentid[w2]])
    if filter_parent and w1 and w2 and (w1 == p2 or w2 == p1):
      continue
    pairs.append((a, b))
  return pairs


def _segment_distance(
  p1: torch.Tensor, q1: torch.Tensor, p2: torch.Tensor, q2: torch.Tensor
) -> torch.Tensor:
  """Closest distance between segments [p1, q1] and [p2, q2], (..., 3) each (Ericson,
  Real-Time Collision Detection, 5.1.9)."""
  eps = 1e-9
  d1, d2, r = q1 - p1, q2 - p2, p1 - p2
  a, e = (d1 * d1).sum(-1), (d2 * d2).sum(-1)
  b, c, f = (d1 * d2).sum(-1), (d1 * r).sum(-1), (d2 * r).sum(-1)
  denom = a * e - b * b
  s = torch.where(denom > eps, ((b * f - c * e) / denom.clamp_min(eps)).clamp(0.0, 1.0), 0.0)
  t = (b * s + f) / e.clamp_min(eps)
  # t outside [0, 1]: clamp it and recompute s for the clamped t.
  s = torch.where(t < 0.0, (-c / a.clamp_min(eps)).clamp(0.0, 1.0), s)
  s = torch.where(t > 1.0, ((b - c) / a.clamp_min(eps)).clamp(0.0, 1.0), s)
  t = t.clamp(0.0, 1.0)
  gap = (p1 + d1 * s[..., None]) - (p2 + d2 * t[..., None])
  return torch.sqrt((gap * gap).sum(-1) + eps)


def _capsules(b: Batch):
  """The pairs' constants, once per env: FK body index, local pose, half length and radius
  of each capsule, and the pairs as rows into them."""
  spec, m = b.spec, b.spec.model
  pairs = self_collision_capsule_pairs(m, spec.entity_name)
  geoms = sorted({g for pair in pairs for g in pair})
  prefix = f"{spec.entity_name}/"
  names = [m.body(m.geom_bodyid[g]).name.removeprefix(prefix) for g in geoms]
  missing = sorted({n for n in names if n not in spec.body_names})
  if missing:
    raise KeyError(
      f"self_collision_cost needs the FK of the bodies {missing} (ImaginationCfg.bodies)."
    )
  dev = b.state.device

  def t(x):
    return torch.tensor(np.asarray(x), dtype=torch.float32, device=dev)

  row = {g: i for i, g in enumerate(geoms)}
  return (
    torch.tensor([spec.body(n) for n in names], device=dev),
    t(m.geom_pos[geoms]),
    t(m.geom_quat[geoms]),
    t(m.geom_size[geoms][:, 1]),
    t(m.geom_size[geoms][:, 0]),
    torch.tensor([row[a] for a, _ in pairs], device=dev),
    torch.tensor([row[c] for _, c in pairs], device=dev),
  )


def capsule_pair_distances(b: Batch) -> torch.Tensor:
  """(B, P) signed distance between the capsules of each pair (negative: penetrating)."""
  body, pos, quat, half, radius, first, second = b.spec.cached(
    ("self_collision",), lambda: _capsules(b)
  )
  body_quat = b.kin.body_quat[:, body]  # (B, G, 4)
  center = b.kin.body_pos[:, body] + quat_apply(body_quat, pos.expand_as(body_quat[..., :3]))
  axis = torch.zeros_like(center)
  axis[..., 2] = half
  axis = quat_apply(quat_mul(body_quat, quat.expand_as(body_quat)), axis)
  lo, hi = center - axis, center + axis
  dist = _segment_distance(lo[:, first], hi[:, first], lo[:, second], hi[:, second])
  return dist - radius[first] - radius[second]


@imaginable
def self_collision_cost(b: Batch, width: float = 0.001) -> torch.Tensor:
  """mjlab's ``self_collision_cost`` (the number of self-contacts), geometric: the sum
  over capsule pairs of the probability that they touch, ``sigmoid(-distance / width)``.

  ``width`` (m) stays this narrow: some capsules sit a few millimetres apart in normal
  poses (the Kangaroo's two hip capsules, 4 mm), and a wider transition would charge them
  a constant penalty."""
  return torch.sigmoid(-capsule_pair_distances(b) / width).sum(-1)
