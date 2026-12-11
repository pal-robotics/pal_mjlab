"""Library of collision-free arm poses for walking while carrying objects.

Poses are found by sampling arm joint configurations on a standalone (robot only)
model in its default standing pose and checking them with forward kinematics:

- Collisions: any contact of an arm (or gripper) geom with another robot geom,
  inflated by ``clearance``, rejects the pose. Contacts already present in the
  default pose are ignored.
- Grasp point: midpoint of the two fingertips in the base frame (x forward, z
  up): x and z relative to the shoulder (first arm link) of the same side, y
  relative to the robot midline (positive towards the arm's own side).
- Leg clearance: a hand must be above ``min_grasp_height`` (relative to the
  shoulder) or laterally outside the legs (``leg_clear_y``), so it stays clear of
  the swinging legs.

Categories (all arrays are (N, 2 * num_arm_joints), left joints then right):

- ``box``: both hands in front of the torso at box width, the right arm mirroring
  the left one (holding a box with both arms).
- ``one_hand_left`` / ``one_hand_right``: one hand in front (holding a small
  object), the other arm either at its default pose or at any free pose.
- ``free``: both arms anywhere collision-free and above the hips (plus the
  default pose).
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass(frozen=True)
class GraspRegion:
  """Box (in meters, base frame) for a grasp point, see the module docstring."""

  x: tuple[float, float]
  """Forward distance from the shoulder."""
  y: tuple[float, float]
  """Lateral distance from the midline, positive towards the arm's own side."""
  z: tuple[float, float]
  """Height relative to the shoulder."""

  def contains(self, p: np.ndarray) -> np.ndarray:
    """``p``: (N, 3) grasp points as returned by the FK (own side positive y)."""
    return (
      (p[:, 0] >= self.x[0])
      & (p[:, 0] <= self.x[1])
      & (p[:, 1] >= self.y[0])
      & (p[:, 1] <= self.y[1])
      & (p[:, 2] >= self.z[0])
      & (p[:, 2] <= self.z[1])
    )


@dataclass(frozen=True)
class ArmPoseLibraryCfg:
  """How to build the arm pose library."""

  left_joint_names: tuple[str, ...]
  right_joint_names: tuple[str, ...]
  left_grasp_bodies: tuple[str, ...]
  """Bodies whose mean position is the left grasp point (e.g. both fingertips)."""
  right_grasp_bodies: tuple[str, ...]
  left_arm_body_prefixes: tuple[str, ...] = ("arm_left_", "gripper_left_")
  right_arm_body_prefixes: tuple[str, ...] = ("arm_right_", "gripper_right_")
  limit_margin: float = 0.1
  """Fraction of each joint range left out at both ends when sampling."""
  clearance: float = 0.03
  """Minimum distance (m) between an arm and the rest of the robot."""
  min_grasp_height: float = -0.45
  """Lowest grasp point (relative to the shoulder) inside the leg corridor."""
  leg_clear_y: float = 0.28
  """Hands further than this from the midline are outside the legs' swing."""
  box_region: GraspRegion = GraspRegion(x=(0.25, 0.6), y=(0.12, 0.28), z=(-0.45, 0.0))
  """Both hands in front, at a box width of 0.24-0.56 m, from belly to chest."""
  hand_region: GraspRegion = GraspRegion(
    x=(0.25, 0.65), y=(-0.05, 0.45), z=(-0.45, 0.15)
  )
  """One hand in front, from belly to above the chest."""
  num_samples: int = 30000
  """Single-arm configurations sampled (each is checked once)."""
  num_box: int = 1000
  num_one_hand: int = 1500
  num_free: int = 1500
  box_noise: float = 0.05
  """Per-joint noise (rad) on the mirrored right arm of box poses, so the two arms
  are not exactly symmetric."""
  default_prob: float = 0.5
  """In one-hand poses, probability that the other arm is at its default pose."""


class _ArmFk:
  """Forward kinematics and collision checks on a standalone robot model."""

  def __init__(
    self,
    model: mujoco.MjModel,
    cfg: ArmPoseLibraryCfg,
    default_q: dict[str, float],
    prefix: str = "",
  ):
    self.m = model
    self.d = mujoco.MjData(model)
    self.cfg = cfg

    def jid(name: str) -> int:
      i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + name)
      if i < 0:
        raise KeyError(f"Joint '{name}' not found in the robot model.")
      return i

    def bid(name: str) -> int:
      i = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, prefix + name)
      if i < 0:
        raise KeyError(f"Body '{name}' not found in the robot model.")
      return i

    self.qadr = {
      side: np.array([model.jnt_qposadr[jid(n)] for n in names])
      for side, names in (
        ("left", cfg.left_joint_names),
        ("right", cfg.right_joint_names),
      )
    }
    self.range = {
      side: np.array([model.jnt_range[jid(n)] for n in names])
      for side, names in (
        ("left", cfg.left_joint_names),
        ("right", cfg.right_joint_names),
      )
    }
    self.grasp = {
      "left": [bid(n) for n in cfg.left_grasp_bodies],
      "right": [bid(n) for n in cfg.right_grasp_bodies],
    }
    self.shoulder = {
      "left": model.jnt_bodyid[jid(cfg.left_joint_names[0])],
      "right": model.jnt_bodyid[jid(cfg.right_joint_names[0])],
    }

    # Default standing pose, floating base at the origin.
    qpos0 = model.qpos0.copy()
    for j in range(model.njnt):
      name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
      name = name.removeprefix(prefix)
      if name in default_q:
        qpos0[model.jnt_qposadr[j]] = default_q[name]
    self.qpos0 = qpos0
    self.default = {side: qpos0[self.qadr[side]].copy() for side in ("left", "right")}

    body_names = [
      (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").removeprefix(prefix)
      for b in range(model.nbody)
    ]
    geom_side = np.zeros(model.ngeom, dtype=int)  # 0 body, 1 left arm, 2 right arm.
    for g in range(model.ngeom):
      name = body_names[model.geom_bodyid[g]]
      if name.startswith(cfg.left_arm_body_prefixes):
        geom_side[g] = 1
      elif name.startswith(cfg.right_arm_body_prefixes):
        geom_side[g] = 2
    self.geom_side = geom_side
    self.m.geom_margin[:] = np.where(
      (model.geom_contype > 0) | (model.geom_conaffinity > 0), cfg.clearance / 2, 0.0
    )
    self.d.qpos[:] = qpos0
    mujoco.mj_forward(model, self.d)
    self.baseline = self._arm_contacts()

  def _arm_contacts(self) -> set[tuple[int, int]]:
    pairs = set()
    for c in self.d.contact[: self.d.ncon]:
      g1, g2 = int(c.geom1), int(c.geom2)
      if self.geom_side[g1] or self.geom_side[g2]:
        if c.dist < self.cfg.clearance:
          pairs.add((min(g1, g2), max(g1, g2)))
    return pairs

  def evaluate(
    self, left: np.ndarray, right: np.ndarray
  ) -> tuple[bool, np.ndarray, np.ndarray]:
    """Set both arms; return (collision free, left grasp, right grasp).

    Grasp points as described in the module docstring.
    """
    self.d.qpos[:] = self.qpos0
    self.d.qpos[self.qadr["left"]] = left
    self.d.qpos[self.qadr["right"]] = right
    mujoco.mj_forward(self.m, self.d)
    ok = not (self._arm_contacts() - self.baseline)
    grasp = []
    for side, sign in (("left", 1.0), ("right", -1.0)):
      p = self.d.xpos[self.grasp[side]].mean(axis=0)
      shoulder = self.d.xpos[self.shoulder[side]]
      grasp.append(np.array([p[0] - shoulder[0], sign * p[1], p[2] - shoulder[2]]))
    return ok, grasp[0], grasp[1]

  def clear_of_legs(self, p: np.ndarray) -> bool:
    return p[2] >= self.cfg.min_grasp_height or p[1] >= self.cfg.leg_clear_y


def _detect_prefix(model: mujoco.MjModel, joint_name: str) -> str:
  for j in range(model.njnt):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
    if name.endswith(joint_name):
      return name[: len(name) - len(joint_name)]
  raise KeyError(f"Joint '{joint_name}' not found in the robot model.")


def find_mirror_signs(fk: _ArmFk, rng: np.random.Generator) -> np.ndarray:
  """Per joint sign s such that ``right = s * left`` mirrors the arm (y -> -y)."""
  n = len(fk.cfg.left_joint_names)
  signs = np.ones(n)
  for k in range(n):
    errors = []
    for s in (1.0, -1.0):
      err = 0.0
      for _ in range(3):
        left = fk.default["left"].copy()
        left[k] = rng.uniform(*_shrink(fk.range["left"][k], 0.2))
        right = fk.default["right"].copy()
        right[k] = s * left[k]
        _, pl, pr = fk.evaluate(left, right)
        err += np.linalg.norm(pr - pl)  # Same in each arm's own-side frame.
      errors.append(err)
    signs[k] = 1.0 if errors[0] <= errors[1] else -1.0
  return signs


def _shrink(rng_: np.ndarray, margin: float) -> tuple[float, float]:
  lo, hi = rng_
  pad = margin * (hi - lo)
  return lo + pad, hi - pad


def build_arm_pose_library(
  model: mujoco.MjModel,
  cfg: ArmPoseLibraryCfg,
  default_q: dict[str, float],
  seed: int = 0,
) -> dict[str, np.ndarray]:
  """Build the pose categories described in the module docstring.

  Names in ``cfg`` and ``default_q`` are unprefixed; a common prefix of the
  model names (e.g. ``robot/``) is detected from the first arm joint.
  """
  rng = np.random.default_rng(seed)
  fk = _ArmFk(model, cfg, default_q, _detect_prefix(model, cfg.left_joint_names[0]))
  signs = find_mirror_signs(fk, rng)
  n = len(cfg.left_joint_names)

  def clip(side: str, q: np.ndarray) -> np.ndarray:
    lo, hi = fk.range[side][:, 0], fk.range[side][:, 1]
    return np.clip(q, lo, hi)

  # 1) Single left-arm configurations (right arm at default).
  lo_hi = np.array([_shrink(r, cfg.limit_margin) for r in fk.range["left"]])
  samples = rng.uniform(lo_hi[:, 0], lo_hi[:, 1], size=(cfg.num_samples, n))
  valid, grasp = [], []
  for q in samples:
    ok, pl, _ = fk.evaluate(q, fk.default["right"])
    if ok and fk.clear_of_legs(pl):
      valid.append(q)
      grasp.append(pl)
  if not valid:
    raise RuntimeError("No collision-free arm configuration found.")
  valid_q, grasp_p = np.array(valid), np.array(grasp)
  in_box = cfg.box_region.contains(grasp_p)
  in_hand = cfg.hand_region.contains(grasp_p)
  if not in_box.any() or not in_hand.any():
    raise RuntimeError(
      f"Too few reaching poses ({in_box.sum()} box, {in_hand.sum()} hand): "
      "increase num_samples or widen the regions."
    )

  def mirror(q_left: np.ndarray) -> np.ndarray:
    return clip("right", signs * q_left)

  def accept(left: np.ndarray, right: np.ndarray) -> bool:
    ok, pl, pr = fk.evaluate(left, right)
    return ok and fk.clear_of_legs(pl) and fk.clear_of_legs(pr)

  def collect(count: int, propose) -> np.ndarray:
    out = []
    for _ in range(count * 20):
      left, right = propose()
      if accept(left, right):
        out.append(np.concatenate([left, right]))
        if len(out) == count:
          break
    if not out:
      raise RuntimeError("Could not build an arm pose category.")
    return np.array(out)

  box_q = valid_q[in_box]
  hand_q = valid_q[in_hand]

  def propose_box():
    left = box_q[rng.integers(len(box_q))]
    right = mirror(left + rng.normal(0.0, cfg.box_noise, n))
    return left, right

  def propose_one_hand_left():
    left = hand_q[rng.integers(len(hand_q))]
    if rng.random() < cfg.default_prob:
      right = fk.default["right"]
    else:
      right = mirror(valid_q[rng.integers(len(valid_q))])
    return left, right

  def propose_free():
    left = valid_q[rng.integers(len(valid_q))]
    right = mirror(valid_q[rng.integers(len(valid_q))])
    return left, right

  box = collect(cfg.num_box, propose_box)
  one_hand_left = collect(cfg.num_one_hand, propose_one_hand_left)
  free = collect(cfg.num_free, propose_free)
  default = np.concatenate([fk.default["left"], fk.default["right"]])[None]
  free = np.concatenate([default, free])

  def swap_sides(poses: np.ndarray) -> np.ndarray:
    # Mirror each arm onto the other side: right' = s * left, left' = s * right.
    left, right = poses[:, :n], poses[:, n:]
    new_left = np.clip(signs * right, fk.range["left"][:, 0], fk.range["left"][:, 1])
    new_right = np.clip(signs * left, fk.range["right"][:, 0], fk.range["right"][:, 1])
    return np.concatenate([new_left, new_right], axis=1)

  def valid_one_hand_right(poses: np.ndarray) -> np.ndarray:
    # The model may not be exactly symmetric (e.g. the 4-DoF forearm tips differ
    # by 3 cm): re-check the swapped poses and drop those no longer valid.
    keep = []
    for q in poses:
      ok, pl, pr = fk.evaluate(q[:n], q[n:])
      keep.append(
        ok
        and fk.clear_of_legs(pl)
        and fk.clear_of_legs(pr)
        and cfg.hand_region.contains(pr[None])[0]
      )
    if not any(keep):
      raise RuntimeError("No valid mirrored one-hand pose.")
    return poses[np.array(keep)]

  return {
    "box": box,
    "one_hand_left": one_hand_left,
    "one_hand_right": valid_one_hand_right(swap_sides(one_hand_left)),
    "free": free,
    "mirror_signs": signs,
  }
