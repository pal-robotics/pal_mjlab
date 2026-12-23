"""Fill a library of starts with a box in the hand, and film some of them.

python -m pal_mjlab.tasks.manipulation.packing.make_grasps --out grasps.pt --film grasps.mp4

The robot stands upright with an arm somewhere in front of it. A box appears between the
open fingers in a random turn, the gripper closes, and the arm shakes. A grasp that holds,
and for 2 s more, is a start of the kind `in_hand` in a random scene around it. With the
crate put under the hand it is one of the kind `over_crate`, and once the hand lets go, of
the kind `inside`.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_mul,
)

from pal_mjlab.tasks.manipulation.eurobox.shape import (
  INNER_LENGTH,
  INNER_WIDTH,
  LENGTH,
  WIDTH,
)
from pal_mjlab.tasks.manipulation.mdp.actions import (
  GripperActionCfg,
  UpperBodyActionCfg,
  hold_still,
)
from pal_mjlab.tasks.manipulation.packing.progress import inside, touched
from pal_mjlab.tasks.manipulation.packing.scene import (
  CRATE_ENTITIES,
  PackingRanges,
  arrange,
  crate_height,
  packing_events,
  packing_scene_cfg,
  packing_sim_cfg,
)
from pal_mjlab.tasks.manipulation.packing.starts import (
  KINDS,
  StartStates,
  start_at,
)


@dataclass
class MakeGraspsCfg:
  out: Path
  """The library, for `StartSampler`."""
  count: int = 20_000
  """States with the box in the hand. Of the other two kinds there are at most as many."""
  scenes: int = 4
  """In how many random scenes each grasp is put. Shaking takes most of the time."""
  film: Path | None = None
  """An mp4 of 32 random grasps while their arms shake."""
  robots: int = 1024
  """How many grasps are tried at a time."""
  seed: int = 0
  device: str = "cuda:0"


SIDES = ("left", "right")
_AWAY = 10.0
"""Metres ahead, where table and crate are while a grasp is made."""
_WIDEST = 0.057
"""Metres. The open fingers are 60 mm apart."""
_DEPTH = (-0.028, -0.018)
"""Metres from the grasping frame to where the box begins, between the open fingers."""
_CLEAR = 0.02
"""Metres that table and crate stay under everything that is held over them."""
_LARGEST_SLIP = 0.01
_SCENE = ("crate/", "layout/crate", "layout/table")
"""How `StartStates` names what belongs to the crate and the table."""


def grasping_env(num_envs: int, device: str) -> ManagerBasedRlEnv:
  """The packing scene without rewards or an end."""
  cfg = ManagerBasedRlEnvCfg(
    scene=packing_scene_cfg(num_envs),
    observations={},
    actions={"upper_body": UpperBodyActionCfg(), "grippers": GripperActionCfg()},
    events=packing_events(PackingRanges()),
    sim=packing_sim_cfg(),
    decimation=4,
    episode_length_s=math.inf,
  )
  return ManagerBasedRlEnv(cfg, device)


def make_grasps(
  maker: GraspMaker, count: int, scenes: int = 4
) -> tuple[StartStates, float]:
  """At most `count` states of each kind, each grasp in this many scenes, and the share of
  tries that held."""
  made: dict[str, list[StartStates]] = {kind: [] for kind in KINDS[1:4]}
  tries = held = 0
  while sum(map(len, made["in_hand"])) < count:
    grasps, holds = maker.grasp()
    tries, held = tries + len(holds), held + int(holds.sum())
    for _ in range(scenes):
      around, fits = maker.surround(grasps, over_crate=False)
      over, fits_over = maker.surround(grasps, over_crate=True)
      made["in_hand"].append(around.take(holds & fits))
      made["over_crate"].append(over.take(holds & fits_over))
    lying, lies = maker.let_go(over)
    made["inside"].append(lying.take(holds & fits_over & lies))
    print(f"{sum(map(len, made['in_hand'])):,} of {count:,}", flush=True)
  kinds = [StartStates.join(parts) for parts in made.values()]
  few = [states.take(torch.arange(min(count, len(states)))) for states in kinds]
  return StartStates.join(few), held / tries


class GraspMaker:
  """Makes as many grasps at a time as there are robots."""

  def __init__(self, env: ManagerBasedRlEnv) -> None:
    self.env = env
    self.robot, self.box = env.scene["robot"], env.scene["box"]
    self.everyone = torch.arange(env.num_envs, device=env.device)
    names = [f"gripper_{side}_grasping_link" for side in SIDES]
    self.hands = self.robot.find_bodies(names, preserve_order=True)[0]
    arms = [f"arm_{side}_[1-7]_joint" for side in SIDES]
    self.arms = torch.tensor(
      [self.robot.find_joints(arm)[0] for arm in arms], device=env.device
    )
    self.upper_body = env.action_manager.get_term("upper_body")
    commanded = self.upper_body.joint_names
    self.commands = torch.tensor(
      [[commanded.index(f"arm_{s}_{n}_joint") for n in range(1, 8)] for s in SIDES],
      device=env.device,
    )
    self._sort_geoms()
    self._postures = self.robot.data.default_joint_pos[:0]
    self._sides = self.everyone[:0]

  def grasp(self) -> tuple[StartStates, torch.Tensor]:
    """A grasp for every robot, far from table and crate, and whether it holds."""
    env, everyone = self.env, self.everyone
    if len(self._sides) < env.num_envs:
      self._postures, self._sides = self._draw_postures()
    joints, self._postures = self._postures.tensor_split([env.num_envs])
    side, self._sides = self._sides.tensor_split([env.num_envs])
    self._stand(joints)
    self._wait(30)
    self._put_in_hand(side)
    env.sim.forward()
    free = ~self._touches()
    body = self.box.indexing.body_ids[0]
    env.sim.model.body_gravcomp[:, body] = 1.0  # It floats until the fingers have it.
    self._wait(25, grippers=-1.0, side=side)
    env.sim.model.body_gravcomp[:, body] = 0.0
    self._wait(20, grippers=-1.0, side=side)

    rest = [hold_still(self.env)] * 15
    slip = self._slip(side, (*self.shaking(side), *rest))
    holds = free & (slip < _LARGEST_SLIP) & self._stands() & ~self._touches()
    holds &= self._holds_with(side)
    grasps = StartStates.capture(env, everyone, KINDS.index("in_hand"))
    # A box at the very tips of the fingers may still be squeezed out later on.
    slip = self._slip(side, [hold_still(self.env)] * round(2 / env.step_dt))
    return grasps, holds & (slip < _LARGEST_SLIP)

  def surround(
    self, grasps: StartStates, over_crate: bool
  ) -> tuple[StartStates, torch.Tensor]:
    """The same grasps in a random scene, and whether nothing is in the way of any part.

    `over_crate` puts the crate under the box, and the table under the crate.
    """
    env, everyone = self.env, self.everyone
    found = dict(grasps.values)
    pose, half = grasps.values["box/pose"], grasps.values["layout/box_half"]
    lowest = pose[:, 2] - (matrix_from_quat(pose[:, 3:])[:, 2].abs() * half).sum(1)
    fits = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(24):
      arrange(env, everyone, PackingRanges())
      drawn = StartStates.capture(env, everyone).values
      trial = {k: v for k, v in drawn.items() if k.startswith(_SCENE)}
      trial = {**grasps.values, **trial}
      if over_crate:
        possible = self._put_crate_under(trial)
      else:
        # Not between the robot and the table, under its top.
        possible = lowest > trial["layout/table_height"] + _CLEAR
      # Everything has to stay clear of a scene that is a little higher, too.
      higher = dict(trial)
      higher["layout/table_height"] = trial["layout/table_height"] + _CLEAR
      higher["crate/pose"] = trial["crate/pose"].clone()
      higher["crate/pose"][:, 2] += _CLEAR
      start_at(env, everyone, StartStates(higher), everyone)
      good = possible & ~fits & ~self._touches()
      for name, value in trial.items():
        chosen = good.view(-1, *[1] * (value.dim() - 1))
        found[name] = torch.where(chosen, value, found[name])
      fits |= good
      if fits.all():
        break
    if over_crate:
      found["kind"] = torch.full_like(found["kind"], KINDS.index("over_crate"))
    return StartStates(found), fits

  def let_go(self, over: StartStates) -> tuple[StartStates, torch.Tensor]:
    """Open the hands over the crate. The states once the boxes lie, and whether they do."""
    env, everyone = self.env, self.everyone
    start_at(env, everyone, over, everyone)
    self._wait(60, grippers=1.0)
    speed = env.sim.data.qvel[:, self.box.indexing.free_joint_v_adr]
    lies = (speed[:, :3].norm(dim=1) < 0.005) & (speed[:, 3:].norm(dim=1) < 0.05)
    good = inside(env) & lies & ~touched(env) & self._stands()
    return StartStates.capture(env, everyone, KINDS.index("inside")), good

  def _draw_postures(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Joints of robots with a free hand in front of them that points down, (m, joints),
    and which hand, (m,)."""
    env, default = self.env, self.robot.data.default_joint_pos
    low, high = self.robot.data.soft_joint_pos_limits.unbind(2)
    rows = self.everyone[:, None]
    self._stand(default)
    postures, sides = [], []
    while sum(map(len, sides)) < env.num_envs:
      side = torch.randint(2, (env.num_envs,), device=env.device)
      arm, other = self.arms[side], self.arms[1 - side]
      anywhere = torch.lerp(low, high, torch.rand_like(low))
      near = (default + 0.2 * torch.randn_like(default)).clamp(low, high)
      joints = default.clone()
      joints[rows, arm] = anywhere[rows, arm]
      joints[rows, other] = near[rows, other]
      self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
      env.sim.forward()
      hand = self.hand(side)
      ahead, aside, up = (hand[:, :3] - env.scene.env_origins).unbind(1)
      out = hand.new_tensor([[1.0, 0.0, 0.0]]).expand(len(hand), 3)
      down = -quat_apply(hand[:, 3:], out)[:, 2]
      good = (0.25 < ahead) & (ahead < 0.80) & (aside.abs() < 0.60)
      good &= (0.80 < up) & (up < 1.25) & (down > 0.5) & ~self._touches()
      postures.append(joints[good])
      sides.append(side[good])
    return torch.cat(postures), torch.cat(sides)

  def _stand(self, joints: torch.Tensor) -> None:
    """Start upright with these joints, and with the scene out of the way."""
    env, everyone = self.env, self.everyone
    env.sim.reset(everyone)
    env.scene.reset(everyone)
    arrange(env, everyone, PackingRanges())
    ahead = _AWAY + env.scene.env_origins[:, 0]
    env.sim.data.mocap_pos[:, env.scene["table"].indexing.mocap_id, 0] = ahead
    for number, name in enumerate((*CRATE_ENTITIES, "box")):
      place = env.scene[name].indexing.free_joint_q_adr
      env.sim.data.qpos[:, place[0]] = ahead
      env.sim.data.qpos[:, place[1]] = env.scene.env_origins[:, 1] + number
      env.sim.data.qpos[:, place[2]] = 0.1
    root = self.robot.data.default_root_state.clone()
    root[:, :3] += env.scene.env_origins
    self.robot.write_root_state_to_sim(root)
    self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
    env.action_manager.reset(everyone)
    env.sim.forward()

  def _put_in_hand(self, side: torch.Tensor) -> None:
    """Between the open fingers: a short side across them, the long side in any turn.

    In the hand's frame, x points out of it and y from finger to finger.
    """
    half = self.env.extras["packing"]["box_half"]
    row = half[:, 0]
    second = (torch.rand_like(row) < 0.5) | (2 * half[:, 1] > _WIDEST)
    second &= 2 * half[:, 2] <= _WIDEST
    turn = math.pi * (torch.rand_like(row) - 0.5)
    zero = torch.zeros_like(row)
    about_y = torch.stack([(turn / 2).cos(), zero, (turn / 2).sin(), zero], 1)
    quarter = second * math.pi / 4
    about_x = torch.stack([quarter.cos(), quarter.sin(), zero, zero], 1)
    quat = quat_mul(about_y, about_x)

    flat = torch.where(second, half[:, 1], half[:, 2])
    long = torch.stack([turn.cos(), -turn.sin()], 1)
    thin = torch.stack([turn.sin(), turn.cos()], 1)
    shift = 0.5 * (2 * torch.rand_like(row) - 1) * (half[:, 0] - 0.02)
    middle = shift[:, None] * long
    # The pads of the fingers are 2 cm wide. How deep the box sits is counted where it
    # reaches in least: held only by a corner, it works its way out when the arm moves.
    # A line along the hand's x enters the box at the later of its two entries.
    lines = torch.linspace(-0.01, 0.01, 5, device=row.device)
    enters = torch.full((len(row), len(lines)), -torch.inf, device=row.device)
    for axis, size in ((long, half[:, 0]), (thin, flat)):
      start = (lines - middle[:, 1:]) * axis[:, 1:] - middle[:, :1] * axis[:, :1]
      along = torch.where(axis[:, :1].abs() < 1e-4, 1e-4, axis[:, :1])
      ends = torch.stack(
        [(-size[:, None] - start) / along, (size[:, None] - start) / along]
      )
      enters = torch.maximum(enters, ends.amin(0))
    low, high = _DEPTH
    middle[:, 0] += low + (high - low) * torch.rand_like(row) - enters.amax(1)
    place = torch.stack([middle[:, 0], zero, middle[:, 1]], 1)

    hand = self.hand(side)
    pose = torch.cat(
      [hand[:, :3] + quat_apply(hand[:, 3:], place), quat_mul(hand[:, 3:], quat)], 1
    )
    self.box.write_root_link_pose_to_sim(pose)
    self.box.write_root_link_velocity_to_sim(pose.new_zeros((len(pose), 6)))

  def _put_crate_under(self, trial: dict[str, torch.Tensor]) -> torch.Tensor:
    """Move table and crate so that the box is over the opening. Whether that can be."""
    ranges, box = PackingRanges(), trial["box/pose"]
    table, edge, depth, width = (
      trial[f"layout/table_{name}"] for name in ("height", "edge", "depth", "width")
    )
    crate = trial["crate/pose"].clone()
    height = crate_height(self.env)
    # The highest and the lowest table that leave 4 to 15 cm from the rim to the box.
    low = (box[:, 2] - height - 0.15).clamp(min=ranges.table_height[0])
    high = torch.minimum(box[:, 2] - 0.04, 0 * table + ranges.highest_rim) - height
    high = high.clamp(max=ranges.table_height[1])
    table = torch.lerp(low, high, torch.rand_like(table))

    turn = 2 * torch.atan2(crate[:, 6], crate[:, 3])
    cos, sin = turn.cos(), turn.sin()
    x = (INNER_LENGTH - 0.06) * (torch.rand_like(turn) - 0.5)
    y = (INNER_WIDTH - 0.06) * (torch.rand_like(turn) - 0.5)
    # All of the crate is on the table.
    ahead = (LENGTH * cos.abs() + WIDTH * sin.abs()) / 2
    aside = width / 2 - (LENGTH * sin.abs() + WIDTH * cos.abs()) / 2
    first, last = edge + ahead, edge + depth - ahead
    crate[:, 0] = (box[:, 0] - cos * x + sin * y).minimum(last).maximum(first)
    crate[:, 1] = (box[:, 1] - sin * x - cos * y).minimum(aside).maximum(-aside)
    crate[:, 2] = table
    trial["crate/pose"], trial["layout/table_height"] = crate, table

    away = quat_apply_inverse(crate[:, 3:], box[:, :3] - crate[:, :3]).abs()
    over = (away[:, 0] < INNER_LENGTH / 2 - 0.03) & (
      away[:, 1] < INNER_WIDTH / 2 - 0.03
    )
    return over & (low <= high) & (first <= last)

  def _wait(
    self, steps: int, grippers: float | None = None, side: torch.Tensor | None = None
  ) -> None:
    """Hold still. The hand of this side, or both, open or close their fingers."""
    action = hold_still(self.env)
    if grippers is not None and side is None:
      action[:, -2:] = grippers
    elif grippers is not None:
      action[self.everyone, -2 + side] = grippers
    for _ in range(steps):
      self.env.step(action)

  def shaking(self, side: torch.Tensor) -> Iterator[torch.Tensor]:
    """A second of actions that move the arm to and fro, and bring it back."""
    speeds = 2 * torch.rand((len(side), 7), device=side.device) - 1
    speeds = speeds.sign() * (0.3 + 0.7 * speeds.abs())
    for steps, way in ((5, 1), (10, -1), (10, 1), (10, -1), (10, 1), (5, -1)):
      action = hold_still(self.env)
      action[self.everyone[:, None], self.commands[side]] = way * speeds
      for _ in range(steps):
        yield action

  def hand(self, side: torch.Tensor) -> torch.Tensor:
    return self.robot.data.body_link_pose_w[:, self.hands][self.everyone, side]

  def _slip(self, side: torch.Tensor, actions: Iterable[torch.Tensor]) -> torch.Tensor:
    """How far the box gets from its place in the hand during these actions, in metres."""
    before = self._in_hand(side)
    slip = torch.zeros_like(before[:, 0])
    for action in actions:
      self.env.step(action)
      slip = torch.maximum(slip, (self._in_hand(side) - before).norm(dim=1))
    return slip

  def _in_hand(self, side: torch.Tensor) -> torch.Tensor:
    hand = self.hand(side)
    away = self.box.data.root_link_pos_w - hand[:, :3]
    return quat_apply_inverse(hand[:, 3:], away)

  def _holds_with(self, side: torch.Tensor) -> torch.Tensor:
    found = self.env.scene["box_in_hand"].data.found > 0
    return found[self.everyone, side] & ~found[self.everyone, 1 - side]

  def _stands(self) -> torch.Tensor:
    data = self.robot.data
    height = data.root_link_pos_w[:, 2]
    upright = data.projected_gravity_b[:, 2] < -0.98
    slow = data.root_link_lin_vel_w.norm(dim=1) < 0.15
    return upright & slow & (height > 0.85) & (height < 0.96)

  def _sort_geoms(self) -> None:
    """Number the parts of the scene, and note which of them may touch each other."""
    env, robot = self.env, self.robot
    ground, legs, body, left, right, box, table, crate = range(8)
    self._part = torch.full((env.sim.mj_model.ngeom,), ground, device=env.device)
    self._part[robot.indexing.geom_ids] = body
    for part, names in (
      (legs, ".*(leg|foot).*"),
      (left, ".*gripper_left.*"),
      (right, ".*gripper_right.*"),
    ):
      self._part[robot.indexing.geom_ids[robot.find_geoms(names)[0]]] = part
    for name in ("box", "table", *CRATE_ENTITIES):
      part = {"box": box, "table": table}.get(name, crate)
      self._part[env.scene[name].indexing.geom_ids] = part
    # While it is not in use, everything lies on the ground.
    pairs = [(ground, part) for part in (legs, box, table, crate)]
    # The shapes of the legs overlap, and those of the fingers of one gripper meet.
    pairs += [(legs, legs), (left, left), (right, right)]
    pairs += [(left, box), (right, box), (table, crate)]
    self._may_touch = torch.zeros((8, 8), dtype=torch.bool, device=env.device)
    for one, other in pairs:
      self._may_touch[one, other] = self._may_touch[other, one] = True

  def _touches(self) -> torch.Tensor:
    """Whether anything touches what it should not: the box may only touch grippers."""
    contact, number = self.env.sim.data.contact, int(self.env.sim.data.nacon[0])
    one, other = self._part[contact.geom[:number].long()].unbind(1)
    worlds = contact.worldid[:number][~self._may_touch[one, other]].long()
    touches = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
    touches[worlds] = True
    return touches


def film_grasps(
  maker: GraspMaker, library: StartStates, path: Path, rows: int = 4, columns: int = 8
) -> None:
  """Random grasps side by side, half a second at rest and then shaken for two."""
  from moviepy import ImageSequenceClip

  env = maker.env
  grasps = (library.kind == KINDS.index("in_hand")).nonzero()[:, 0]
  chosen = grasps[torch.randint(len(grasps), (env.num_envs,), device=env.device)]
  start_at(env, maker.everyone, library, chosen)
  side = library.values["grippers/target"][chosen].argmin(1)
  picture = _Picture(env, maker.hand(side)[: rows * columns])
  still = [hold_still(env)] * 25
  frames = []
  for number, action in enumerate((*still, *maker.shaking(side), *maker.shaking(side))):
    if number % 2 == 0:
      tiles = picture.take()
      frames.append(np.vstack([np.hstack(tiles[i::rows]) for i in range(rows)]))
    env.step(action)
  path.parent.mkdir(parents=True, exist_ok=True)
  clip = ImageSequenceClip(frames, fps=round(0.5 / env.step_dt))
  clip.write_videofile(str(path), logger=None)


class _Picture:
  """The first robots, each seen from beside its hand, with a finger on either side."""

  def __init__(
    self, env: ManagerBasedRlEnv, hands: torch.Tensor, size: int = 240
  ) -> None:
    self.env = env
    self.model = model = copy.copy(env.sim.mj_model)
    model.vis.global_.offwidth = model.vis.global_.offheight = size
    model.stat.extent = 4.0
    # MuJoCo shows the robot's own paint nearly black. Table and crate let the hand be seen.
    robot = env.scene["robot"].indexing.geom_ids.tolist()
    model.geom_matid[:] = -1
    model.geom_rgba[:] = (0.35, 0.5, 0.75, 0.25)
    model.geom_rgba[robot] = (0.75, 0.75, 0.78, 1)
    model.geom_rgba[env.scene["box"].indexing.geom_ids.tolist()] = (0.85, 0.5, 0.2, 1)
    self.data = mujoco.MjData(model)
    self.renderer = mujoco.Renderer(model, size, size)
    self.cameras = []
    aside = quat_apply(
      hands[:, 3:], hands.new_tensor([[0, 0, 1.0]]).expand(len(hands), 3)
    )
    ahead = -aside * torch.where(aside[:, :1] < 0, -1, 1)  # It looks towards the robot.
    for place, (x, y, z) in zip(hands[:, :3].tolist(), ahead.tolist(), strict=True):
      camera = mujoco.MjvCamera()
      camera.lookat, camera.distance = place, 0.45
      camera.azimuth = math.degrees(math.atan2(y, x))
      camera.elevation = math.degrees(math.asin(z))
      self.cameras.append(camera)
    self.sizes = self._of_each(env.sim.model, "geom_pos", "geom_size")

  def take(self) -> list[np.ndarray]:
    states = self._of_each(self.env.sim.data, "qpos", "mocap_pos", "mocap_quat")
    images = []
    for robot, camera in enumerate(self.cameras):
      for target, values in ((self.model, self.sizes), (self.data, states)):
        for name, value in values.items():
          getattr(target, name)[:] = value[robot]
      mujoco.mj_kinematics(self.model, self.data)
      mujoco.mj_comPos(self.model, self.data)
      mujoco.mj_camlight(self.model, self.data)
      self.renderer.update_scene(self.data, camera)
      images.append(self.renderer.render())
    return images

  def _of_each(self, source, *names: str) -> dict[str, np.ndarray]:
    number = len(self.cameras)
    return {name: getattr(source, name)[:number].cpu().numpy() for name in names}


def main(cfg: MakeGraspsCfg) -> None:
  env = grasping_env(cfg.robots, cfg.device)
  env.reset(seed=cfg.seed)
  maker = GraspMaker(env)
  library, share = make_grasps(maker, cfg.count, cfg.scenes)
  library.save(cfg.out)
  counts = torch.bincount(library.kind, minlength=4)[1:4].tolist()
  kinds = ", ".join(f"{n:,} {k}" for n, k in zip(counts, KINDS[1:4], strict=True))
  print(f"{share:.0%} of the tries held. Saved in {cfg.out}: {kinds}")
  if cfg.film:
    film_grasps(maker, library, cfg.film)
  env.close()


if __name__ == "__main__":
  main(tyro.cli(MakeGraspsCfg))
