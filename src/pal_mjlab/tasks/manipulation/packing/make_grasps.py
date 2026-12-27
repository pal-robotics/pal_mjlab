"""Fill a library of starts at every stage of the task, and film some of its grasps.

python -m pal_mjlab.tasks.manipulation.packing.make_grasps --out grasps.pt --film grasps.mp4

The robot stands upright with an arm somewhere in front of it. For a start of the kind
`at_box`, a box lies on the table between the open fingers, or up to 15 cm ahead of them. It
is kept if the hand stands still, can go there, close and lift the box. The moment before it
lifts is a start of the kind `in_hand`, with the box still resting on the table. On the way there
from the real start, the open hand is still 10 to 25 cm from the box in `near_box`, and more
in `far_from_box`. In `turned` it is 8 to 12 cm back along its fingers from where it can
close, and turned about them by up to a quarter turn to either side.

For the others, a box appears between the open fingers in a random turn, the gripper closes,
and the arm shakes. A grasp that holds, and for 2 s more, is a start of the kind `in_hand`
too, in a random scene around it. With the crate put under the hand it is one of the kind
`over_crate`, and once the hand lets go, of the kind `inside`.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import mujoco
import mujoco_warp as mjwarp
import numpy as np
import torch
import tyro
import warp as wp
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  quat_box_minus,
  quat_from_angle_axis,
  quat_from_matrix,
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
from pal_mjlab.tasks.manipulation.packing.progress import (
  hand_distance,
  inside,
  touched,
)
from pal_mjlab.tasks.manipulation.packing.scene import (
  crate_height,
  packing_scene_cfg,
  packing_sim_cfg,
)
from pal_mjlab.tasks.manipulation.packing.starts import (
  KINDS,
  StartStates,
  start_at,
)
from pal_mjlab.tasks.manipulation.scenarios.places import facts
from pal_mjlab.tasks.manipulation.scenarios.scene import arrange, scene_events
from pal_mjlab.tasks.manipulation.scenarios.table.scene import (
  CRATE_ENTITIES,
  Table,
  TableRanges,
)


@dataclass
class MakeGraspsCfg:
  out: Path
  """The library, for `StartSampler`."""
  count: int = 20_000
  """States at the box, and in the hand. Of the other two kinds there are at most as many."""
  renew: Path | None = None
  """Take the boxes held in the air from this library, and its postures at the box, which
  work more often than random ones. Everything at the table is made anew."""
  add_way_to: Path | None = None
  """Take the other kinds from this library, instead of making them."""
  add_turned_to: Path | None = None
  """Take all kinds but `turned` from this library, instead of making them."""
  scenes: int = 4
  """In how many random scenes each posture is put. To prove it takes most of the time."""
  film: Path | None = None
  """An mp4 of 32 random grasps while their arms shake."""
  robots: int = 1024
  """How many grasps are tried at a time."""
  seed: int = 0
  device: str = "cuda:0"


_RANGES = TableRanges(table_aside=(0.0, 0.0), table_turn=(0.0, 0.0))
"""Whether a table fits under a grasp is only worked out for one that stands square."""
_TABLE = Table(_RANGES)
SIDES = ("left", "right")
_AWAY = 10.0
"""Metres ahead, where table and crate are while a grasp is made."""
_PADS = (-0.01, 0.0, 0.01)
"""Metres to the side of the middle of a hand, across the pads of its fingers."""
_DEPTH = (-0.028, -0.018)
"""Metres from the grasping frame to where the box begins, between the open fingers."""
_NEAR = (0.10, 0.25)
"""Metres from the box to the nearer hand, for the kind `near_box`."""
_CLEAR = 0.02
"""Metres that table and crate stay under everything that is held over them."""
_LARGEST_SLIP = 0.01
_STILL = 0.003
"""Metres that a hand at the box may move in the second after a start."""
_DEEPEST = 0.003
"""Metres that fingers may sink into the box. The inner ones do, at the edge of a thin box."""
_SCENE = ("crate/", "layout/crate", "layout/table")
"""How `StartStates` names what belongs to the crate and the table."""


def grasping_env(num_envs: int, device: str) -> ManagerBasedRlEnv:
  """The packing scene without rewards or an end."""
  cfg = ManagerBasedRlEnvCfg(
    scene=packing_scene_cfg(num_envs, [_TABLE]),
    observations={},
    actions={"upper_body": UpperBodyActionCfg(), "grippers": GripperActionCfg()},
    events=scene_events([_TABLE]),
    sim=packing_sim_cfg(),
    decimation=4,
    episode_length_s=math.inf,
  )
  return ManagerBasedRlEnv(cfg, device)


def make_grasps(
  maker: GraspMaker, count: int, scenes: int = 4, known: StartStates | None = None
) -> tuple[StartStates, dict[str, float]]:
  """At most `count` states of each kind, with each posture in this many scenes, and which
  share of the tries to take a box from the table, and of those to hold one, worked.

  From a `known` library come the boxes held in the air and the first postures to try."""
  made: dict[str, list[StartStates]] = {
    kind: [] for kind in ("at_box", "in_hand", "over_crate", "inside")
  }
  worked: dict[str, list[torch.Tensor]] = {"at_box": [], "in_hand": []}
  resting: list[StartStates] = []
  if known:
    maker.try_postures_of(known.take(known.kind == KINDS.index("at_box")))

  def missing(kind: str) -> bool:
    number = sum(map(len, made[kind]))
    print(f"{kind}: {number:,} of {count:,}", flush=True)
    return number < count

  while missing("at_box"):
    before, there, closed, lifts = maker.reach()
    worked["at_box"].append(lifts)
    for _ in range(scenes):
      states, fits = maker.surround(before, "at_box", there)
      made["at_box"].append(states.take(lifts & fits))
    states, fits = maker.surround(closed, "in_hand", resting=True)
    resting.append(states.take(lifts & fits))
  # A quarter of the boxes in the hand still have to be lifted off the table.
  made["in_hand"].append(StartStates.join(resting).first(count // 4))
  if known:
    in_air = known.take(over_table(known) > 0.01)
    for kind in ("in_hand", "over_crate", "inside"):
      made[kind].append(in_air.take(in_air.kind == KINDS.index(kind)))
  while missing("in_hand"):
    grasps, holds = maker.grasp()
    worked["in_hand"].append(holds)
    for _ in range(scenes):
      around, fits = maker.surround(grasps, "in_hand")
      over, fits_over = maker.surround(grasps, "over_crate")
      made["in_hand"].append(around.take(holds & fits))
      made["over_crate"].append(over.take(holds & fits_over))
    lying, lies = maker.let_go(over)
    made["inside"].append(lying.take(holds & fits_over & lies))
  kinds = [StartStates.join(parts) for parts in made.values()]
  few = [states.first(count) for states in kinds]
  shares = {
    kind: torch.cat(tries).float().mean().item()
    for kind, tries in worked.items()
    if tries
  }
  return StartStates.join(few), shares


def add_way(maker: GraspMaker, library: StartStates, count: int) -> StartStates:
  """The library with `count` states of each kind on the way from the real start to those
  at the box, evenly over the distances. What it had of these kinds is replaced."""
  numbers = [KINDS.index(kind) for kind in ("far_from_box", "near_box")]
  library = library.take(~torch.isin(library.kind, library.kind.new_tensor(numbers)))
  goals = (library.kind == KINDS.index("at_box")).nonzero()[:, 0]
  made: dict[int, list[StartStates]] = {kind: [] for kind in numbers}
  away: dict[int, list[torch.Tensor]] = {kind: [] for kind in numbers}
  # Some distances come up less often than others, so there are more to choose from.
  while min(sum(map(len, parts)) for parts in away.values()) < 1.25 * count:
    chosen = torch.randint(len(goals), (len(maker.everyone),), device=goals.device)
    for states, distance in maker.way_to(library.take(goals[chosen])):
      for kind in numbers:
        rows = (states.kind == kind).nonzero()[:, 0]
        made[kind].append(states.take(rows))
        away[kind].append(distance[rows])
    print(*(f"{sum(map(len, away[k])):,} {KINDS[k]}" for k in numbers), flush=True)
  way = [
    StartStates.join(made[kind]).take(_evenly(torch.cat(away[kind]) / 0.01, count))
    for kind in numbers
  ]
  return StartStates.join([*way, library])


def add_turned(maker: GraspMaker, library: StartStates, count: int) -> StartStates:
  """The library with `count` open hands that are turned away from their box, evenly over
  the angles. What it had of this kind is replaced."""
  turned = KINDS.index("turned")
  library = library.take(library.kind != turned)
  goals = library.take(library.kind == KINDS.index("at_box"))
  goals = goals.take(maker.at_place(goals))
  made: list[StartStates] = []
  angles: list[torch.Tensor] = []
  while sum(map(len, made)) < 1.25 * count:
    chosen = torch.randint(len(goals), (len(maker.everyone),), device=goals.kind.device)
    states, angle, _ = maker.turn(goals.take(chosen))
    made.append(states.take(states.kind == turned))
    angles.append(angle[states.kind == turned])
    print(f"{sum(map(len, made)):,} turned", flush=True)
  # Every five degrees.
  parts = torch.cat(angles) / math.radians(5) + 36
  return StartStates.join([StartStates.join(made).take(_evenly(parts, count)), library])


def over_table(states: StartStates) -> torch.Tensor:
  """(n,) metres from the table's top up to the lowest corner of the box."""
  pose, half = states.values["box/pose"], states.values["layout/box_half"]
  tall = (matrix_from_quat(pose[:, 3:])[:, 2].abs() * half).sum(1)
  return pose[:, 2] - tall - states.values["layout/table_height"]


def _evenly(values: torch.Tensor, count: int) -> torch.Tensor:
  """Which `count` to take so that there are as many from every whole number to the next,
  as far as there are."""
  number = values.long()
  order = number.argsort(stable=True)
  first = torch.searchsorted(number[order], number[order])
  rank = torch.arange(len(order), device=order.device) - first
  return order[rank.argsort(stable=True)[:count]]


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
    none = self.robot.data.default_joint_pos[:0], self.everyone[:0]
    self._postures = {"low": none, "any": none}
    self._settled: dict[str, torch.Tensor] | None = None

  def grasp(self) -> tuple[StartStates, torch.Tensor]:
    """A grasp for every robot, far from table and crate, and whether it holds."""
    env, everyone = self.env, self.everyone
    joints, side = self._next_postures("any")
    self._stand(joints)
    self._wait(30)
    self._put_in_hand(side)
    env.sim.forward()
    free = ~self._touches("grippers")
    body = self.box.indexing.body_ids[0]
    env.sim.model.body_gravcomp[:, body] = 1.0  # It floats until the fingers have it.
    self._wait(25, grippers=-1.0, side=side)
    env.sim.model.body_gravcomp[:, body] = 0.0
    self._wait(20, grippers=-1.0, side=side)

    rest = [hold_still(self.env)] * 15
    slip = self._slip(side, (*self.shaking(side), *rest))
    holds = free & (slip < _LARGEST_SLIP) & self._stands() & ~self._touches("grippers")
    holds &= self._holds_with(side) & (self._depth() < _DEEPEST)
    grasps = StartStates.capture(env, everyone, KINDS.index("in_hand"))
    # A box at the very tips of the fingers may still be squeezed out later on.
    slip = self._slip(side, [hold_still(self.env)] * round(2 / env.step_dt))
    return grasps, holds & (slip < _LARGEST_SLIP)

  def reach(self) -> tuple[StartStates, StartStates, StartStates, torch.Tensor]:
    """For every robot, a box on the table that an open hand is around or a little before,
    the same with the hand there, and closed, and whether it can then lift the box."""
    env, everyone = self.env, self.everyone
    joints, side = self._next_postures("low")
    self._stand(joints)
    # The arms sag onto their targets and the robot finds its balance. After 0.6 s the hand
    # still has 3 cm to go, and the fingers have 5 to 15 mm of room.
    self._wait(250)
    robots = StartStates.capture(env, everyone, KINDS.index("at_box"))
    before, goal, good = self._put_on_table(robots, side)
    good &= self._stands()
    start_at(env, everyone, before, everyone)
    good &= ~self._touches("table")
    good &= self._moves(side) < _STILL
    good &= ~self._touches("table")
    # The proof starts from the stored state itself. A hand at the box only has to close.
    start_at(env, everyone, before, everyone)
    place = self.box.data.root_link_pos_w.clone()
    arrives = (goal[:, :3] - self.hand(side)[:, :3]).norm(dim=1) > 0.005
    self._drive(side, goal, 60, only=arrives)
    there = StartStates.capture(env, everyone, KINDS.index("at_box"))
    good &= (self.box.data.root_link_pos_w - place).norm(dim=1) < 0.003
    good &= ~self._touches("table")
    self._wait(135, grippers=-1.0, side=side)
    closed = StartStates.capture(env, everyone, KINDS.index("in_hand"))
    good &= self._holds_with(side) & (self._depth() < _DEEPEST)
    good &= self._moves(side) < _STILL
    goal = self.hand(side).clone()
    goal[:, 2] += 0.05
    self._drive(side, goal, 50)
    good &= self.box.data.root_link_pos_w[:, 2] - place[:, 2] > 0.03
    good &= self._holds_with(side) & self._stands() & ~self._touches("grippers")
    return before, there, closed, good

  def way_to(self, goals: StartStates) -> Iterator[tuple[StartStates, torch.Tensor]]:
    """States on the way from the real start to these at the box, and how far the nearer
    hand is from the box. Those that are not free or not in balance have the kind 0.

    From the box the hand goes straight back along its fingers, so that they pass beside
    the box, and from there to its place at the real start.
    """
    env, everyone, rest = self.env, self.everyone, self._rest()
    start_at(env, everyone, goals, everyone)
    away = self.box.data.root_link_pos_w[:, None] - self._all_hands()[..., :3]
    distance, side = away.norm(dim=2).min(1)
    goal = self.hand(side).clone()
    out = matrix_from_quat(goal[:, 3:])[:, :, 0]
    goal[:, :3] -= (_NEAR[1] - distance).clamp(min=0)[:, None] * out
    self._drive(side, goal, 60)
    self._wait(100)
    back = StartStates.capture(env, everyone).values
    for _ in range(6):
      part = 0.3 + 1.7 * torch.rand(env.num_envs, device=env.device)
      values = _between(goals.values, back, part.clamp(max=1))
      values = _between(values, rest, (part - 1).clamp(min=0))
      start_at(env, everyone, StartStates({**goals.values, **values}), everyone)
      good = ~self._touches("table")
      place = self.box.data.root_link_pos_w.clone()
      self._wait(75)
      states, distance = StartStates.capture(env, everyone), hand_distance(env)
      good &= self._stands()
      # Only near the box a hand that still sways spoils the start.
      good &= (self._moves(side) < _STILL) | (distance >= _NEAR[1])
      good &= ~self._touches("table")
      good &= (self.box.data.root_link_pos_w - place).norm(dim=1) < 0.002
      near, far = KINDS.index("near_box"), KINDS.index("far_from_box")
      kind = torch.where(distance < _NEAR[1], near, far)
      states.values["kind"] = torch.where(good & (distance > _NEAR[0]), kind, 0)
      yield states, distance

  def at_place(self, states: StartStates) -> torch.Tensor:
    """(n,) whether the hand of a state at the box is where it can close already."""
    found = []
    for rows in torch.arange(len(states), device=self.env.device).split(
      len(self.everyone)
    ):
      start_at(self.env, self.everyone[: len(rows)], states, rows)
      side = self._nearer_hand()
      found.append((self._in_hand(side)[:, 0] < 0.035)[: len(rows)])
    return torch.cat(found)

  def turn(self, goals: StartStates) -> tuple[StartStates, torch.Tensor, torch.Tensor]:
    """Take the hand of these states at the box back and turn it about its fingers: the
    states, by which angle, and where the hand came from, (n, 7) in the world. Those that
    are not free, still or in balance have the kind 0."""
    env, everyone = self.env, self.everyone
    start_at(env, everyone, goals, everyone)
    side, box = self._nearer_hand(), self.box.data.root_link_pos_w.clone()
    place = self.hand(side).clone()
    out = matrix_from_quat(place[:, 3:])[:, :, 0]
    draw = torch.rand((2, env.num_envs), device=env.device)
    goal = place.clone()
    goal[:, :3] -= (0.08 + 0.04 * draw[0])[:, None] * out
    turn = quat_from_angle_axis(math.pi * (draw[1] - 0.5), out)
    goal[:, 3:] = quat_mul(turn, place[:, 3:])
    self._drive(side, goal, 150)
    self._wait(150)
    states, hand = StartStates.capture(env, everyone), self.hand(side).clone()
    good = (self._moves(side) < _STILL) & self._stands() & ~self._touches("table")
    good &= (self.box.data.root_link_pos_w - box).norm(dim=1) < 0.002
    # Joints at their limits may have kept it from going there.
    back = ((place - hand)[:, :3] * out).sum(1)
    good &= (0.07 < back) & (back < 0.13)
    good &= (matrix_from_quat(hand[:, 3:])[:, :, 0] * out).sum(1) > 0.985
    angle = (quat_box_minus(hand[:, 3:], place[:, 3:]) * out).sum(1)
    states.values["kind"] = torch.where(good, KINDS.index("turned"), 0)
    return states, angle, place

  def _nearer_hand(self) -> torch.Tensor:
    away = self.box.data.root_link_pos_w[:, None] - self._all_hands()[..., :3]
    return away.norm(dim=2).argmin(1)

  def _rest(self) -> dict[str, torch.Tensor]:
    """The real start once the robot stands still, a row for every robot."""
    if self._settled is None:
      self._stand(self.robot.data.default_joint_pos)
      self._wait(250)
      self._settled = StartStates.capture(self.env, self.everyone).values
    return self._settled

  def surround(
    self,
    states: StartStates,
    kind: str,
    later: StartStates | None = None,
    resting: bool = False,
  ) -> tuple[StartStates, torch.Tensor]:
    """The same robots and boxes in a random scene, and whether nothing is in the way of
    any part, now and `later`.

    `over_crate` puts the crate under the box, and the table under the crate. The table's
    height stays if the box lies on it: before it is held, or held but still `resting`.
    """
    env, everyone = self.env, self.everyone
    on_table = kind == "at_box" or resting
    holders = [] if kind == "at_box" else ["grippers"]
    holders += ["table"] if on_table else []
    found = dict(states.values)
    lowest = over_table(states) + found["layout/table_height"]
    fits = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(24):
      arrange(env, everyone, _TABLE, _RANGES)
      drawn = StartStates.capture(env, everyone).values
      trial = {k: v for k, v in drawn.items() if k.startswith(_SCENE)}
      trial = {**states.values, **trial}
      if kind == "over_crate":
        good = ~fits & self._put_crate_under(trial)
      elif on_table:
        good = ~fits & self._put_table_under(trial, found["layout/table_height"])
      else:
        # Not between the robot and the table, under its top.
        good = ~fits & (lowest > trial["layout/table_height"] + _CLEAR)
      # What is held has to stay clear of a scene that is a little higher, too.
      scene = {k: v.clone() for k, v in trial.items() if k.startswith(_SCENE)}
      if not on_table:
        scene["layout/table_height"] += _CLEAR
        scene["crate/pose"][:, 2] += _CLEAR
      for moment in (states, later) if later else (states,):
        start_at(env, everyone, StartStates({**moment.values, **scene}), everyone)
        good &= ~self._touches(*holders)
      for name, value in trial.items():
        chosen = good.view(-1, *[1] * (value.dim() - 1))
        found[name] = torch.where(chosen, value, found[name])
      fits |= good
      if fits.all():
        break
    found["kind"] = torch.full_like(found["kind"], KINDS.index(kind))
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

  def try_postures_of(self, states: StartStates) -> None:
    """Try the postures of these states at the box first, three times each, as it is never
    twice with the same box at the same place."""
    env = self.env
    poses = states.values["box/pose"]
    _, which = poses.unique(dim=0, return_inverse=True)
    rows = torch.arange(len(poses), device=env.device)
    first = rows.new_full((int(which.max()) + 1,), len(poses))
    first = first.scatter_reduce(0, which, rows, "amin")
    sides = []
    for some in first.split(env.num_envs):
      start_at(env, self.everyone[: len(some)], states, some)
      away = self.box.data.root_link_pos_w[:, None] - self._all_hands()[..., :3]
      sides.append(away.norm(dim=2).argmin(1)[: len(some)])
    joints = states.values["robot/pose"][first, 7:]
    order = torch.cat([torch.randperm(len(first), device=env.device) for _ in range(3)])
    self._postures["low"] = joints[order], torch.cat(sides)[order]

  def _next_postures(self, kind: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Joints of as many robots as there are, and which hand is the one to use."""
    number = self.env.num_envs
    while len(self._postures[kind][1]) < number:
      more = self._draw_postures(low=kind == "low")
      old = self._postures[kind]
      self._postures[kind] = tuple(
        torch.cat(both) for both in zip(old, more, strict=True)
      )
    parts = [part.tensor_split([number]) for part in self._postures[kind]]
    self._postures[kind] = tuple(rest for _, rest in parts)
    return parts[0][0], parts[1][0]

  def _draw_postures(self, low: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Joints with a free hand in front of the robot that points down, (m, joints), and
    which hand, (m,). If `low`, it is near a table, with one finger as high as the other."""
    env, default = self.env, self.robot.data.default_joint_pos
    least, most = self.robot.data.soft_joint_pos_limits.unbind(2)
    rows = self.everyone[:, None]
    self._stand(default)
    postures, sides = [], []
    while sum(map(len, sides)) < env.num_envs:
      side = torch.randint(2, (env.num_envs,), device=env.device)
      arm, other = self.arms[side], self.arms[1 - side]
      anywhere = torch.lerp(least, most, torch.rand_like(least))
      near = (default + 0.2 * torch.randn_like(default)).clamp(least, most)
      joints = default.clone()
      joints[rows, arm] = anywhere[rows, arm]
      joints[rows, other] = near[rows, other]
      self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
      with wp.ScopedDevice(env.sim.wp_device):  # Quicker than all of `forward`.
        mjwarp.kinematics(env.sim.wp_model, env.sim.wp_data)
      hand = self.hand(side)
      ahead, aside, up = (hand[:, :3] - env.scene.env_origins).unbind(1)
      out, across, _ = matrix_from_quat(hand[:, 3:])[:, 2].unbind(1)
      good = (0.25 < ahead) & (ahead < 0.80) & (aside.abs() < 0.60) & (out < -0.5)
      if low:
        good &= (0.72 < up) & (up < 1.08) & (across.abs() < 0.26)
      else:
        good &= (0.80 < up) & (up < 1.25)
      postures.append(joints[good])
      sides.append(side[good])
    joints, side = torch.cat(postures)[rows[:, 0]], torch.cat(sides)[rows[:, 0]]
    self.robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
    env.sim.forward()
    free = ~self._touches()
    return joints[free], side[free]

  def _stand(self, joints: torch.Tensor) -> None:
    """Start upright with these joints, and with the scene out of the way."""
    env, everyone = self.env, self.everyone
    env.sim.reset(everyone)
    env.scene.reset(everyone)
    arrange(env, everyone, _TABLE, _RANGES)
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
    half = facts(self.env)["box_half"]
    row = half[:, 0]
    second = torch.rand_like(row) < 0.5
    turn = math.pi * (torch.rand_like(row) - 0.5)
    zero = torch.zeros_like(row)
    about_y = torch.stack([(turn / 2).cos(), zero, (turn / 2).sin(), zero], 1)
    quarter = second * math.pi / 4
    about_x = torch.stack([quarter.cos(), quarter.sin(), zero, zero], 1)
    quat = quat_mul(about_y, about_x)

    shift = 0.5 * (2 * torch.rand_like(row) - 1) * (half[:, 0] - 0.02)
    axes = matrix_from_quat(quat)
    place = shift[:, None] * axes[:, :, 0]
    # How deep the box sits is counted where it reaches in least: held only by a corner, it
    # works its way out when the arm moves.
    enters, _ = _along_fingers(place, axes, half, _PADS)
    low, high = _DEPTH
    place[:, 0] += low + (high - low) * torch.rand_like(row) - enters.amax(1)

    hand = self.hand(side)
    pose = torch.cat(
      [hand[:, :3] + quat_apply(hand[:, 3:], place), quat_mul(hand[:, 3:], quat)], 1
    )
    self.box.write_root_link_pose_to_sim(pose)
    self.box.write_root_link_velocity_to_sim(pose.new_zeros((len(pose), 6)))

  def _put_on_table(
    self, robots: StartStates, side: torch.Tensor
  ) -> tuple[StartStates, torch.Tensor, torch.Tensor]:
    """Lay the box where the hand can close on it, and the table under it: the state, where
    the hand is to go, (n, 7) in the world, and whether there is such a place."""
    number, tries = len(side), 64
    half, hand = robots.values["layout/box_half"], self.hand(side)
    axes = matrix_from_quat(hand[:, 3:])
    out, across, up = axes[:, :, 0], axes[:, :, 1].clone(), axes.new_tensor([0, 0, 1.0])
    # Two hands in three still have to arrive, open.
    draw = torch.rand((number, 2), device=side.device)
    goal = hand.clone()
    goal[:, :3] += (0.02 + 0.13 * draw[:, :1]) * (draw[:, 1:] < 0.67) * out

    # On a long face, with a short side from finger to finger.
    across[:, 2] = 0
    across /= across.norm(dim=1, keepdim=True)
    up = up.expand(number, 3)
    long = torch.linalg.cross(across, up)
    second = torch.rand(number, 1, device=side.device) < 0.5
    turned = torch.stack([long, across, up], 2)
    turned = torch.where(second[..., None], torch.stack([-long, up, across], 2), turned)
    tall = torch.where(second, half[:, 1:2], half[:, 2:])

    # From the lowest corner of the fingers to the table, and along the box.
    corners = torch.cartesian_prod(
      *axes.new_tensor([[-0.049, 0.020], [-0.067, 0.067], [-0.017, 0.017]])
    )
    lowest = (corners @ axes[:, 2, :, None]).amin(1)
    over = -lowest + 0.004 + 0.02 * torch.rand((number, tries), device=side.device)
    along = 2 * torch.rand((number, tries), device=side.device) - 1
    along = along * (half[:, :1] - 0.015)
    places = goal[:, None, :3] + along[..., None] * long[:, None]
    places[..., 2] += tall - over

    away = (places - goal[:, None, :3]) @ axes
    relative = (axes.mT @ turned)[:, None].expand(-1, tries, 3, 3).flatten(0, 1)
    halves = half[:, None].expand(-1, tries, 3).flatten(0, 1)
    enters, leaves = _along_fingers(away.flatten(0, 1), relative, halves, _PADS)
    good = (enters < 0.002).all(1) & (leaves > 0.012).all(1)
    # Where the fingers begin, the box would hit them.
    enters, leaves = _along_fingers(
      away.flatten(0, 1), relative, halves, (-0.019, 0.019)
    )
    good &= ((enters > -0.029) | (enters > leaves)).all(1)
    table = goal[:, 2:3] - over
    low, high = _RANGES.table_height
    good = good.view(number, tries) & (low <= table) & (table <= high)
    first = good.float().argmax(1)
    chosen = self.everyone, first

    values = dict(robots.values)
    pose = torch.cat([places[chosen], quat_from_matrix(turned)], 1)
    pose[:, :3] -= self.env.scene.env_origins
    values["box/pose"], values["box/speed"] = pose, 0 * values["box/speed"]
    values["layout/table_height"] = table[chosen]
    aside = pose.new_tensor([_AWAY, 0, 0, 1, 0, 0, 0])
    values["crate/pose"], values["crate/speed"] = (
      0 * pose + aside,
      0 * values["box/speed"],
    )
    # The arm has sagged a little since the posture was chosen.
    aims = (axes[:, 2, 0] < -0.5) & (axes[:, 2, 1].abs() < 0.26)
    return StartStates(values), goal, aims & good[chosen] & self._is_on_table(values)

  def _is_on_table(self, values: dict[str, torch.Tensor]) -> torch.Tensor:
    """Whether all of the box is over the table, 2 cm from its edges at least."""
    edge, depth, width = (
      values[f"layout/table_{n}"] for n in ("edge", "depth", "width")
    )
    pose = values["box/pose"]
    reach = matrix_from_quat(pose[:, 3:]).abs() @ values["layout/box_half"][..., None]
    ahead, aside = reach[:, 0, 0] + 0.02, reach[:, 1, 0] + 0.02
    good = (edge <= pose[:, 0] - ahead) & (pose[:, 0] + ahead <= edge + depth)
    return good & (pose[:, 1].abs() + aside <= width / 2)

  def _put_table_under(
    self, trial: dict[str, torch.Tensor], height: torch.Tensor
  ) -> torch.Tensor:
    """Move the table and the crate on it to this height. Whether the box is on the table,
    5 cm from the crate at least."""
    box, crate = trial["box/pose"], trial["crate/pose"].clone()
    crate[:, 2] = height
    trial["crate/pose"], trial["layout/table_height"] = crate, height
    away = quat_apply_inverse(crate[:, 3:], box[:, :3] - crate[:, :3]).abs()
    axes = matrix_from_quat(crate[:, 3:]).mT @ matrix_from_quat(box[:, 3:])
    reach = (axes.abs() @ trial["layout/box_half"][..., None])[..., 0]
    gap = away[:, :2] - reach[:, :2] - away.new_tensor([LENGTH / 2, WIDTH / 2])
    low_enough = height + crate_height(self.env) <= _RANGES.highest_rim
    return low_enough & (gap.amax(1) >= 0.05) & self._is_on_table(trial)

  def _put_crate_under(self, trial: dict[str, torch.Tensor]) -> torch.Tensor:
    """Move table and crate so that the box is over the opening. Whether that can be."""
    ranges, box = _RANGES, trial["box/pose"]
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

  def _drive(
    self,
    side: torch.Tensor,
    goal: torch.Tensor,
    steps: int,
    only: torch.Tensor | None = None,
  ) -> None:
    """Move the hands, or `only` some, towards these poses, (n, 7) in the world, with their
    arms alone."""
    data, rows = self.env.sim.data, self.everyone[:, None]
    joints = self.robot.indexing.joint_ids[self.arms[side]]
    for _ in range(steps):
      hand = self.hand(side)
      axes, anchors = data.xaxis[rows, joints], data.xanchor[rows, joints]
      moves = torch.linalg.cross(axes, hand[:, None, :3] - anchors)
      jacobian = torch.cat([moves, axes], 2).mT
      turn = quat_box_minus(goal[:, 3:], hand[:, 3:])
      ahead = 10 * (goal[:, :3] - hand[:, :3])
      ahead *= (0.25 / ahead.norm(dim=1, keepdim=True)).clamp(max=1)
      wanted = torch.cat([ahead, (4 * turn).clamp(-1, 1)], 1)[..., None]
      damped = jacobian @ jacobian.mT + 0.03**2 * torch.eye(6, device=goal.device)
      speeds = (jacobian.mT @ torch.linalg.solve(damped, wanted))[..., 0]
      action = hold_still(self.env)
      columns = self.commands[side]
      action[rows, columns] = (
        speeds * self.env.step_dt / self.upper_body.max_step[columns]
      )
      if only is not None:
        action[rows, columns] *= only[:, None]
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
    return self._all_hands()[self.everyone, side]

  def _all_hands(self) -> torch.Tensor:
    return self.robot.data.body_link_pose_w[:, self.hands]

  def _moves(self, side: torch.Tensor) -> torch.Tensor:
    """How far the hand gets in the next second of holding still, at most, in metres."""
    start = self.hand(side)[:, :3]
    most = torch.zeros_like(start[:, 0])
    for _ in range(round(1 / self.env.step_dt)):
      self.env.step(hold_still(self.env))
      most = torch.maximum(most, (self.hand(side)[:, :3] - start).norm(dim=1))
    return most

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
    pairs += [(table, crate)]
    holders = {"grippers": [(left, box), (right, box)], "table": [(table, box)]}

    def allowed(pairs: list[tuple[int, int]]) -> torch.Tensor:
      which = torch.zeros((8, 8), dtype=torch.bool, device=env.device)
      one, other = torch.tensor(pairs, device=env.device).unbind(1)
      which[one, other] = which[other, one] = True
      return which

    self._may_touch = allowed(pairs)
    self._may_hold = {name: allowed(pairs) for name, pairs in holders.items()}

  def _depth(self) -> torch.Tensor:
    """How deep anything is in the box, in metres."""
    contact, number = self.env.sim.data.contact, int(self.env.sim.data.nacon[0])
    box = (contact.geom[:number] == self.box.indexing.geom_ids[0]).any(1)
    worlds, depths = contact.worldid[:number][box].long(), -contact.dist[:number][box]
    none = torch.zeros(self.env.num_envs, device=self.env.device)
    return none.scatter_reduce(0, worlds, depths, "amax")

  def _touches(self, *holders: str) -> torch.Tensor:
    """Whether anything touches what it should not. The box may only touch its `holders`,
    of "grippers" and "table"."""
    contact, number = self.env.sim.data.contact, int(self.env.sim.data.nacon[0])
    one, other = self._part[contact.geom[:number].long()].unbind(1)
    allowed = self._may_touch.clone()
    for holder in holders:
      allowed |= self._may_hold[holder]
    wrong = ~allowed[one, other]
    worlds = contact.worldid[:number][wrong].long()
    touches = torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.env.device)
    touches[worlds] = True
    return touches


def _between(
  one: dict[str, torch.Tensor], other: dict[str, torch.Tensor], part: torch.Tensor
) -> dict[str, torch.Tensor]:
  """The robot and its commands, this part (n,) of the way from one state to the other.

  If both stand in balance, so does, nearly, everything between them.
  """
  mixed = {}
  for name, start in one.items():
    if name.startswith(("robot/", "upper_body/")) and start.is_floating_point():
      share = part.view(-1, *[1] * (start.dim() - 1))
      mixed[name] = torch.lerp(start, other[name], share)
  quat = mixed["robot/pose"][:, 3:7]
  mixed["robot/pose"][:, 3:7] = quat / quat.norm(dim=1, keepdim=True)
  return mixed


def _along_fingers(
  place: torch.Tensor, axes: torch.Tensor, half: torch.Tensor, sides: tuple[float, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
  """Where lines out of a hand, along its x and this far to the sides, enter and leave its
  box, (n, lines) each, in metres from the hand. A line that misses it leaves first.

  The box is at `place` (n, 3) with the axes (n, 3, 3), its columns, in the hand's frame.
  """
  points = place.new_zeros((len(sides), 3))
  points[:, 2] = place.new_tensor(sides)
  start = (points - place[:, None]) @ axes
  way = axes[:, None, 0]
  way = torch.where(way.abs() < 1e-4, 1e-4, way)
  ends = torch.stack([(-half[:, None] - start) / way, (half[:, None] - start) / way])
  return ends.amin(0).amax(2), ends.amax(0).amin(2)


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
  ready = cfg.add_turned_to or cfg.add_way_to
  if ready:
    library = StartStates.load(ready, cfg.device, _TABLE)
  else:
    known = StartStates.load(cfg.renew, cfg.device, _TABLE) if cfg.renew else None
    library, shares = make_grasps(maker, cfg.count, cfg.scenes, known)
    worked = ", ".join(f"{share:.0%} {kind}" for kind, share in shares.items())
    print(f"Of the tries worked {worked}.")
  library.save(cfg.out)  # In case the rest is cut off.
  if not cfg.add_turned_to:
    library = add_way(maker, library, cfg.count)
  library = add_turned(maker, library, cfg.count)
  library.save(cfg.out)
  counts = torch.bincount(library.kind, minlength=len(KINDS)).tolist()
  kinds = ", ".join(f"{n:,} {k}" for n, k in zip(counts, KINDS, strict=True) if n)
  print(f"Saved in {cfg.out}: {kinds}")
  if cfg.film:
    film_grasps(maker, library, cfg.film)
  env.close()


if __name__ == "__main__":
  main(tyro.cli(MakeGraspsCfg))
