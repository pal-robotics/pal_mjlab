"""Where episodes start: at stored states, mostly at those the policy learns most from."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import matrix_from_quat

from pal_mjlab.robots.pal_kangaroo.pal_pro_gripper import GripperActuator
from pal_mjlab.tasks.manipulation.mdp.actions import ResumableAction
from pal_mjlab.tasks.manipulation.packing.progress import (
  box_lost,
  done,
  fallen,
  touched,
  way_in,
)
from pal_mjlab.tasks.manipulation.packing.scene import (
  CRATE_ENTITIES,
  SCENE_FIELDS,
  build,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg

KINDS = (
  "real",
  "far_from_box",
  "near_box",
  "turned",
  "at_box",
  "in_hand",
  "over_crate",
  "inside",
  "own_loose",
  "own_held",
  "own_over",
)
"""The real start, those of the library that `make_grasps` fills, and moments of the
policy's own."""

OVER_CRATE = 0.15
"""Metres of `way_in`. A box with less left to go counts as over the crate."""


class StartStates:
  """Whole states of the scene, a row each, that any robot can go on from.

  `values` holds the poses and speeds of robot, box and crate, as MuJoCo has them but from
  the robot's origin, what `build` needs for the same table, box and crate, and what the
  actions and the grippers remember. `kind` is a number of `KINDS`.
  """

  def __init__(self, values: dict[str, torch.Tensor]) -> None:
    self.values = values

  def __len__(self) -> int:
    return len(self.kind)

  @property
  def kind(self) -> torch.Tensor:
    return self.values["kind"]

  @classmethod
  def capture(
    cls, env: ManagerBasedRlEnv, env_ids: torch.Tensor, kind: torch.Tensor | int = 0
  ) -> StartStates:
    """The states of these robots now, at the end of a control step."""
    layout = {name: value[env_ids] for name, value in env.extras["packing"].items()}
    values = {f"layout/{name}": value for name, value in layout.items()}
    origins = env.scene.env_origins[env_ids]
    for name, (places, speeds) in _addresses(env, layout["crate"]).items():
      pose = env.sim.data.qpos[env_ids[:, None], places]
      pose[:, :3] -= origins
      values[f"{name}/pose"] = pose
      values[f"{name}/speed"] = env.sim.data.qvel[env_ids[:, None], speeds]
    for name, memory in _memories(env).items():
      for part, value in memory.state(env_ids).items():
        values[f"{name}/{part}"] = value
    values["kind"] = torch.zeros_like(layout["crate"]) + kind
    return cls(values)

  def apply(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, rows: torch.Tensor
  ) -> None:
    """Put these robots into these rows. For reset events that require `SCENE_FIELDS`."""
    values = {name: value[rows] for name, value in self.values.items()}

    def part(name: str) -> dict[str, torch.Tensor]:
      start = f"{name}/"
      return {
        k.removeprefix(start): v for k, v in values.items() if k.startswith(start)
      }

    layout = part("layout")
    build(env, env_ids, layout, values["box/pose"], values["crate/pose"])
    origins = env.scene.env_origins[env_ids]
    for name, (places, speeds) in _addresses(env, layout["crate"]).items():
      pose = values[f"{name}/pose"]
      pose[:, :3] += origins
      env.sim.data.qpos[env_ids[:, None], places] = pose
      env.sim.data.qvel[env_ids[:, None], speeds] = values[f"{name}/speed"]
    for name, memory in _memories(env).items():
      memory.restore(env_ids, part(name))

  def over_table(self) -> torch.Tensor:
    """(n,) metres from the table's top up to the lowest corner of the box."""
    pose, half = self.values["box/pose"], self.values["layout/box_half"]
    tall = (matrix_from_quat(pose[:, 3:])[:, 2].abs() * half).sum(1)
    return pose[:, 2] - tall - self.values["layout/table_height"]

  def are_finite(self) -> torch.Tensor:
    """(n,) whether a state has neither NaN nor infinity in any part."""
    finite = torch.ones(len(self), dtype=torch.bool, device=self.kind.device)
    for value in self.values.values():
      good = value.isfinite()
      finite &= good.flatten(1).all(1) if good.dim() > 1 else good
    return finite

  def take(self, rows: torch.Tensor) -> StartStates:
    return StartStates({name: value[rows] for name, value in self.values.items()})

  def first(self, number: int) -> StartStates:
    return StartStates({name: value[:number] for name, value in self.values.items()})

  def put(self, rows: torch.Tensor, states: StartStates) -> None:
    for name, value in self.values.items():
      value[rows] = states.values[name]

  @staticmethod
  def join(parts: list[StartStates]) -> StartStates:
    names = parts[0].values
    return StartStates(
      {k: torch.cat([part.values[k] for part in parts]) for k in names}
    )

  def save(self, path: Path) -> None:
    """With the names of the kinds, whose numbers may change."""
    path.parent.mkdir(parents=True, exist_ok=True)
    values = {name: value.cpu() for name, value in self.values.items()}
    torch.save({"kinds": KINDS, "values": values}, path)

  @classmethod
  def load(cls, path: Path, device: str) -> StartStates:
    content = torch.load(path, map_location=device, weights_only=True)
    if "kinds" not in content:
      raise ValueError(f"{path} does not name its kinds of start: make it again")
    values, names = content["values"], content["kinds"]
    numbers = torch.tensor([KINDS.index(name) for name in names], device=device)
    values["kind"] = numbers[values["kind"]]
    for name in ("layout/table_aside", "layout/table_turn"):  # Once there were none.
      values.setdefault(name, torch.zeros_like(values["layout/table_edge"]))
    return cls(values)


def start_at(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  states: StartStates,
  rows: torch.Tensor,
) -> None:
  """Reset these robots into these rows, whatever the environment's events are."""
  env.sim.reset(env_ids)
  env.scene.reset(env_ids)
  states.apply(env, env_ids, rows)
  env.action_manager.reset(env_ids)
  env.scene.write_data_to_sim(env_ids)
  env.sim.forward()


def _addresses(
  env: ManagerBasedRlEnv, crate: torch.Tensor
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
  """Where MuJoCo keeps the positions and speeds of what moves, given the crates in use:
  (n, ...) each, or (1, ...) if it is the same for every robot."""
  robot, box = env.scene["robot"].indexing, env.scene["box"].indexing
  crates = [env.scene[name].indexing for name in CRATE_ENTITIES]
  return {
    "robot": (
      torch.cat([robot.free_joint_q_adr, robot.joint_q_adr])[None],
      torch.cat([robot.free_joint_v_adr, robot.joint_v_adr])[None],
    ),
    "box": (box.free_joint_q_adr[None], box.free_joint_v_adr[None]),
    "crate": (
      torch.stack([one.free_joint_q_adr for one in crates])[crate],
      torch.stack([one.free_joint_v_adr for one in crates])[crate],
    ),
  }


def _memories(env: ManagerBasedRlEnv) -> dict[str, ResumableAction | GripperActuator]:
  """What remembers something from step to step that a reset clears."""
  actions = env.action_manager
  terms = {name: actions.get_term(name) for name in actions.active_terms}
  found = {name: t for name, t in terms.items() if isinstance(t, ResumableAction)}
  for actuator in env.scene["robot"].actuators:
    if isinstance(actuator, GripperActuator):
      found["fingers"] = actuator
  return found


def shares_of_kinds(success: torch.Tensor, stored: torch.Tensor) -> torch.Tensor:
  """How often each kind is used, given its success, and whether there are any of it.

  Real starts get as much as they succeed and at least a fifth. The rest goes mostly to
  kinds that succeed about two times in three, where there is the most to learn. Those that
  still fail get half as much: what lies ahead of the policy is learned from them alone. What
  is nearly mastered gets hardly any. The policy's own moments get at most a quarter of the
  rest: most of them are of what it can do already.
  """
  best = 2 / 3
  width = torch.where(success > best, 0.12, 0.8)
  weight = (torch.exp(-(((success - best) / width) ** 2)) + 0.02) * stored
  weight[0] = 0.0
  own = torch.tensor([kind.startswith("own") for kind in KINDS], device=weight.device)
  others = weight[~own].sum()
  if others > 0:
    weight[own] *= (others / 3 / weight[own].sum().clamp(min=1e-9)).clamp(max=1.0)
  rest = weight.sum()
  real = torch.where(rest > 0, success[0].clamp(min=0.2), 1.0)
  shares = weight / rest.clamp(min=1e-9) * (1 - real)
  shares[0] = real
  return shares


class RecentSuccess:
  """The share of each kind's last episodes that succeeded, and 0.5 before the first."""

  def __init__(self, episodes: int, device: str) -> None:
    self._last = torch.zeros((len(KINDS), episodes), device=device)
    self._count = [0] * len(KINDS)

  def add(self, kind: torch.Tensor, success: torch.Tensor) -> None:
    """Take note of episodes that ended. Those of kind -1 do not count."""
    episodes = self._last.shape[1]
    for number, count in enumerate(self._count):
      new = success[kind == number][-episodes:].float()
      places = torch.arange(count, count + len(new), device=new.device) % episodes
      self._last[number, places] = new
      self._count[number] += len(new)

  def mean(self) -> torch.Tensor:
    known = torch.tensor(self._count, device=self._last.device)
    known = known.clamp(max=self._last.shape[1])
    return torch.where(known > 0, self._last.sum(1) / known.clamp(min=1), 0.5)


class StartSampler:
  """Reset event after `arrange`: some robots start at a stored state instead.

  Parameters: `library`, the file of a `StartStates`; `own`, how many of the policy's own
  moments are kept, which takes `keep_moments` as a step event; and `success`, the
  termination that ends the episodes that succeed.
  """

  model_fields = SCENE_FIELDS

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv) -> None:
    library = StartStates.load(Path(cfg.params["library"]), env.device)
    own = cfg.params.get("own", 4096)
    room = {k: v.new_zeros((own, *v.shape[1:])) for k, v in library.values.items()}
    self.states = StartStates.join([library, StartStates(room)])
    """The library, and behind it the own moments. Rows that are still free have kind 0."""
    self.success = RecentSuccess(500, env.device)
    self.kind = torch.full((env.num_envs,), -1, device=env.device)
    """How the running episode of each robot started, a number of `KINDS`."""
    self._first_own, self._own, self._kept = len(library), own, 0
    self._moment = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    library: str,
    own: int = 4096,
    success: str = "packed",
  ) -> None:
    del library, own
    ended = env_ids[env.termination_manager.dones[env_ids]]
    self.success.add(self.kind[ended], env.termination_manager.get_term(success)[ended])

    stored = torch.bincount(self.states.kind, minlength=len(KINDS))
    succeeded = self.success.mean()
    shares = shares_of_kinds(succeeded, stored > 0)
    kind = torch.multinomial(shares, len(env_ids), replacement=True)
    self.kind[env_ids] = kind
    # Sorted by kind, the rows of each are in one piece.
    first, order = stored.cumsum(0) - stored, self.states.kind.argsort()
    places = (
      first[kind] + (torch.rand(len(kind), device=env.device) * stored[kind]).long()
    )
    elsewhere = kind > 0
    self.states.apply(env, env_ids[elsewhere], order[places[elsewhere]])

    last = env.max_episode_length + 1
    self._moment[env_ids] = torch.randint(1, last, (len(env_ids),), device=env.device)
    log = env.extras["log"]
    for number, name in enumerate(KINDS):
      log[f"Starts/success_{name}"] = succeeded[number]
      log[f"Starts/share_{name}"] = shares[number]

  def keep(self, env: ManagerBasedRlEnv) -> None:
    """Store the robots that are at their moment, one at random in each episode, unless
    they have failed, are done or are broken. The newest replace the oldest."""
    due = env.episode_length_buf == self._moment
    good = due & ~fallen(env) & ~box_lost(env) & ~done(env)
    env_ids = good.nonzero()[-self._own :, 0]
    held = torch.where(touched(env), KINDS.index("own_held"), KINDS.index("own_loose"))
    kind = torch.where(way_in(env) < OVER_CRATE, KINDS.index("own_over"), held)
    moments = StartStates.capture(env, env_ids, kind[env_ids])
    moments = moments.take(moments.are_finite())
    places = torch.arange(self._kept, self._kept + len(moments), device=env.device)
    self._kept += len(moments)
    self.states.put(self._first_own + places % self._own, moments)


def keep_moments(env: ManagerBasedRlEnv, env_ids: None, sampler: str) -> None:
  """Step event: let the `StartSampler` of this name store moments of the episodes."""
  del env_ids
  env.event_manager.get_term_cfg(sampler).func.keep(env)
