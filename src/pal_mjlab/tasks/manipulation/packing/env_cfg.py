"""The packing task: one small box into a crate, with either hand, in any `Scenario` that offers
what it needs, before any background."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import (
  action_rate_l2,
  base_ang_vel,
  joint_pos_limits,
  joint_pos_rel,
  joint_vel_rel,
  last_action,
  nan_detection,
  projected_gravity,
  reset_joints_by_offset,
  time_out,
)
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer import ViewerConfig

from pal_mjlab.photoreal.backgrounds import FOR_JUDGING, FOR_TRAINING
from pal_mjlab.tasks.manipulation.mdp.actions import (
  GripperActionCfg,
  UpperBodyActionCfg,
  action_target,
)
from pal_mjlab.tasks.manipulation.packing import observations as seen
from pal_mjlab.tasks.manipulation.packing.camera import (
  PackingCameraCfg,
  Patches,
  image_is_new,
  look_events,
)
from pal_mjlab.tasks.manipulation.packing.hardening import (
  HARDER_LOOK,
  Hardening,
  hardening_events,
)
from pal_mjlab.tasks.manipulation.packing.progress import (
  IN_VIEW_WEIGHT,
  STAGES,
  box_lost,
  crate_lost,
  crate_push,
  fallen,
  hard_contact,
  in_view,
  loose_speed,
  packed,
  packing_reward,
  stages,
)
from pal_mjlab.tasks.manipulation.packing.scene import (
  packing_scene_cfg,
  packing_sim_cfg,
)
from pal_mjlab.tasks.manipulation.packing.starts import (
  KINDS,
  RecentSuccess,
  StartSampler,
  keep_moments,
)
from pal_mjlab.tasks.manipulation.scenarios.places import log_name, places
from pal_mjlab.tasks.manipulation.scenarios.scenario import Scenario
from pal_mjlab.tasks.manipulation.scenarios.scene import scene_events, term_name

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

_MOVED = ("pelvis_[12]_joint", "arm_.*", r"leg_(left|right)_(1|2|3|length|4|5)_joint")
"""The joints with a motor, without the grippers."""
_JOINT_SPEED = 1.0
"""rad/s. The hands need about a second to the box. At 2 rad/s the same noise moves them
twice as far, and there are 5 to 15 mm to each side of the box in the open fingers."""
_POSTURE = 0.1
"""Radians. How far the waist and each joint of the arms may be from their usual start."""


class Starts(StartSampler):
  """The `StartSampler`, or real starts only if `library` is empty."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv) -> None:
    self._stored = bool(cfg.params["library"])
    if self._stored:
      super().__init__(cfg, env)
      return
    self.scenario = cfg.params["scenario"]
    print(
      f"[INFO] No library of starts for {self.scenario.name}: every episode there begins "
      "at the real start."
    )
    self.success = RecentSuccess(500, env.device)
    self.kind = torch.full((env.num_envs,), -1, device=env.device)

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor,
    scenario: Scenario,
    **params,
  ) -> None:
    if self._stored:
      super().__call__(env, env_ids, scenario, **params)
      return
    env_ids = places(env).in_scenario(scenario, env_ids)
    ended = env_ids[env.termination_manager.dones[env_ids]]
    success = env.termination_manager.get_term("packed")
    self.success.add(self.kind[ended], success[ended])
    self.kind[env_ids] = 0
    start = log_name(env, scenario)
    env.extras["log"][f"Starts/{start}success_real"] = self.success.mean()[0]
    env.extras["log"][f"Starts/{start}share_real"] = 1.0

  def keep(self, env: ManagerBasedRlEnv) -> None:
    if self._stored:
      self._moment[crate_lost(env)] = -1  # Nothing is to be learned from there.
      super().keep(env)


class Journal:
  """Step event: logs in how many of the last 500 episodes of each scenario and kind of start
  the box got as far as each of `STAGES`.

  Parameters: `samplers`, the names of the events that are a `Starts`.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv) -> None:
    self.reached = torch.zeros(
      (env.num_envs, len(STAGES)), dtype=torch.bool, device=env.device
    )
    samplers = cfg.params["samplers"]
    self._shares = {
      sampler: {name: RecentSuccess(500, "cpu") for name in STAGES}
      for sampler in samplers
    }
    self._known: dict[str, set[int]] = {sampler: set() for sampler in samplers}

  def __call__(
    self, env: ManagerBasedRlEnv, env_ids: None, samplers: tuple[str, ...]
  ) -> None:
    del env_ids
    self.reached |= stages(env)
    for name in samplers:
      self._note(env, name)

  def _note(self, env: ManagerBasedRlEnv, name: str) -> None:
    sampler: Starts = env.event_manager.get_term_cfg(name).func
    kind, known = sampler.kind, self._known[name]
    ended = env.termination_manager.dones & (kind >= 0)
    rows = torch.cat([kind[:, None], self.reached], 1)[ended].cpu()
    if len(rows) == 0:
      return
    known |= set(rows[:, 0].tolist())
    start = log_name(env, sampler.scenario)
    for number, (stage, shares) in enumerate(self._shares[name].items(), start=1):
      shares.add(rows[:, 0], rows[:, number] > 0)
      for one, share in zip(KINDS, shares.mean().tolist(), strict=True):
        if KINDS.index(one) in known:
          env.extras["log"][f"Stages/{start}{one}_{stage}"] = share

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    self.reached[slice(None) if env_ids is None else env_ids] = False


def own_terms() -> dict[str, ObservationTermCfg]:
  """What the robot feels of itself."""
  moved = SceneEntityCfg("robot", joint_names=_MOVED)

  def term(func, noise: float = 0.0, **params) -> ObservationTermCfg:
    noisy = UniformNoiseCfg(n_min=-noise, n_max=noise) if noise else None
    return ObservationTermCfg(func=func, params=params, noise=noisy)

  return {
    "joint_pos": term(joint_pos_rel, 0.01, asset_cfg=moved),
    "joint_vel": term(joint_vel_rel, 0.5, asset_cfg=moved),
    # What follows from the joints, so that the policy need not learn the arm's geometry.
    "hands_place": term(seen.hands_place, 0.005),
    "hands_axes": term(seen.hands_axes, 0.02),
    "grippers": term(seen.gripper_openings, 0.001),
    "gravity": term(projected_gravity, 0.05),
    "turning": term(base_ang_vel, 0.2),
    "target": term(action_target, action_name="upper_body"),
    "gripper_target": term(action_target, action_name="grippers"),
    "last_action": term(last_action),
  }


def state_terms() -> dict[str, ObservationTermCfg]:
  """What only the simulation knows: the true state of box, crate and table."""
  names = ("box_place", "box_axes", "box_speed", "box_size", "box_mass", "hands_to_box")
  names += (
    "box_in_hands",
    "hands_on_box",
    "crate_place",
    "crate_turn",
    "crate_size",
    "table_place",
  )
  names += ("way_left",)
  return {name: ObservationTermCfg(func=getattr(seen, name)) for name in names}


def packing_env_cfg(
  scenarios: Sequence[Scenario],
  num_envs: int = 1,
  starts: Mapping[str, str] | None = None,
  play: bool = False,
) -> ManagerBasedRlEnvCfg:
  """The task in one scenario, or in several that share the robots.

  `starts` names a library of starts for scenarios, which their folders say how to make.
  Without one, and in `play`, every episode begins at the real start.

  The groups `own`, `critic` and `where` are also what a policy that sees images needs.
  """
  own, state = own_terms(), state_terms()
  events = scene_events(scenarios)
  arms = SceneEntityCfg("robot", joint_names=("pelvis_2_joint", "arm_.*"))
  events["posture"] = EventTermCfg(
    func=reset_joints_by_offset,
    mode="reset",
    params={
      "position_range": (-_POSTURE, _POSTURE),
      "velocity_range": (0.0, 0.0),
      "asset_cfg": arms,
    },
  )
  samplers = tuple(term_name("starts", one, scenarios) for one in scenarios)
  libraries = {} if play else starts or {}
  for sampler, scenario in zip(samplers, scenarios, strict=True):
    library = {"scenario": scenario, "library": libraries.get(scenario.name, "")}
    events[sampler] = EventTermCfg(func=Starts, mode="reset", params=library)
  for sampler, scenario in zip(samplers, scenarios, strict=True):
    events[term_name("moments", scenario, scenarios)] = EventTermCfg(
      func=keep_moments, mode="step", params={"sampler": sampler}
    )
  events["journal"] = EventTermCfg(
    func=Journal, mode="step", params={"samplers": samplers}
  )
  for scenario in scenarios:
    events |= scenario.events()
  return ManagerBasedRlEnvCfg(
    scene=packing_scene_cfg(num_envs, scenarios),
    observations={
      "own": ObservationGroupCfg(own, enable_corruption=not play),
      "state": ObservationGroupCfg(state),
      "critic": ObservationGroupCfg({**own, **state}),
      "where": ObservationGroupCfg({"where": ObservationTermCfg(func=seen.where)}),
    },
    actions={
      "upper_body": UpperBodyActionCfg(joint_speed=_JOINT_SPEED),
      "grippers": GripperActionCfg(),
    },
    events=events,
    rewards={
      "packing": RewardTermCfg(func=packing_reward, weight=1.0),
      "in_view": RewardTermCfg(func=in_view, weight=IN_VIEW_WEIGHT),
      "action_rate": RewardTermCfg(func=action_rate_l2, weight=-0.003),
      "joint_limits": RewardTermCfg(
        func=joint_pos_limits, weight=-10.0, params={"asset_cfg": arms}
      ),
      # 0.01 at every step of 0.02 s.
      "hard_contact": RewardTermCfg(func=hard_contact, weight=-0.5),
      # A knock of 100 N lasts one step. It costs as much as dropping the box by 5 cm.
      "crate_push": RewardTermCfg(func=crate_push, weight=-20.0),
      # For every metre that the box is pushed, falls or flies.
      "loose_box": RewardTermCfg(func=loose_speed, weight=-8.0),
    },
    terminations={
      "time_out": TerminationTermCfg(func=time_out, time_out=True),
      "packed": TerminationTermCfg(func=packed, time_out=True),
      "fallen": TerminationTermCfg(func=fallen),
      "box_lost": TerminationTermCfg(func=box_lost),
      "crate_lost": TerminationTermCfg(func=crate_lost),
      "broken": TerminationTermCfg(func=nan_detection),
    },
    sim=packing_sim_cfg(),
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY,
      entity_name="robot",
      body_name="base_link",
      distance=3.0,
      elevation=-20.0,
      azimuth=140.0,
    ),
    decimation=4,
    episode_length_s=10.0,
  )


def packing_camera_env_cfg(
  scenarios: Sequence[Scenario],
  num_envs: int = 1,
  starts: Mapping[str, str] | None = None,
  play: bool = False,
  backgrounds: str = "",
  rooms: str = "",
  textures: str = "",
  backbone: str = "",
) -> ManagerBasedRlEnvCfg:
  """The same task from images. What differs is only what the policy gets.

  `backgrounds` are names from the library with their shares, for all scenarios alike. Without
  them it is `FOR_TRAINING`, and in `play` `FOR_JUDGING`.

  The three folders are described in `PackingCameraCfg` and `Patches`. Without them, they are
  looked for under the folder in the environment variable PAL_PHOTOREAL_DATA. `play` allows
  the rooms that are kept for testing.
  """
  cfg = packing_env_cfg(scenarios, num_envs, starts, play)
  camera = PackingCameraCfg(
    backgrounds=backgrounds or (FOR_JUDGING if play else FOR_TRAINING),
    rooms=rooms,
    textures=textures,
    for_testing=play,
  )
  cfg.scene.sensors = (camera, *cfg.scene.sensors)  # `sensors.0` on the command line
  cfg.events |= look_events(scenarios)
  if not play:
    harder = Hardening()
    camera.delay, camera.delay_spread = harder.image_delay, harder.image_delay_spread
    cfg.events |= hardening_events(harder, scenarios)
    cfg.events["look"].params["ranges"] = HARDER_LOOK
  del cfg.observations["state"]
  patches = ObservationTermCfg(func=Patches, params={"backbone": backbone})
  cfg.observations["patches"] = ObservationGroupCfg({"patches": patches})
  cfg.observations["fresh"] = ObservationGroupCfg(
    {"fresh": ObservationTermCfg(func=image_is_new)}
  )
  cfg.observations["in_view"] = ObservationGroupCfg(
    {"box": ObservationTermCfg(func=seen.box_in_picture)}
  )
  return cfg
