"""How often a policy packs the box from the real start, where it fails, and a film.

python -m pal_mjlab.tasks.manipulation.packing.evaluate logs/.../model_1000.pt
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, fields
from itertools import pairwise
from pathlib import Path

import mujoco
import numpy as np
import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from tensordict import TensorDict

from pal_mjlab.photoreal.materials import for_plain_pictures
from pal_mjlab.tasks.manipulation.packing import TASK
from pal_mjlab.tasks.manipulation.packing.camera import (
  CAMERA,
  PackingCamera,
  PackingCameraCfg,
)
from pal_mjlab.tasks.manipulation.packing.progress import STAGES, stages
from pal_mjlab.tasks.manipulation.scenarios.places import facts, places

ENDINGS = (
  "never touched",
  "touched",
  "lifted",
  "over the crate",
  "inside, not let go",
  "let go, not for a second",
  "fell",
  "box lost",
  "crate lost",
  "broken",
  "packed",
)
"""How far a failed episode got, in the order of `STAGES`, or what ended it."""
_FELL = ENDINGS.index("fell")
_ENDED_BY = ("fallen", "box_lost", "crate_lost", "broken", "packed")
"""The terminations of the last five of them."""

Policy = Callable[[TensorDict], torch.Tensor]


@dataclass
class EvaluateCfg:
  checkpoint: tyro.conf.Positional[Path]
  episodes: int = 1000
  robots: int = 500
  film: Path | None = None
  """An mp4 of 8 successes and 8 failures. By default it is put beside the checkpoint."""
  controller: str = "wbc_v2013"
  """Its name, or its folder."""
  noise: bool = True
  """The sensor noise of the training."""
  task: str = TASK
  rooms: Path | None = None
  """A list of rooms, for a task with a camera, instead of the backgrounds."""
  backgrounds: str = ""
  """Such as `showroom`, or `rooms:3,showroom:1`. By default the scanned rooms alone, so that
  results can be compared."""
  seed: int = 0
  device: str = "cuda:0"


@dataclass
class Episodes:
  """One row each, on the CPU."""

  success: torch.Tensor
  ending: torch.Tensor
  """A number of `ENDINGS`."""
  crate: torch.Tensor
  """How high the crate is, metres."""
  box_long: torch.Tensor
  """Its longest side, metres."""
  distance: torch.Tensor
  """From the robot's base to the box, seen from above, metres."""
  aside: torch.Tensor
  """How far the box is to the left of the robot, metres."""
  seconds: torch.Tensor

  def __len__(self) -> int:
    return len(self.success)


def run_episodes(
  env: ManagerBasedRlEnv,
  policy: Policy,
  number: int,
  seed: int = 0,
  film: Film | None = None,
) -> Episodes:
  """The first episode of every robot after a reset, as often as it takes. So long and
  short episodes count the same."""
  batches = []
  for batch in range(math.ceil(number / env.num_envs)):
    env.reset(seed=seed + batch)
    recorder = film if batch == 0 else None
    batches.append(_run_batch(env, policy, recorder))
  every = {f.name: [getattr(b, f.name) for b in batches] for f in fields(Episodes)}
  return Episodes(**{name: torch.cat(parts)[:number] for name, parts in every.items()})


@torch.no_grad()
def _run_batch(env: ManagerBasedRlEnv, policy: Policy, film: Film | None) -> Episodes:
  told = facts(env)
  crate = places(env).crate_heights[told["crate"]].cpu()
  box_long = 2 * told["box_half"][:, 0].cpu()
  place = (env.scene["box"].data.root_link_pos_w - env.scene.env_origins)[:, :2].cpu()
  # A policy may remember what it saw. mjlab's own policies all have a `reset`.
  forget = getattr(policy, "reset", lambda dones=None: None)
  forget()
  reached = torch.zeros(
    (env.num_envs, len(STAGES)), dtype=torch.bool, device=env.device
  )
  ending = torch.full((env.num_envs,), -1, device=env.device)
  steps = torch.zeros_like(ending)
  for step in range(env.max_episode_length):
    running = ending < 0
    if film is not None:
      film.take(env, running)
    if not running.any():
      break
    observations = TensorDict(dict(env.obs_buf), batch_size=[env.num_envs])
    env.step(policy(observations))
    forget(env.termination_manager.dones)
    ended = env.termination_manager.dones & running
    # The furthest stage: the number of the last one that was reached, plus one.
    ranks = torch.arange(1, len(STAGES) + 1, device=env.device)
    how = (reached * ranks).amax(1)
    for number, name in enumerate(_ENDED_BY, start=_FELL):
      how[env.termination_manager.get_term(name)] = number
    ending[ended], steps[ended] = how[ended], step + 1
    still = running & ~ended
    reached[still] |= stages(env)[still]
  ending = ending.cpu()
  if film is not None:
    film.endings = ending
  return Episodes(
    success=ending == ENDINGS.index("packed"),
    ending=ending,
    crate=crate,
    box_long=box_long,
    distance=place.norm(dim=1),
    aside=place[:, 1],
    seconds=steps.cpu() * env.step_dt,
  )


def interval(good: int, number: int) -> tuple[float, float]:
  """Where the true share lies with 95 % certainty, after Wilson."""
  z, share = 1.96, good / number
  middle = share + z**2 / (2 * number)
  half = z * math.sqrt(share * (1 - share) / number + z**2 / (4 * number**2))
  low, high = ((middle + sign * half) / (1 + z**2 / number) for sign in (-1, 1))
  return max(0.0, low) if good else 0.0, min(1.0, high) if good < number else 1.0


def table_of(episodes: Episodes) -> dict[str, list[tuple[str, int, int]]]:
  """For each way to split the episodes: name, successes and number of every part."""

  def split(values: torch.Tensor, limits: tuple[float, ...], names: tuple[str, ...]):
    part = torch.bucketize(values, torch.tensor(limits))
    return [
      (name, int(episodes.success[part == i].sum()), int((part == i).sum()))
      for i, name in enumerate(names)
    ]

  heights = episodes.crate.unique().tolist()
  between = tuple((low + high) / 2 for low, high in pairwise(heights))
  names = tuple(f"{1000 * height:.0f} mm" for height in heights)
  return {
    "crate": split(episodes.crate, between, names),
    "box": split(
      episodes.box_long, (0.103, 0.127), ("8-10 cm", "10-13 cm", "13-15 cm")
    ),
    "distance": split(
      episodes.distance,
      (0.5, 0.65, 0.8),
      ("under 50 cm", "50-65 cm", "65-80 cm", "over 80 cm"),
    ),
    "side": split(episodes.aside, (-0.2, 0.2), ("right", "middle", "left")),
  }


def report(episodes: Episodes) -> str:
  def line(name: str, good: int, number: int) -> str:
    if number == 0:
      return f"  {name:<26} none"
    low, high = interval(good, number)
    return f"  {name:<26}{good / number:6.1%}  ({low:.1%} to {high:.1%}) of {number}"

  number = len(episodes)
  lines = [line("success", int(episodes.success.sum()), number)]
  for part, rows in table_of(episodes).items():
    lines += [part, *(line(*row) for row in rows)]
  lines.append("endings")
  counts = torch.bincount(episodes.ending, minlength=len(ENDINGS)).tolist()
  lines += [
    f"  {name:<26}{count / number:6.1%}  {count}"
    for name, count in zip(ENDINGS, counts, strict=True)
    if count
  ]
  if episodes.success.any():
    lines.append(
      f"median time to success {episodes.seconds[episodes.success].median():.1f} s"
    )
  return "\n".join(lines)


class Film:
  """Keeps how the first batch moves, to draw 8 successes and 8 failures afterwards.

  If there is a camera, its pictures are shown in the corner. As they take 10 MB each time,
  only the first robots are then filmed.
  """

  _STATE = ("qpos", "mocap_pos", "mocap_quat")
  _ROBOTS_WITH_PICTURES = 128

  def __init__(self, env: ManagerBasedRlEnv) -> None:
    self.model = copy.copy(env.sim.mj_model)
    for_plain_pictures(self.model)
    self.origins = env.scene.env_origins.cpu().numpy()
    self.fps = round(0.5 / env.step_dt)
    self.endings = torch.empty(0)
    self._steps = 0
    self._sizes: dict[str, np.ndarray] = {}
    self._last: dict[str, torch.Tensor] = {}
    self._frames: list[dict[str, np.ndarray]] = []
    self._camera: PackingCamera | None = env.scene.sensors.get(CAMERA)
    self._pictures: list[np.ndarray] = []
    self._picture_of_frame: list[int] = []

  def take(self, env: ManagerBasedRlEnv, running: torch.Tensor) -> None:
    """Every other step. Robots whose episode is over stay as they were."""
    if self._steps == 0:
      names = ("geom_pos", "geom_size")
      self._sizes = {n: getattr(env.sim.model, n).cpu().numpy() for n in names}
      self._last = {n: getattr(env.sim.data, n).clone() for n in self._STATE}
    if self._steps % 2 == 0:
      for name, last in self._last.items():
        last[running] = getattr(env.sim.data, name)[running]
      self._frames.append({n: last.cpu().numpy() for n, last in self._last.items()})
      self._take_pictures(running)
    self._steps += 1

  def _take_pictures(self, running: torch.Tensor) -> None:
    if self._camera is None:
      return
    pictures = self._camera.data.rgb[: self._ROBOTS_WITH_PICTURES].cpu().numpy()
    if self._pictures:
      over = ~running[: len(pictures)].cpu().numpy()
      pictures[over] = self._pictures[-1][over]
    if not self._pictures or not np.array_equal(pictures, self._pictures[-1]):
      self._pictures.append(pictures)
    self._picture_of_frame.append(len(self._pictures) - 1)

  def save(self, path: Path, size: tuple[int, int] = (360, 270)) -> None:
    """Successes in the left half, failures in the right one."""
    from moviepy import ImageSequenceClip
    from PIL import Image, ImageDraw

    filmed = self.endings[: len(self._pictures[0])] if self._pictures else self.endings
    packed = filmed == ENDINGS.index("packed")
    halves = [which.nonzero()[:8, 0].tolist() for which in (packed, ~packed)]
    width, height = size
    model, data = self.model, mujoco.MjData(self.model)
    model.vis.global_.offwidth, model.vis.global_.offheight = size
    model.vis.quality.offsamples = 0
    model.vis.headlight.ambient[:] = 0.5
    model.vis.headlight.diffuse[:] = 0.5
    model.stat.extent = 2.0
    renderer, camera = mujoco.Renderer(model, height, width), mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = 1.9, 145, -28
    images = []
    for number, frame in enumerate(self._frames):
      sheet = Image.new("RGB", (4 * width, 4 * height))
      for half, robots in enumerate(halves):
        for place, robot in enumerate(robots):
          for name, values in self._sizes.items():
            getattr(model, name)[:] = values[robot]
          for name, values in frame.items():
            getattr(data, name)[:] = values[robot]
          mujoco.mj_forward(model, data)
          camera.lookat[:] = self.origins[robot] + (0.4, 0, 0.95)
          renderer.update_scene(data, camera)
          tile = Image.fromarray(renderer.render())
          if self._pictures:
            seen = self._pictures[self._picture_of_frame[number]][robot]
            corner = Image.fromarray(seen).resize((width // 2, width * 120 // 424))
            tile.paste(corner, (width - corner.width, 0))
          label = ENDINGS[int(self.endings[robot])]
          ImageDraw.Draw(tile).text((6, 4), label, fill="white" if half else "lime")
          column = 2 * half + place % 2
          sheet.paste(tile, (column * width, place // 2 * height))
      images.append(np.asarray(sheet))
    path.parent.mkdir(parents=True, exist_ok=True)
    ImageSequenceClip(images, fps=self.fps).write_videofile(str(path), logger=None)


def load_policy(
  env: ManagerBasedRlEnv, task: str, checkpoint: Path, device: str
) -> Policy:
  wrapped, agent = RslRlVecEnvWrapper(env), asdict(load_rl_cfg(task))
  runner = load_runner_cls(task)(wrapped, agent, device=device)
  runner.load(
    str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
  )
  return runner.get_inference_policy(device=device)


def judged_env_cfg(cfg: EvaluateCfg) -> ManagerBasedRlEnvCfg:
  """The task from the real start, with the noise that the policy was trained with."""
  env_cfg = load_env_cfg(cfg.task, play=True)
  env_cfg.scene.num_envs = min(cfg.robots, cfg.episodes)
  env_cfg.observations["own"].enable_corruption = cfg.noise
  env_cfg.actions["upper_body"].controller = cfg.controller
  if cfg.rooms is not None or cfg.backgrounds:
    cameras = [s for s in env_cfg.scene.sensors if isinstance(s, PackingCameraCfg)]
    if not cameras:
      raise ValueError(f"{cfg.task} has no camera to show rooms to")
    cameras[0].rooms = str(cfg.rooms or "")
    cameras[0].backgrounds = cfg.backgrounds or cameras[0].backgrounds
  return env_cfg


def main(cfg: EvaluateCfg) -> None:
  env = ManagerBasedRlEnv(judged_env_cfg(cfg), cfg.device)
  policy = load_policy(env, cfg.task, cfg.checkpoint, cfg.device)
  film = Film(env)
  episodes = run_episodes(env, policy, cfg.episodes, cfg.seed, film)
  print(report(episodes), flush=True)
  path = cfg.film or cfg.checkpoint.with_name(f"{cfg.checkpoint.stem}_film.mp4")
  film.save(path)
  print(f"film: {path}")
  env.close()


if __name__ == "__main__":
  main(tyro.cli(EvaluateCfg))
