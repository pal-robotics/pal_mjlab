"""How many images per second, and how much GPU memory they take.

python -m pal_mjlab.photoreal.bench --packs PACK [PACK ...] --encoder FOLDER --physics
"""

import json
import math
import os
import re
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import tyro
import warp as wp
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import joint_pos_rel
from mjlab.managers.observation_manager import (
  ObservationGroupCfg,
  ObservationTermCfg,
)
from mjlab.scene import Scene
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation

from pal_mjlab.photoreal.camera_model import CameraModel
from pal_mjlab.photoreal.camera_mount import TORSO_D435I
from pal_mjlab.photoreal.demo_env import demo_env_cfg
from pal_mjlab.photoreal.demo_scene import manipulation_scene_cfg, write_default_state
from pal_mjlab.photoreal.encoder import PatchEncoder
from pal_mjlab.photoreal.foreground import RaywarpForeground
from pal_mjlab.photoreal.light import PEAK, split_light
from pal_mjlab.photoreal.materials import add_library
from pal_mjlab.photoreal.motion import PixelMotion
from pal_mjlab.photoreal.room import EnvRooms, RoomPool, all_of, draw_room
from pal_mjlab.photoreal.shadows import SceneShadows
from pal_mjlab.tasks.manipulation.eurobox.events import eurobox_materials
from pal_mjlab.tasks.manipulation.packing.scene import (
  CRATE_ENTITIES,
  PackingRanges,
  packing_events,
  packing_scene_cfg,
  packing_sim_cfg,
)

_POSES = 16
_STEPS = 5
"""Control steps to an image: 50 and 10 Hz."""


@dataclass
class BenchCfg:
  num_envs: int = 1024
  packs: tuple[str, ...] = ()
  """Folders of scene packs. Without any, only the foreground is drawn, in made-up light."""
  textures: str = ""
  """A folder of textures for the tables."""
  environments: int = 128
  """How many places in rooms to hold, each with its own light."""
  samples: int = 2
  """Rays per pixel, along each side. With `physics` it is always 2."""
  encoder: str = ""
  """The folder of DINOv3's weights. With it, every image is also turned into features."""
  horizon: int = 16
  """Of how many images per robot the features are kept to learn from: 1.6 s."""
  physics: bool = False
  """Time the packing scene as in training: robots that move, and start again after 10 s."""
  controller: str = "wbc_v2009"
  """What balances them: its name, or its folder where there is no good_rl_ws."""
  seconds: float = 5.0
  device: str = "cuda:0"


def own_gpu_mib() -> int:
  """GPU memory that this process takes, as the driver counts it.

  The free memory of the card would also change with every other program on it.
  """
  query = ["nvidia-smi", "--query-compute-apps=pid,used_memory"]
  table = subprocess.run(
    [*query, "--format=csv,noheader,nounits"],
    check=True,
    capture_output=True,
    text=True,
  ).stdout
  rows = [line.split(",") for line in table.splitlines()]
  return sum(int(mib) for pid, mib in rows if int(pid) == os.getpid())


def arrays_mib(device: str) -> int:
  """The part of it that Warp's and PyTorch's arrays take."""
  used = wp.get_mempool_used_mem_current(device) + torch.cuda.memory_allocated(device)
  return round(used / 2**20)


class _Clock:
  """Seconds spent on each part, until the GPU was done with it."""

  def __init__(self, device: str) -> None:
    self._device = device
    self.spent: Counter[str] = Counter()
    self.skip()

  def skip(self) -> None:
    """Leave out what happened since the last part."""
    wp.synchronize_device(self._device)
    self._last = time.perf_counter()

  def lap(self, part: str) -> None:
    before = self._last
    self.skip()
    self.spent[part] += self._last - before

  def result(self, images: int, *parts: str) -> dict:
    """Images per second, of all parts one after the other and of each on its own, None
    where it was not timed; and which share of the time each took."""
    whole = self.spent.total()
    rates = {p: images / self.spent[p] if self.spent[p] else None for p in parts}
    return {
      "total_images_per_s": round(images / whole),
      **{f"{p}_images_per_s": r and round(r) for p, r in rates.items()},
      "shares": {p: round(self.spent[p] / whole, 3) for p in parts if self.spent[p]},
    }


def whole_memory(
  cfg: BenchCfg, encoder: PatchEncoder | None, draw: Callable[[], object]
) -> dict[str, int | None]:
  """The most GPU memory of this process, also with the features of all robots kept.

  The second is None if they do not fit.
  """
  # Unlike PyTorch, Warp gives back what a step needed only for a moment. Now it keeps it.
  wp.set_mempool_release_threshold(cfg.device, 1.0)
  draw()
  memory: dict[str, int | None] = {"whole_gpu_mib": own_gpu_mib()}
  if encoder is not None:
    shape = (cfg.horizon, cfg.num_envs, encoder.num_patches, encoder.dim)
    memory["rollout_mib"] = round(2 * math.prod(shape) / 2**20)
    try:
      kept = torch.zeros(shape, dtype=torch.float16, device=cfg.device)
      draw()  # the encoder needs its own memory again
      memory["whole_gpu_mib_with_rollout"] = own_gpu_mib()
      del kept
    except RuntimeError as error:  # it does not fit, but the speeds are worth knowing
      if not re.search("out of memory|allocate", str(error)):
        raise
      memory["whole_gpu_mib_with_rollout"] = None
  return memory


def _environments(count: int) -> list[np.ndarray]:
  """Dim rooms, each with one bright window somewhere."""
  rng = np.random.default_rng(0)
  maps = []
  for _ in range(count):
    room = np.full((128, 256, 3), 0.3, np.float32) * rng.uniform(0.7, 1.3, 3)
    row, column = rng.integers(30, 60), rng.integers(0, 216)
    room[row : row + 20, column : column + 40] = 8.0
    maps.append(room.astype(np.float32))
  return maps


def bench(cfg: BenchCfg) -> dict:
  device, num_envs = cfg.device, cfg.num_envs
  scene = Scene(manipulation_scene_cfg(num_envs), device)
  TORSO_D435I.add_to(scene.spec)
  uses, _ = add_library(scene.spec, Path(cfg.textures)) if cfg.textures else ({}, [])
  # Room for the contacts of a robot that stands still; nothing is stepped here.
  sim_cfg = SimulationCfg(nconmax=100, njmax=500)
  sim = Simulation(num_envs, sim_cfg, scene.compile(), device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  write_default_state(scene, sim)
  before, arrays = own_gpu_mib(), arrays_mib(device)

  pool = RoomPool(cfg.packs, cfg.environments, device) if cfg.packs else None
  if pool is None:
    lights = [split_light(room) for room in _environments(cfg.environments)]
  else:
    lights = pool.lights
  foreground = RaywarpForeground(
    sim.mj_model, sim.wp_model, sim.wp_data, TORSO_D435I, lights, cfg.samples
  )
  everyone = torch.arange(num_envs, device=device)
  yaw = torch.rand(num_envs, device=device) * 2 * torch.pi
  foreground.set_environment(
    everyone, everyone % len(lights), -yaw, torch.ones_like(yaw)
  )
  if uses:
    tables = torch.tensor([sim.mj_model.material(n).id for n in uses["table"]])
    top = torch.tensor([sim.mj_model.material("table/top").id], device=device)
    foreground.set_materials(
      everyone, top, tables.to(device)[everyone % len(tables)][:, None]
    )
  chosen = all_of(num_envs, device)

  camera = sim.mj_model.camera(TORSO_D435I.name).id
  shape = (num_envs, TORSO_D435I.height, TORSO_D435I.width)
  linear = wp.zeros(shape, dtype=wp.vec3h, device=device)
  images = wp.zeros(shape, dtype=wp.uint32, device=device)
  size = (TORSO_D435I.height, TORSO_D435I.width)
  simulated_scene = (sim.mj_model, sim.wp_model, sim.wp_data)
  shadows = SceneShadows(*simulated_scene, *size)
  motion = PixelMotion(*simulated_scene, camera, *size)
  model = CameraModel(num_envs, device)
  model.automatic[:], model.exposure_time[:], model.blur[:] = 1, 0.02, 0.5
  model.noise[:], model.tone[:] = 0.001, 0.2
  elapsed = torch.full((num_envs,), 0.04, device=device)
  rooms = EnvRooms(num_envs, device)
  wp.to_torch(rooms.spot)[:] = (everyone % len(lights)).int()
  wp.to_torch(rooms.yaw)[:] = yaw
  wp.to_torch(rooms.origin)[:] = scene.env_origins

  # Poses to cycle through, so that every frame has to follow a robot that moved.
  robot = scene["robot"]
  start = robot.data.root_link_pose_w.clone()
  poses = start.repeat(_POSES, 1, 1)
  poses[..., :2] += 0.6 * torch.rand_like(poses[..., :2]) - 0.3

  encoder = PatchEncoder(Path(cfg.encoder), device=device) if cfg.encoder else None

  def frames(seconds: float) -> tuple[int, _Clock]:
    """Images drawn, and the time spent on each part. Moving the robot is left out."""
    count, clock = 0, _Clock(device)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
      robot.write_root_link_pose_to_sim(poses[count % _POSES])
      sim.forward()
      clock.skip()
      foreground.draw(chosen)
      clock.lap("foreground")
      if pool is not None:
        cameras, ends = draw_room(
          pool,
          rooms,
          sim.wp_data.cam_xpos[:, camera],
          sim.wp_data.cam_xmat[:, camera],
          sim.wp_model.cam_fovy[:, camera],
          foreground,
          chosen,
          linear,
          shadows=shadows,
          peak=PEAK,
        )
        clock.lap("room")
        moves = motion.measure(cameras, foreground, ends, chosen)
        model.expose(linear, moves, elapsed, chosen, images)
        model.keep(torch.ones_like(everyone, dtype=torch.bool))
        clock.lap("camera")
      if encoder is not None:
        encoder(wp.to_torch(images).view(torch.uint8).view(*shape, 4)[..., :3])
        clock.lap("encoder")
      count += 1
    return count * num_envs, clock

  frames(2.0)
  drawn, clock = frames(cfg.seconds)
  return {
    "num_envs": num_envs,
    "samples": cfg.samples**2,
    "places": len(lights),
    **clock.result(drawn, "foreground", "room", "camera", "encoder"),
    "gpu_mib": own_gpu_mib() - before,
    "arrays_mib": arrays_mib(device) - arrays,
    **whole_memory(cfg, encoder, lambda: frames(1.0)),
  }


def packing_env_cfg(cfg: BenchCfg) -> ManagerBasedRlEnvCfg:
  """The packing scene in the scanned rooms, as it is trained in, without its rewards."""
  env_cfg = demo_env_cfg(
    cfg.num_envs,
    cfg.packs,
    cfg.textures,
    table=None,
    episode_length_s=10.0,
    controller=cfg.controller,
  )
  (camera,) = env_cfg.scene.sensors
  camera = replace(camera, period=_STEPS / 50, num_spots=cfg.environments)
  env_cfg.scene = packing_scene_cfg(cfg.num_envs, (camera,))
  # The camera is read by hand, to time it on its own.
  own = {"joints": ObservationTermCfg(func=joint_pos_rel)}
  env_cfg.observations = {"own": ObservationGroupCfg(terms=own)}
  look = env_cfg.events["look"]
  materials = {
    "table/top": "table" if cfg.textures else "",
    "box/paint": "box" if cfg.textures else "",
    "robot/photoreal_.*": "",
  }
  for crate in CRATE_ENTITIES:
    materials |= eurobox_materials(crate)
  look.params["materials"] = materials
  env_cfg.events = {**packing_events(PackingRanges()), "look": look}
  env_cfg.sim = packing_sim_cfg()
  return env_cfg


def time_packing(cfg: BenchCfg) -> dict:
  """Five control steps, an image and its features, over and over."""
  env = ManagerBasedRlEnv(packing_env_cfg(cfg), cfg.device)
  encoder = PatchEncoder(Path(cfg.encoder), device=cfg.device) if cfg.encoder else None
  env.reset()
  # Episodes end at different times, as they do after a while of training.
  ages = torch.randint(0, env.max_episode_length, (env.num_envs,), device=env.device)
  env.episode_length_buf[:] = ages
  camera = env.scene["camera"]
  size = (env.num_envs, env.action_manager.total_action_dim)

  def frames(seconds: float) -> tuple[int, _Clock]:
    count, clock = 0, _Clock(cfg.device)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
      for _ in range(_STEPS):
        env.step(0.3 * torch.randn(size, device=env.device))
      clock.lap("control")
      rgb = camera.data.rgb
      clock.lap("render")
      if encoder is not None:
        encoder(rgb)
        clock.lap("encoder")
      count += 1
    return count * env.num_envs, clock

  frames(2.0)
  drawn, clock = frames(cfg.seconds)
  result = {
    "num_envs": env.num_envs,
    "places": camera.pool.num_spots,
    **clock.result(drawn, "control", "render", "encoder"),
    **whole_memory(cfg, encoder, lambda: frames(1.0)),
  }
  env.close()
  return result


if __name__ == "__main__":
  config = tyro.cli(BenchCfg)
  print(json.dumps(time_packing(config) if config.physics else bench(config)))
