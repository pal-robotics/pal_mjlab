"""How many images per second, and how much GPU memory they take.

python -m pal_mjlab.photoreal.bench --packs PACK [PACK ...] --encoder FOLDER
python -m pal_mjlab.photoreal.bench --physics --rooms FILE --textures FOLDER --encoder FOLDER --starts FILE
"""

import json
import math
import os
import re
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.scene import Scene
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation

from pal_mjlab.photoreal.camera_model import CameraModel
from pal_mjlab.photoreal.camera_mount import TORSO_D435I
from pal_mjlab.photoreal.demo_scene import manipulation_scene_cfg, write_default_state
from pal_mjlab.photoreal.encoder import PatchEncoder
from pal_mjlab.photoreal.foreground import RaywarpForeground
from pal_mjlab.photoreal.light import PEAK, split_light
from pal_mjlab.photoreal.materials import add_library
from pal_mjlab.photoreal.motion import PixelMotion
from pal_mjlab.photoreal.room import EnvRooms, RoomPool, all_of, draw_room
from pal_mjlab.photoreal.shadows import SceneShadows
from pal_mjlab.tasks.manipulation.packing.env_cfg import packing_camera_env_cfg
from pal_mjlab.tasks.manipulation.scenarios import LIBRARY

_POSES = 16


@dataclass
class BenchCfg:
  num_envs: int = 1024
  packs: tuple[str, ...] = ()
  """Folders of scene packs. Without any, only the foreground is drawn, in made-up light.
  With `physics` it is `rooms`."""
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
  """Time the packing task as it is trained, without the learning."""
  rooms: str = ""
  """The list of rooms for `physics`, as `packing_camera_env_cfg` takes it."""
  scenarios: tuple[str, ...] = ("table",)
  """Where the box is packed for `physics`: names of scenarios, which share the robots."""
  starts: str = ""
  """The library of starts for `physics`, in the first scenario. Without it every episode lasts 10 s, and there are
  fewer resets than in training."""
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
    self.start()

  def start(self) -> None:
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

  def time(self, owner: object, method: str, part: str) -> None:
    """From now on this method is a part. What it interrupts is physics."""
    whole = getattr(owner, method)

    def timed(*args, **kwargs):
      self.lap("physics")
      result = whole(*args, **kwargs)
      self.lap(part)
      return result

    setattr(owner, method, timed)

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
  torch.cuda.empty_cache()  # else what is kept below may fit into leftovers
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


def time_packing(cfg: BenchCfg) -> dict:
  """The packing task as it is trained from images, without the learning.

  Robots start again at any time, so that every step has some images to draw, as after a
  while of training.
  """
  env_cfg = packing_camera_env_cfg(
    [one for one in LIBRARY if one.name in cfg.scenarios],
    cfg.num_envs,
    dict.fromkeys(cfg.scenarios[:1], cfg.starts),
    rooms=cfg.rooms,
    textures=cfg.textures,
    backbone=cfg.encoder,
  )
  env_cfg.actions["upper_body"].controller = cfg.controller
  env_cfg.scene.sensors[0].num_spots = cfg.environments
  env = ManagerBasedRlEnv(env_cfg, cfg.device)
  camera = env.scene["camera"]
  encoder = env.observation_manager.get_term_cfg("patches", "patches").func.encoder
  env.reset()
  someone = torch.rand(env.num_envs, device=env.device)
  env.episode_length_buf[:] = (someone * env.max_episode_length).long()
  camera.spread(torch.rand_like(someone))

  clock = _Clock(cfg.device)
  clock.time(env, "_reset_idx", "resets")
  clock.time(camera, "_compute_data", "render")
  clock.time(encoder, "forward", "encoder")
  size = (env.num_envs, env.action_manager.total_action_dim)

  def steps(seconds: float) -> tuple[int, int]:
    """How many steps, and how many images."""
    clock.start()
    count, images = 0, torch.zeros((), dtype=torch.long, device=env.device)
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
      observations, *_ = env.step(0.3 * torch.randn(size, device=env.device))
      images += observations["fresh"].sum()
      clock.lap("physics")
      count += 1
    return count, int(images)

  steps(3.0)
  count, images = steps(cfg.seconds)
  parts = ("physics", "resets", "render", "encoder")
  result = {
    "num_envs": env.num_envs,
    "places": camera.pool.num_spots,
    "robot_steps_per_s": round(count * env.num_envs / clock.spent.total()),
    "ms_per_step": {p: round(1000 * clock.spent[p] / count, 1) for p in parts},
    "images_per_step": round(images / count, 1),
    **clock.result(images, *parts),
    **whole_memory(cfg, encoder, lambda: steps(1.0)),
  }
  env.close()
  return result


if __name__ == "__main__":
  config = tyro.cli(BenchCfg)
  print(json.dumps(time_packing(config) if config.physics else bench(config)))
