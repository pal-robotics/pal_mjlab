"""How many images per second, and how much GPU memory they take."""

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro
import warp as wp
from mjlab.scene import Scene
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation

from pal_mjlab.photoreal.camera_model import CameraModel
from pal_mjlab.photoreal.camera_mount import TORSO_D435I
from pal_mjlab.photoreal.demo_scene import manipulation_scene_cfg, write_default_state
from pal_mjlab.photoreal.foreground import RaywarpForeground
from pal_mjlab.photoreal.light import PEAK, split_light
from pal_mjlab.photoreal.materials import add_library
from pal_mjlab.photoreal.motion import PixelMotion
from pal_mjlab.photoreal.room import EnvRooms, RoomPool, draw_room
from pal_mjlab.photoreal.shadows import SceneShadows

_POSES = 16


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
  """Rays per pixel, along each side."""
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
  active = wp.ones(num_envs, dtype=wp.int32, device=device)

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

  def frames(seconds: float) -> tuple[int, float, float, float]:
    """Images drawn, and the time spent on the foreground, the room and the camera.

    Moving the robot is left out.
    """
    count, simulated, behind, developed = 0, 0.0, 0.0, 0.0
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
      robot.write_root_link_pose_to_sim(poses[count % _POSES])
      sim.forward()
      wp.synchronize_device(device)
      began = time.perf_counter()
      foreground.draw(active)
      wp.synchronize_device(device)
      simulated += time.perf_counter() - began
      if pool is not None:
        began = time.perf_counter()
        cameras, ends = draw_room(
          pool,
          rooms,
          sim.wp_data.cam_xpos[:, camera],
          sim.wp_data.cam_xmat[:, camera],
          sim.wp_model.cam_fovy[:, camera],
          foreground,
          active,
          linear,
          shadows=shadows,
          peak=PEAK,
        )
        wp.synchronize_device(device)
        behind += time.perf_counter() - began
        began = time.perf_counter()
        moves = motion.measure(cameras, foreground, ends, active)
        model.expose(linear, moves, elapsed, active, images)
        model.keep(wp.to_torch(active) != 0)
        wp.synchronize_device(device)
        developed += time.perf_counter() - began
      count += 1
    return count * num_envs, simulated, behind, developed

  frames(2.0)
  drawn, simulated, behind, developed = frames(cfg.seconds)
  whole = simulated + behind + developed
  return {
    "num_envs": num_envs,
    "samples": cfg.samples**2,
    "places": len(lights),
    "foreground_images_per_s": round(drawn / simulated),
    "room_images_per_s": round(drawn / behind) if pool else None,
    "camera_images_per_s": round(drawn / developed) if pool else None,
    "total_images_per_s": round(drawn / whole) if pool else None,
    "gpu_mib": own_gpu_mib() - before,
    "arrays_mib": arrays_mib(device) - arrays,
  }


if __name__ == "__main__":
  print(json.dumps(bench(tyro.cli(BenchCfg))))
