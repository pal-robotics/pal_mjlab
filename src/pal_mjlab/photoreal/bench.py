"""How many images per second, and how much GPU memory they take."""

import json
import time
from dataclasses import dataclass

import numpy as np
import torch
import tyro
import warp as wp
from mjlab.scene import Scene
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation

from pal_mjlab.photoreal.camera_mount import TORSO_D435I
from pal_mjlab.photoreal.demo_scene import manipulation_scene_cfg, write_default_state
from pal_mjlab.photoreal.foreground import RaywarpForeground

_POSES = 16


@dataclass
class BenchCfg:
  num_envs: int = 1024
  environments: int = 128
  """How many different lights, one per place in a room."""
  samples: int = 2
  """Rays per pixel, along each side."""
  seconds: float = 5.0
  device: str = "cuda:0"


def _gpu_mib(device: str) -> int:
  free, total = torch.cuda.mem_get_info(device)
  return round((total - free) / 2**20)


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
  # Room for the contacts of a robot that stands still; nothing is stepped here.
  sim_cfg = SimulationCfg(nconmax=100, njmax=500)
  sim = Simulation(num_envs, sim_cfg, scene.compile(), device)
  scene.initialize(sim.mj_model, sim.model, sim.data)
  write_default_state(scene, sim)
  before = _gpu_mib(device)

  foreground = RaywarpForeground(
    sim.mj_model,
    sim.wp_model,
    sim.wp_data,
    TORSO_D435I,
    _environments(cfg.environments),
    cfg.samples,
  )
  everyone = torch.arange(num_envs, device=device)
  foreground.set_environment(
    everyone,
    everyone % cfg.environments,
    torch.rand(num_envs, device=device) * 2 * torch.pi,
  )
  active = wp.ones(num_envs, dtype=wp.int32, device=device)

  # Poses to cycle through, so that every frame has to follow a robot that moved.
  robot = scene["robot"]
  start = robot.data.root_link_pose_w.clone()
  poses = start.repeat(_POSES, 1, 1)
  poses[..., :2] += 0.6 * torch.rand_like(poses[..., :2]) - 0.3

  def frames(seconds: float) -> tuple[int, float]:
    """Images drawn, and the time spent drawing them, moving the robot left out."""
    count, spent, end = 0, 0.0, time.perf_counter() + seconds
    while time.perf_counter() < end:
      robot.write_root_link_pose_to_sim(poses[count % _POSES])
      sim.forward()
      wp.synchronize_device(device)
      began = time.perf_counter()
      foreground.draw(active)
      wp.synchronize_device(device)
      spent += time.perf_counter() - began
      count += 1
    return count * num_envs, spent

  frames(2.0)
  images, spent = frames(cfg.seconds)
  return {
    "num_envs": num_envs,
    "samples": cfg.samples**2,
    "foreground_images_per_s": round(images / spent),
    "room_images_per_s": None,
    "total_images_per_s": None,
    "gpu_mib": _gpu_mib(device) - before,
  }


if __name__ == "__main__":
  print(json.dumps(bench(tyro.cli(BenchCfg))))
