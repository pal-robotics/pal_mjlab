"""Does the camera hold up? Many robots, resets and new rooms for as long as you like.

python -m pal_mjlab.photoreal.endure --packs PACK [PACK ...] --minutes 30
"""

import json
import time
from dataclasses import dataclass

import torch
import tyro
import warp as wp
from mjlab.envs import ManagerBasedRlEnv

from pal_mjlab.photoreal.demo_env import demo_env_cfg
from pal_mjlab.photoreal.room import NOWHERE


@dataclass
class EndureCfg:
  packs: tuple[str, ...]
  textures: str = ""
  num_envs: int = 512
  minutes: float = 30.0
  swap_minutes: float = 5.0
  """How often all rooms are replaced. The order of the packs turns by one each time."""
  device: str = "cuda:0"


def endure(cfg: EndureCfg) -> bool:
  """Print a line every minute, and whether all of them were good."""
  packs, device = list(cfg.packs), cfg.device
  env_cfg = demo_env_cfg(cfg.num_envs, cfg.packs, cfg.textures, episode_length_s=2.0)
  env = ManagerBasedRlEnv(env_cfg, device)
  env.reset()
  # So that a few of them are reset at every step, not all at once.
  env.episode_length_buf[:] = torch.randint(0, env.max_episode_length, (cfg.num_envs,))
  camera = env.scene["camera"]
  size = env.action_manager.total_action_dim
  pixels = camera.cfg.mount.height * camera.cfg.mount.width
  start = last = swapped = time.perf_counter()
  good, images, resets, invalid, gaps, first_mib = True, 0, 0, 0, 0, 0
  while time.perf_counter() - start < 60 * cfg.minutes:
    _, _, _, timed_out, _ = env.step(
      0.2 * torch.randn((cfg.num_envs, size), device=device)
    )
    resets += int(timed_out.sum())
    new = camera._drawn
    images += int(new.sum())
    light = wp.to_torch(camera._linear)[new]
    invalid += int((~torch.isfinite(light)).sum())
    behind = wp.to_torch(camera.foreground.coverage)[new] < 0.5
    nothing = wp.to_torch(camera.room_distance)[new] >= NOWHERE
    gaps += int((behind & nothing & (light == 0).all(-1)).sum())
    now = time.perf_counter()
    if now - swapped > 60 * cfg.swap_minutes:
      packs = packs[1:] + packs[:1]
      camera.swap(packs)
      env.reset()
      swapped = time.perf_counter()
      print(json.dumps({"seconds_to_swap": round(swapped - now, 1)}), flush=True)
    if now - last > 60:
      free, total = torch.cuda.mem_get_info(device)
      mib = round((total - free) / 2**20)
      first_mib = first_mib or mib
      steady = abs(mib - first_mib) < 50
      line = {
        "minute": round((now - start) / 60),
        "gpu_mib": mib,
        "images_per_s": round(images / (now - last)),
        "resets": resets,
        "invalid_numbers": invalid,
        # What the scan does not have, such as a ceiling when the robot falls on its back.
        "gaps_percent": round(100 * gaps / max(images * pixels, 1), 3),
        "good": steady and invalid == 0,
      }
      print(json.dumps(line), flush=True)
      good, last = good and line["good"], time.perf_counter()
      images = resets = invalid = gaps = 0
  return good


if __name__ == "__main__":
  raise SystemExit(0 if endure(tyro.cli(EndureCfg)) else 1)
