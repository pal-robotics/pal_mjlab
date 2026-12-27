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

from pal_mjlab.photoreal.bench import arrays_mib, own_gpu_mib
from pal_mjlab.photoreal.demo_env import demo_env_cfg
from pal_mjlab.photoreal.room import NOWHERE


@dataclass
class EndureCfg:
  packs: tuple[str, ...]
  textures: str = ""
  controller: str = "wbc_v2009"
  """What balances the robots: its name, or its folder where there is no good_rl_ws."""
  num_envs: int = 512
  minutes: float = 30.0
  swap_minutes: float = 5.0
  """How often all rooms are replaced. The order of the packs turns by one each time."""
  report_minutes: float = 1.0
  device: str = "cuda:0"


@wp.kernel
def _count(
  linear: wp.array3d[wp.vec3h],
  coverage: wp.array3d[wp.float32],
  room_distance: wp.array3d[wp.float32],
  drawn: wp.array[wp.bool],
  counts: wp.array[wp.int32],
):
  """Images, numbers that are no light, and pixels with neither room nor robot."""
  i, row, column = wp.tid()
  if not drawn[i]:
    return
  if row == 0 and column == 0:
    wp.atomic_add(counts, 0, 1)
  light = wp.vec3(linear[i, row, column])
  if not wp.isfinite(light):
    wp.atomic_add(counts, 1, 1)
  elif wp.length_sq(light) == 0.0 and coverage[i, row, column] < 0.5:
    if room_distance[i, row, column] >= wp.float32(NOWHERE):
      wp.atomic_add(counts, 2, 1)


def _start_over(env: ManagerBasedRlEnv) -> None:
  """Reset all, and let their episodes end at different times, not all at once."""
  env.reset()
  ages = torch.randint(0, env.max_episode_length, (env.num_envs,), device=env.device)
  env.episode_length_buf[:] = ages


def endure(cfg: EndureCfg) -> bool:
  """Print a line every minute and at the end, and return whether all of them were good.

  Good is that at no step more memory is in use than at first, and no light is an invalid number.
  """
  packs, device = list(cfg.packs), cfg.device
  env_cfg = demo_env_cfg(
    cfg.num_envs,
    cfg.packs,
    cfg.textures,
    episode_length_s=2.0,
    controller=cfg.controller,
  )
  env = ManagerBasedRlEnv(env_cfg, device)
  _start_over(env)
  camera = env.scene["camera"]
  size = env.action_manager.total_action_dim
  pixels = camera.cfg.mount.height * camera.cfg.mount.width
  counts = wp.zeros(3, dtype=wp.int32, device=device)
  start = last = swapped = time.perf_counter()
  good, over, resets, most, first, used = True, False, 0, 0, 0, 0
  while not over:
    actions = 0.2 * torch.randn((cfg.num_envs, size), device=device)
    timed_out = int(env.step(actions)[3].sum())
    resets, most = resets + timed_out, max(most, timed_out)
    shown = [camera._linear, camera.foreground.coverage, camera.room_distance]
    inputs = [*shown, wp.from_torch(camera._drawn)]
    wp.launch(_count, camera._linear.shape, inputs, [counts], device=device)
    # raywarp lets go of its working memory in steps without an image.
    used = max(used, arrays_mib(device))

    now = time.perf_counter()
    over = now - start > 60 * cfg.minutes
    if over or now - last > 60 * cfg.report_minutes:
      images, invalid, gaps = counts.numpy().tolist()
      first = first or used
      line = {
        "minute": round((now - start) / 60, 1),
        "used_mib": used,
        # With what the allocators hold in reserve, and what the driver needs itself.
        "gpu_mib": own_gpu_mib(),
        "images_per_s": round(images / (now - last)),
        "resets": resets,
        "most_resets_at_once": most,
        "invalid_numbers": invalid,
        # What the scan does not have, such as a ceiling when the robot falls on its back.
        "gaps_percent": round(100 * gaps / max(images * pixels, 1), 3),
        "good": used < first + 50 and invalid == 0,
      }
      print(json.dumps(line), flush=True)
      good, last = good and line["good"], time.perf_counter()
      resets = most = used = 0
      counts.zero_()
    if not over and now - swapped > 60 * cfg.swap_minutes:
      began, packs = time.perf_counter(), packs[1:] + packs[:1]
      camera.swap(packs)
      _start_over(env)
      swapped = time.perf_counter()
      print(json.dumps({"seconds_to_swap": round(swapped - began, 1)}), flush=True)
  return good


if __name__ == "__main__":
  raise SystemExit(0 if endure(tyro.cli(EndureCfg)) else 1)
