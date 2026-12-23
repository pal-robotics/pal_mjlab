"""Random numbers that do not depend on how many environments there are."""

import torch
import warp as wp


class EnvDice:
  """Every environment draws from its own sequence, whichever others draw with it."""

  def __init__(self, num_envs: int, device: str, seed: int) -> None:
    self._seed = seed % 2**31
    self._count = wp.zeros(num_envs, dtype=wp.int32, device=device)

  def roll(self, env_ids: torch.Tensor, number: int) -> torch.Tensor:
    """(len(env_ids), number) numbers from 0 to 1, without 1."""
    device = self._count.device
    ids = wp.from_torch(env_ids.to(torch.int32).contiguous())
    out = wp.empty((len(env_ids), number), dtype=wp.float32, device=device)
    wp.launch(_roll, len(env_ids), [self._seed, ids, self._count], [out], device=device)
    wp.to_torch(self._count)[env_ids] += 1
    return wp.to_torch(out)


@wp.kernel
def _roll(
  seed: wp.int32,
  ids: wp.array[wp.int32],
  count: wp.array[wp.int32],
  out: wp.array2d[wp.float32],
):
  k = wp.tid()
  own = wp.rand_init(seed, ids[k])
  state = wp.rand_init(wp.int32(wp.randu(own) >> wp.uint32(1)), count[ids[k]])
  for number in range(out.shape[1]):
    out[k, number] = wp.randf(state)
