"""Camera images into patch features, by a frozen DINOv3 ViT-S/16."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

_DIM, _HEADS, _LAYERS, _PATCH = 384, 6, 12, 16
_REGISTERS = 4
_ROTARY_BASE = 100.0
_MEAN, _STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
"""Of the pictures that DINOv3 was trained on, in sRGB from 0 to 1."""
_AT_ONCE = 256
"""Pictures in one go. More are no faster, and each takes 4 MB."""


class PatchEncoder(nn.Module):
  """Turns uint8 sRGB (n, height, width, 3) into float16 (n, patches, 384).

  The patches run along the rows of the picture, from the top left. Nothing here is trained.

  Args:
    folder: where DINOv3's `model.safetensors` is.
    size: height and width that a picture is enlarged to, in multiples of 16.
  """

  def __init__(
    self,
    folder: Path,
    size: tuple[int, int] = (256, 448),
    device: str = "cuda:0",
  ) -> None:
    super().__init__()
    self.size = size
    self.dim = _DIM
    self.num_patches = size[0] // _PATCH * (size[1] // _PATCH)
    # Named as in the file.
    self.embeddings = _Embeddings()
    self.layer = nn.ModuleList(_Layer() for _ in range(_LAYERS))
    self.norm = nn.LayerNorm(_DIM, eps=1e-5)
    self.load_state_dict(_read_safetensors(Path(folder) / "model.safetensors"))
    self.register_buffer("mean", torch.tensor(_MEAN).view(3, 1, 1), persistent=False)
    self.register_buffer("std", torch.tensor(_STD).view(3, 1, 1), persistent=False)
    self.register_buffer("turns", _rotary_turns(size), persistent=False)
    self.requires_grad_(False)
    self.to(device)
    for layer in self.layer:
      layer.compile(dynamic=True)  # about twice as fast

  @torch.no_grad()
  def forward(self, rgb: torch.Tensor) -> torch.Tensor:
    shape = (len(rgb), self.num_patches, self.dim)
    features = torch.empty(shape, dtype=torch.float16, device=rgb.device)
    for start in range(0, len(rgb), _AT_ONCE):
      some = slice(start, start + _AT_ONCE)
      features[some] = self._encode(rgb[some])
    return features

  def _encode(self, rgb: torch.Tensor) -> torch.Tensor:
    # The sums stay float32. Only the products inside the layers are rounded to bfloat16.
    with torch.autocast(rgb.device.type, torch.bfloat16):
      x = rgb.permute(0, 3, 1, 2).float() / 255
      x = F.interpolate(x, self.size, mode="bilinear", antialias=True)
      x = self.embeddings((x - self.mean) / self.std)
      for layer in self.layer:
        x = layer(x, self.turns)
      return self.norm(x)[:, -self.num_patches :].half()


class _Embeddings(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.cls_token = nn.Parameter(torch.empty(1, 1, _DIM))
    self.register_tokens = nn.Parameter(torch.empty(1, _REGISTERS, _DIM))
    self.mask_token = nn.Parameter(torch.empty(1, 1, _DIM))  # only for pretraining
    self.patch_embeddings = nn.Conv2d(3, _DIM, _PATCH, _PATCH)

  def forward(self, images: torch.Tensor) -> torch.Tensor:
    patches = self.patch_embeddings(images).flatten(2).transpose(1, 2)
    first = torch.cat([self.cls_token, self.register_tokens], 1)
    return torch.cat([first.expand(len(patches), -1, -1), patches], 1)


class _Layer(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.norm1 = nn.LayerNorm(_DIM, eps=1e-5)
    self.attention = _Attention()
    self.layer_scale1 = _Scale()
    self.norm2 = nn.LayerNorm(_DIM, eps=1e-5)
    self.mlp = _Mlp()
    self.layer_scale2 = _Scale()

  def forward(self, x: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
    x = x + self.layer_scale1(self.attention(self.norm1(x), turns))
    return x + self.layer_scale2(self.mlp(self.norm2(x)))


class _Attention(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.q_proj = nn.Linear(_DIM, _DIM)
    self.k_proj = nn.Linear(_DIM, _DIM, bias=False)
    self.v_proj = nn.Linear(_DIM, _DIM)
    self.o_proj = nn.Linear(_DIM, _DIM)

  def forward(self, x: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
    q, k, v = (
      project(x).unflatten(-1, (_HEADS, -1)).transpose(1, 2)
      for project in (self.q_proj, self.k_proj, self.v_proj)
    )
    x = F.scaled_dot_product_attention(_turn(q, turns), _turn(k, turns), v)
    return self.o_proj(x.transpose(1, 2).flatten(2))


class _Mlp(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.up_proj = nn.Linear(_DIM, 4 * _DIM)
    self.down_proj = nn.Linear(4 * _DIM, _DIM)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.down_proj(F.gelu(self.up_proj(x)))


class _Scale(nn.Module):
  def __init__(self) -> None:
    super().__init__()
    self.lambda1 = nn.Parameter(torch.empty(_DIM))

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return x * self.lambda1


def _rotary_turns(size: tuple[int, int]) -> torch.Tensor:
  """Cosine and sine of the angles by which each patch is turned, (2, patches, dim / heads).

  Half of the angles follow the row and half the column, both from -1 to 1 over the picture.
  """
  rows, columns = (
    (torch.arange(length // _PATCH) + 0.5) / (length // _PATCH) * 2 - 1
    for length in size
  )
  place = torch.stack(torch.meshgrid(rows, columns, indexing="ij"), -1).flatten(0, 1)
  frequency = _ROTARY_BASE ** -torch.arange(0, 1, 4 * _HEADS / _DIM)
  angle = (2 * torch.pi * place[..., None] * frequency).flatten(1).tile(2)
  return torch.stack([angle.cos(), angle.sin()])


def _turn(x: torch.Tensor, turns: torch.Tensor) -> torch.Tensor:
  """Rotate (n, heads, tokens, d) by each patch's place. The first tokens have none."""
  cos, sin = turns
  first, patches = x[:, :, : -len(cos)], x[:, :, -len(cos) :].float()
  a, b = patches.chunk(2, -1)
  patches = patches * cos + torch.cat([-b, a], -1) * sin
  return torch.cat([first, patches.to(x.dtype)], 2)


def _read_safetensors(path: Path) -> dict[str, torch.Tensor]:
  """All arrays of a file: the length of a header, the header as JSON, and the numbers."""
  with path.open("rb") as file:
    header = json.loads(file.read(int.from_bytes(file.read(8), "little")))
    numbers = np.frombuffer(file.read(), np.uint8)
  header.pop("__metadata__", None)
  arrays = {}
  for name, about in header.items():
    if about["dtype"] != "F32":
      raise ValueError(f"{path}: {name} is {about['dtype']}, not F32")
    start, end = about["data_offsets"]
    array = numbers[start:end].view(np.float32).reshape(about["shape"])
    arrays[name] = torch.from_numpy(array.copy())
  return arrays
