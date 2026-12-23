"""The policy that sees reads every image once, and remembers what it read."""

import copy
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import onnx
import pytest
import torch
import torch.nn.functional as F
from conftest import get_test_device
from onnx.reference import ReferenceEvaluator
from onnx.reference.op_run import OpRun
from pal_mjlab.tasks.manipulation.rl import image_model
from pal_mjlab.tasks.manipulation.rl.image_model import ImageModel, Images
from rsl_rl.utils import split_and_pad_trajectories
from tensordict import TensorDict

DEVICE = get_test_device()
OWN, WHERE, COMMANDS = 16, 8, 18


def _observations(num_robots: int, grid=(16, 28), patch_dim=384) -> TensorDict:
  patches = torch.randn(num_robots, grid[0] * grid[1], patch_dim, device=DEVICE)
  return TensorDict(
    {
      "own": torch.randn(num_robots, OWN, device=DEVICE),
      "where": torch.randn(num_robots, WHERE, device=DEVICE),
      "patches": patches.half(),
      "fresh": torch.ones(num_robots, 1, dtype=torch.bool, device=DEVICE),
    },
    batch_size=[num_robots],
  )


def _model(obs: TensorDict, grid=(16, 28)) -> ImageModel:
  torch.manual_seed(1)
  return ImageModel(
    obs,
    {"actor": ["own"]},
    "actor",
    COMMANDS,
    hidden_dims=(256, 128),
    obs_normalization=True,
    distribution_cfg={"class_name": "GaussianDistribution"},
    grid=grid,
  ).to(DEVICE)


class _Played(NamedTuple):
  obs: TensorDict
  """(steps, robots), with the number of the image in use instead of its patches."""
  dones: torch.Tensor
  images: Images
  commands: torch.Tensor
  where: torch.Tensor
  start: tuple[torch.Tensor, ...]
  """The hidden state before the first step."""


def _play(model: ImageModel, num_robots: int, steps: int, warm_up: int) -> _Played:
  """Robots whose images and falls come at random moments. Only `steps` are returned."""
  images, own_then, kept, commands, where, all_dones = [], [], [], [], [], []
  number = torch.zeros(num_robots, 1, dtype=torch.long, device=DEVICE)
  dones = torch.ones(num_robots, dtype=torch.long, device=DEVICE)
  for step in range(warm_up + steps):
    if step == warm_up:
      nothing = torch.zeros(3, 1, num_robots, 256, device=DEVICE)
      start = tuple(state.clone() for state in model.get_hidden_state() or nothing)
    obs = _observations(num_robots)
    obs["fresh"] = (dones == 1)[:, None] | (torch.rand_like(obs["own"][:, :1]) < 0.2)
    for robot in obs["fresh"][:, 0].nonzero()[:, 0].tolist():
      number[robot] = len(images)
      images.append(obs["patches"][robot].clone())
      own_then.append(obs["own"][robot])
    with torch.inference_mode():
      commands.append(model(obs).clone())
      where.append(model.where.clone())
    # The camera's tensor is the same at every step. Nobody may rely on its old content.
    obs["patches"].fill_(torch.nan)
    kept.append(TensorDict({"own": obs["own"], "image": number.clone()}, [num_robots]))
    dones = (torch.rand(num_robots, device=DEVICE) < 0.05).long()
    all_dones.append(dones[:, None])
    with torch.inference_mode():
      model.reset(dones)
  return _Played(
    torch.stack(kept[warm_up:]).to(DEVICE),
    torch.stack(all_dones[warm_up:]),
    Images(torch.stack(images), torch.stack(own_then)),
    torch.stack(commands[warm_up:]),
    torch.stack(where[warm_up:]),
    start,
  )


def _learn(model: ImageModel, played: _Played) -> tuple[torch.Tensor, torch.Tensor]:
  """The same steps as whole sequences, as PPO passes them."""
  obs, masks = split_and_pad_trajectories(played.obs, played.dones)
  first = torch.ones_like(played.dones[..., 0], dtype=torch.bool)
  first[1:] = played.dones[:-1, :, 0] == 1
  states = []
  for state in played.start:
    at_start = torch.zeros(*first.shape, state.shape[-1], device=DEVICE)
    at_start[0] = state[0]
    states.append(at_start.transpose(0, 1)[first.T][None])
  model.images = played.images
  commands = model(obs, masks=masks, hidden_state=tuple(states))
  return commands, model.where


@pytest.mark.parametrize("rounded, tolerance", [(False, 1e-4), (True, 1e-3)])
def test_step_by_step_equals_whole_sequences(monkeypatch, rounded, tolerance) -> None:
  # mjlab trains with TF32, whose rounding depends on the size of a batch.
  monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", rounded)
  monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", rounded)
  model = _model(_observations(16))
  model.obs_normalizer.update(3 * torch.randn(100, OWN, device=DEVICE) + 1)
  played = _play(model, num_robots=16, steps=40, warm_up=7)
  assert played.dones.sum() > 5

  commands, where = _learn(model, played)

  assert (commands - played.commands).abs().max() < tolerance
  assert (where - played.where).abs().max() < tolerance


def test_every_part_learns_from_whole_sequences() -> None:
  model = _model(_observations(16))
  commands, where = _learn(model, _play(model, num_robots=16, steps=40, warm_up=7))

  (commands.square().mean() + where.square().mean()).backward()

  for name, parameter in model.named_parameters():
    if "distribution" not in name:
      assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name


def test_reading_in_parts_changes_nothing(monkeypatch) -> None:
  model = _model(_observations(16))
  played = _play(model, num_robots=16, steps=40, warm_up=7)
  read = []
  model.reader.register_forward_hook(lambda _, inputs, __: read.append(len(inputs[0])))
  gradients = []
  for at_once in (1536, 50):
    monkeypatch.setattr(image_model, "IMAGES_AT_ONCE", at_once)
    model.zero_grad()
    commands, where = _learn(model, played)
    (commands.square().mean() + where.square().mean()).backward()
    gradients.append([p.grad.clone() for p in model.reader.parameters()])

  assert read[0] > 100
  assert max(read[1:]) == 50
  for whole, parts in zip(*gradients, strict=True):
    assert torch.allclose(whole, parts, rtol=1e-3, atol=1e-6)


def test_an_old_image_is_not_read_again() -> None:
  model = _model(_observations(16))
  read = []
  model.reader.register_forward_hook(lambda _, inputs, __: read.append(len(inputs[0])))
  played = _play(model, num_robots=16, steps=40, warm_up=0)

  assert sum(read) == len(played.images.patches)

  read.clear()
  _learn(model, played)

  assert sum(read) == len(played.images.patches)


@torch.inference_mode()
def test_an_image_is_read_with_the_joints_of_its_moment() -> None:
  obs = _observations(1)
  model = _model(obs)
  model(obs)
  reading = model.get_hidden_state()[2].clone()

  obs["fresh"][:] = False
  obs["own"] = obs["own"] + 1
  model(obs)

  assert torch.equal(model.get_hidden_state()[2], reading)


@torch.inference_mode()
def test_a_new_episode_forgets() -> None:
  obs = _observations(2)
  model = _model(obs)
  for _ in range(5):
    model(_observations(2))
  going_on = copy.deepcopy(model)

  model.reset(torch.tensor([1, 0], device=DEVICE))

  after, unbroken = model(obs), going_on(obs)
  model.reset()
  brand_new = model(obs)
  assert torch.allclose(after[0], brand_new[0], atol=1e-5)
  assert torch.allclose(after[1], unbroken[1], atol=1e-5)
  assert not torch.allclose(after[0], unbroken[0], atol=1e-3)


def test_it_remembers() -> None:
  # Only the first of eleven images shows the mark. A second later its place is still known.
  grid, patch_dim, robots, steps = (4, 7), 16, 128, 51
  torch.manual_seed(0)
  mark = 3 * torch.randn(patch_dim, device=DEVICE)
  y, x = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in grid), indexing="ij")
  places = torch.stack([x, y], -1).view(-1, 2).to(DEVICE)
  model = _model(_observations(robots, grid, patch_dim), grid)
  model.where_normalizer.update(places.repeat(1, 4))
  optimizer = torch.optim.Adam(model.parameters(), 2e-3)
  masks = torch.ones(steps, robots, dtype=torch.bool, device=DEVICE)
  number = torch.arange(steps, device=DEVICE)[:, None] // 5 * robots
  number = (number + torch.arange(robots, device=DEVICE))[..., None]
  nothing = (torch.zeros(1, robots, 256, device=DEVICE),) * 2
  for _ in range(600):
    patches = torch.randn(11 * robots, len(places), patch_dim, device=DEVICE)
    marked = torch.randint(len(places), (robots,), device=DEVICE)
    patches[torch.arange(robots), marked] += mark
    own = torch.randn(steps, robots, OWN, device=DEVICE)
    model.images = Images(patches.half(), own[::5].flatten(0, 1))
    obs = TensorDict({"own": own, "image": number}, [steps, robots])
    model(obs, masks=masks, hidden_state=nothing)
    wrong = model.where[..., :2] - places[marked]
    optimizer.zero_grad()
    wrong.abs().mean().backward()
    optimizer.step()

  assert wrong[-1].norm(dim=-1).median() < 0.1


_WEIGHTS = next(
  (
    folder / "backbones/dinov3_vits16"
    for folder in Path(__file__).resolve().parents
    if (folder / "backbones/dinov3_vits16/model.safetensors").is_file()
  ),
  None,
)
_PICTURES = Path(os.environ.get("PAL_PACKING_PICTURES", "not given"))
"""A folder with the labelled pictures of the comparison that chose the encoder."""
_KNOWN_ROOMS = {
  "backbone_test/living_room_kitchen.npz": 1833,
  "backbone_test/old_attic.npz": 1833,
  "backbone_test/parking_garage.npz": 1834,
  "smear/clean.npz": 2500,
}
_UNSEEN_ROOMS = {"smear/sharp.npz": 3072}


@pytest.mark.skipif(
  not torch.cuda.is_available()
  or _WEIGHTS is None
  or not all((_PICTURES / name).is_file() for name in _KNOWN_ROOMS | _UNSEEN_ROOMS),
  reason="needs a GPU, the weights of DINOv3 and PAL_PACKING_PICTURES",
)
def test_as_good_as_the_test_that_chose_it() -> None:
  encoder = pytest.importorskip("pal_mjlab.photoreal.encoder").PatchEncoder(_WEIGHTS)
  patches, own, where, seen = _pictures(encoder, _KNOWN_ROOMS)
  assert len(patches) == 8000
  obs = _observations(1)
  model = _model(obs)
  model.obs_normalizer.update(own)
  model.where_normalizer.update(where)
  optimizer = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=0.02)
  warm_up_and_fall = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, 1e-3, 2500, pct_start=0.04, div_factor=100, cycle_momentum=False
  )
  for _ in range(2500):
    some = torch.randint(len(patches), (256,))
    chosen = some.cuda()
    wrong = _name_places(model, patches[some], own[chosen]) - where[chosen]
    wrong = wrong / model.where_spread
    # Box and crate count alike, over the pictures that show them.
    loss = sum(
      F.smooth_l1_loss(wrong[:, part][shown], 0 * wrong[:, part][shown], beta=0.1)
      for part, shown in ((slice(3), seen[chosen, 0]), (slice(3, 8), seen[chosen, 3]))
    )
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    warm_up_and_fall.step()

  patches, own, where, seen = _pictures(encoder, _UNSEEN_ROOMS)
  with torch.no_grad():
    named = [
      _name_places(model, *some)
      for some in zip(patches.split(256), own.split(256), strict=True)
    ]
  # Over the table, as the comparison counted.
  wrong = 100 * (torch.cat(named) - where)
  box = wrong[seen[:, 0], :2].norm(dim=1).median()
  crate = wrong[seen[:, 3], 3:5].norm(dim=1).median()
  print(f"box {box:.2f} cm, crate {crate:.2f} cm")
  assert box < 5.5


def _pictures(encoder, files: dict[str, int]) -> tuple[torch.Tensor, ...]:
  """Patches (in main memory), joints, places, and which of the places can be seen."""
  random = np.random.default_rng(0)
  parts = []
  for name, count in files.items():
    stored = np.load(_PICTURES / name)
    some = random.permutation(len(stored["rgb"]))[:count]
    parts.append({key: torch.from_numpy(stored[key][some]) for key in stored})
  part = {key: torch.cat([p[key] for p in parts]) for key in parts[0]}
  patches = torch.cat([encoder(rgb.cuda()).cpu() for rgb in part["rgb"].split(128)])
  box, crate = part["box"], part["crate"]
  where = torch.cat([box[:, :3], crate[:, :3], 0.1 * crate[:, 3:5]], 1)
  seen = torch.stack([part["seen_box"] >= 8, part["seen_crate"] >= 200], 1)
  seen = seen.repeat_interleave(torch.tensor([3, 5]), 1)
  return patches, part["own"].float().cuda(), where.float().cuda(), seen.cuda()


def _name_places(
  model: ImageModel, patches: torch.Tensor, own: torch.Tensor
) -> torch.Tensor:
  """Where the model says things are, each picture being an episode of one step."""
  model.images = Images(patches.cuda(), own)
  number = torch.arange(len(own), device=DEVICE)[None, :, None]
  masks = torch.ones(1, len(own), dtype=torch.bool, device=DEVICE)
  nothing = (torch.zeros(1, len(own), 256, device=DEVICE),) * 2
  obs = TensorDict({"own": own[None], "image": number}, [1, len(own)])
  model(obs, masks=masks, hidden_state=nothing)
  return model.where[0]


class LSTM(OpRun):
  """One step. ONNX's own reference leaves out the cell state."""

  op_domain = ""

  def _run(self, x, w, r, b, _, h, c, hidden_size=None, **__):
    bias = b[0, : 4 * hidden_size] + b[0, 4 * hidden_size :]
    gates = x[0] @ w[0].T + h[0] @ r[0].T + bias
    write, show, keep = (1 / (1 + np.exp(-g)) for g in np.split(gates, 4, 1)[:3])
    c = keep * c + write * np.tanh(np.split(gates, 4, 1)[3])
    h = show * np.tanh(c)
    return h[None], h, c


def test_onnx_says_the_same(tmp_path: Path) -> None:
  model = _model(_observations(1))
  model.obs_normalizer.update(3 * torch.randn(100, OWN, device=DEVICE) + 1)
  model.where_normalizer.update(torch.randn(100, WHERE, device=DEVICE) + 0.5)
  exported = model.as_onnx().cpu().eval()
  file = tmp_path / "policy.onnx"
  torch.onnx.export(
    exported,
    exported.get_dummy_inputs(),
    file,
    opset_version=18,
    input_names=exported.input_names,
    output_names=exported.output_names,
    external_data=False,
  )
  onnx.checker.check_model(file, full_check=True)
  session = ReferenceEvaluator(onnx.load(file), new_ops=[LSTM])
  state = [np.zeros((1, 1, 256), np.float32) for _ in range(3)]

  for step in range(20):
    obs = _observations(1)
    obs["fresh"][:] = step % 5 == 0
    seen = [obs["patches"].float(), obs["own"], obs["fresh"]]
    inputs = [x.cpu().numpy() for x in seen] + state
    commands, where, *state = session.run(
      None, dict(zip(exported.input_names, inputs, strict=True))
    )
    with torch.inference_mode():
      expected = model(obs)
    assert np.abs(commands - expected.cpu().numpy()).max() < 1e-4
    assert np.abs(where - model.where.cpu().numpy()).max() < 1e-4
