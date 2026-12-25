"""PPO on images that are kept once: right numbers, right memory, and it learns to look."""

import copy
from dataclasses import asdict

import pytest
import torch
from conftest import get_test_device
from pal_mjlab.tasks.manipulation.rl.image_model import ImageModel
from pal_mjlab.tasks.manipulation.rl.image_pool import ImageRolloutStorage
from pal_mjlab.tasks.manipulation.rl.image_ppo import (
  ImagePolicyCfg,
  ImagePPO,
  ImageRunner,
)
from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel, RNNModel
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import unpad_trajectories
from tensordict import TensorDict

DEVICE = get_test_device()
GRID = (4, 7)


class PointAtTheMark(VecEnv):
  """One patch of each image is marked. Reward for commanding its place, from -1 to 1.

  A robot gets a new image every fifth step and at the start of an episode. As the real
  camera does, it draws into the same tensor every time.
  """

  num_actions = 2
  max_episode_length = 25
  cfg: dict = {}

  def __init__(self, num_envs: int = 64, seed: int = 0, blank: bool = False) -> None:
    self.num_envs, self.device, self.blank = num_envs, DEVICE, blank
    self.common_step_counter = 0
    self.unwrapped = self
    self.random = torch.Generator(DEVICE).manual_seed(seed)
    y, x = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in GRID), indexing="ij")
    self.places = torch.stack([x, y], -1).view(-1, 2).to(DEVICE)
    self.mark = 3 * torch.randn(32, generator=self.random, device=DEVICE)
    self.patches = torch.zeros(num_envs, len(self.places), 32, device=DEVICE).half()
    self.place = torch.zeros(num_envs, 2, device=DEVICE)
    self.fresh = torch.zeros(num_envs, dtype=torch.bool, device=DEVICE)
    self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=DEVICE)
    self._draw(torch.ones_like(self.fresh))

  def get_observations(self) -> TensorDict:
    own = torch.randn(self.num_envs, 6, generator=self.random, device=DEVICE)
    height = torch.zeros_like(own[:, :1])
    return TensorDict(
      {
        "own": own,
        "critic": torch.cat([own, self.place], 1),
        "where": torch.cat([self.place, height], 1),
        "patches": self.patches,
        "fresh": self.fresh[:, None].clone(),
        "in_view": self.place.norm(dim=1, keepdim=True) > 0.9,
      },
      batch_size=[self.num_envs],
      device=DEVICE,
    )

  def step(self, actions: torch.Tensor):
    reward = 1 - (actions - self.place).norm(dim=-1)
    self.common_step_counter += 1
    self.episode_length_buf += 1
    chance = torch.rand(self.num_envs, generator=self.random, device=DEVICE)
    fallen = chance < 0.03
    time_outs = (self.episode_length_buf >= self.max_episode_length) & ~fallen
    dones = fallen | time_outs
    self.episode_length_buf[dones] = 0
    self._draw(dones | (self.episode_length_buf % 5 == 0))
    return self.get_observations(), reward, dones.long(), {"time_outs": time_outs}

  def _draw(self, new: torch.Tensor) -> None:
    images = torch.randn(self.patches.shape, generator=self.random, device=DEVICE)
    marked = torch.randint(
      len(self.places), (self.num_envs,), generator=self.random, device=DEVICE
    )
    if not self.blank:
      images[torch.arange(self.num_envs), marked] += self.mark
    self.patches[new] = images[new].half()
    self.place[new] = self.places[marked[new]]
    self.fresh = new


def _runner(env: VecEnv, log_dir=None, **algorithm) -> ImageRunner:
  cfg = ImagePolicyCfg(logger="tensorboard", upload_model=False)
  cfg.actor.grid = GRID
  cfg.algorithm.where_points = {"mark": 0}
  cfg.algorithm.where_in_view = {"mark": 0}
  for name, value in algorithm.items():
    setattr(cfg.algorithm, name, value)
  torch.manual_seed(0)
  return ImageRunner(env, asdict(cfg), log_dir, DEVICE)


def _storage(env: VecEnv, steps: int = 40) -> ImageRolloutStorage:
  obs = env.get_observations()
  return ImageRolloutStorage("rl", env.num_envs, steps, obs, [2], DEVICE)


def _fill(env: VecEnv, storage: ImageRolloutStorage) -> list[TensorDict]:
  """One rollout as PPO stores it. Returns what was seen at each step."""
  seen = []
  with torch.inference_mode():
    for _ in range(storage.num_transitions_per_env):
      obs = env.get_observations()
      seen.append(obs.clone())
      step = RolloutStorage.Transition()
      step.observations = storage.keep(obs)
      step.actions = torch.zeros(env.num_envs, 2, device=DEVICE)
      _, step.rewards, step.dones, _ = env.step(step.actions)
      step.values = torch.zeros(env.num_envs, 1, device=DEVICE)
      step.actions_log_prob = torch.zeros(env.num_envs, device=DEVICE)
      step.distribution_params = (step.actions,)
      storage.add_transition(step)
  return seen


def test_every_image_is_kept_once() -> None:
  env = PointAtTheMark()
  storage = _storage(env)

  drawn = sum(int(obs["fresh"].sum()) for obs in _fill(env, storage))

  assert storage.num_images == drawn
  storage.clear()
  storage.carry_over()
  assert storage.num_images == env.num_envs, "the images in use go on"
  drawn = sum(int(obs["fresh"].sum()) for obs in _fill(env, storage))
  assert storage.num_images == env.num_envs + drawn
  assert "patches" not in storage.observations.keys()


@pytest.mark.parametrize("steps_per_image", [5, 1000])
def test_the_pool_gives_back_what_was_seen(steps_per_image: int) -> None:
  # With 1,000 steps per image there is far too little room, so that the pool must grow.
  env = PointAtTheMark()
  storage = ImageRolloutStorage(
    "rl", env.num_envs, 40, env.get_observations(), [2], DEVICE, steps_per_image
  )
  own = torch.zeros(env.num_envs, 6, device=DEVICE)
  for _ in range(3):
    for step, obs in enumerate(_fill(env, storage)):
      number = storage.observations["image"][step, :, 0]
      own = torch.where(obs["fresh"], obs["own"], own)
      assert torch.equal(storage.images.patches[number], obs["patches"])
      assert torch.equal(storage.images.own[number], own)
      assert torch.equal(storage.observations["own"][step], obs["own"])
    storage.clear()
    storage.carry_over()


def test_room_for_the_usual_number_of_images() -> None:
  assert len(_storage(PointAtTheMark()).images.patches) == 64 * (40 / 5 + 2)


def test_a_step_is_stored_before_the_next_image_overwrites_it() -> None:
  env = PointAtTheMark()
  alg = _runner(env).alg
  obs = env.get_observations()
  with torch.inference_mode():
    for step in range(12):
      seen = obs["patches"].clone()
      obs, rewards, dones, extras = env.step(alg.act(obs))
      alg.process_env_step(obs, rewards, dones, extras)
      number = alg.storage.observations["image"][step, :, 0]
      assert torch.equal(alg.storage.images.patches[number], seen)


def _record(num_envs: int, steps: int, actor: ImageModel) -> list[tuple]:
  """Steps for two learners. `reading` is what `actor` reads, as an observation."""
  env = PointAtTheMark(num_envs, seed=3)
  still = env.patches.clone()
  record = []
  reader = copy.deepcopy(actor)
  with torch.inference_mode():
    for _ in range(steps):
      obs = env.get_observations()
      obs["patches"] = still
      reader(obs)
      obs["reading"] = reader.reading.clone()
      _, rewards, dones, extras = env.step(torch.zeros(num_envs, 2, device=DEVICE))
      record.append((obs, rewards, dones, extras))
  return record


def _learn_from(alg: PPO, record: list[tuple], updates: int) -> list[dict]:
  torch.manual_seed(5)
  losses = []
  steps = alg.storage.num_transitions_per_env
  for update in range(updates):
    with torch.inference_mode():
      for obs, rewards, dones, extras in record[update * steps : (update + 1) * steps]:
        alg.act(obs)
        alg.process_env_step(obs, rewards, dones, extras)
      alg.compute_returns(record[(update + 1) * steps][0])
    losses.append(alg.update() | {"rate": 1e3 * alg.learning_rate})
  return losses


def test_same_update_as_rsl_rl() -> None:
  # The reader is held still, so that rsl_rl's recurrent model can be given its readings.
  # Episodes, images, time-outs and hidden states come at random moments.
  env = PointAtTheMark(num_envs=32)
  obs = env.get_observations()
  groups = {"actor": ["own"], "critic": ["critic"]}
  model = dict(
    hidden_dims=(256, 128), distribution_cfg={"class_name": "GaussianDistribution"}
  )
  torch.manual_seed(2)
  ours = ImageModel(
    obs, groups, "actor", 2, grid=GRID, obs_normalization=False, **model
  )
  ours = ours.to(DEVICE)
  ours.reader.requires_grad_(False)
  critic = MLPModel(obs, groups, "critic", 1).to(DEVICE)
  record = _record(32, 121, ours)

  obs = record[0][0]
  theirs = RNNModel(obs, {"actor": ["reading", "own"]}, "actor", 2, **model).to(DEVICE)
  theirs.rnn.load_state_dict(ours.memory.state_dict())
  theirs.mlp.load_state_dict(ours.mlp.state_dict())
  obs = obs.exclude("patches", "fresh")
  settings = dict(learning_rate=3e-4, device=DEVICE)
  rsl_rl = PPO(
    theirs,
    copy.deepcopy(critic),
    RolloutStorage("rl", 32, 40, obs, [2], DEVICE),
    **settings,
  )
  expected = _learn_from(
    rsl_rl, [(o.exclude("patches", "fresh"), *rest) for o, *rest in record], 3
  )
  storage = ImageRolloutStorage("rl", 32, 40, record[0][0], [2], DEVICE)
  image_ppo = ImagePPO(ours, critic, storage, where_loss_coef=0.0, **settings)
  losses = _learn_from(image_ppo, record, 3)

  for ours_, theirs_ in zip(losses, expected, strict=True):
    for name, value in theirs_.items():
      assert ours_[name] == pytest.approx(value, abs=1e-4), name
  assert torch.stack([r[3]["time_outs"] for r in record]).any()


def test_the_first_look_back_finds_the_same_commands() -> None:
  # Also for images that were read before the last update: they are read again after it.
  env = PointAtTheMark()
  runner = _runner(env)
  runner.learn(2)
  alg = runner.alg
  obs = env.get_observations()
  with torch.inference_mode():
    for _ in range(40):
      obs, rewards, dones, extras = env.step(alg.act(obs))
      alg.process_env_step(obs, rewards, dones, extras)
  alg.actor.images = alg.storage.images
  batch = next(alg.storage.recurrent_mini_batch_generator(1, 1))

  alg.actor(
    batch.observations, batch.masks, batch.hidden_states[0], stochastic_output=True
  )

  change = alg.actor.output_mean - batch.old_distribution_params[0]
  assert change.abs().max() < 1e-4


def _distance(runner: ImageRunner, env: PointAtTheMark) -> float:
  """Median distance of the commands from the marks, without exploration."""
  policy = runner.get_inference_policy(DEVICE)
  policy.reset()
  wrong = []
  with torch.inference_mode():
    obs = env.get_observations()
    obs["fresh"][:] = True
    for _ in range(30):
      place = env.place.clone()
      commands = policy(obs)
      wrong.append((commands - place).norm(dim=-1))
      obs, _, dones, _ = env.step(commands)
      policy.reset(dones)
  return torch.stack(wrong).median().item()


@pytest.mark.parametrize("blank", [False, True])
def test_it_learns_to_look(blank: bool) -> None:
  env = PointAtTheMark(blank=blank)
  runner = _runner(env)

  runner.learn(30)

  distance = _distance(runner, env)
  assert distance > 0.5 if blank else distance < 0.2


def test_the_named_places_are_logged() -> None:
  env = PointAtTheMark()
  alg = _runner(env).alg
  obs = env.get_observations()
  with torch.inference_mode():
    for _ in range(40):
      obs, rewards, dones, extras = env.step(alg.act(obs))
      alg.process_env_step(obs, rewards, dones, extras)
    alg.compute_returns(obs)

  losses = alg.update()

  # Marks lie 0.3 to 1.4 from the middle, in metres.
  assert 30 < losses["mark_cm"] < 140
  assert losses["where"] > 0


def _rollout(env: VecEnv, alg: ImagePPO) -> None:
  obs = env.get_observations()
  with torch.inference_mode():
    for _ in range(alg.storage.num_transitions_per_env):
      obs, rewards, dones, extras = env.step(alg.act(obs))
      alg.process_env_step(obs, rewards, dones, extras)
    alg.compute_returns(obs)


def _commands(alg: ImagePPO) -> torch.Tensor:
  """The mean commands for what the storage holds."""
  batch = next(alg.storage.recurrent_mini_batch_generator(1, 1))
  with torch.no_grad():
    return alg.actor(batch.observations, batch.masks, batch.hidden_states[0])


@pytest.mark.parametrize("keep_commands", [1.0, 0.0])
def test_a_pass_for_seeing_leaves_the_commands_alone(
  monkeypatch, keep_commands
) -> None:
  # Without the term that keeps them, the same passes move the commands far more.
  env = PointAtTheMark()
  alg = _runner(env, seeing_passes=4, keep_commands_coef=keep_commands).alg
  _rollout(env, alg)
  learn_to_see, seen = alg._learn_to_see, {}

  def watched():
    seen["before"], weights = _commands(alg), copy.deepcopy(alg.actor.state_dict())
    critic = copy.deepcopy(alg.critic.state_dict())
    result = learn_to_see()
    seen["after"] = _commands(alg)
    after = alg.actor.state_dict()
    seen["changed"] = {n for n in weights if not torch.equal(weights[n], after[n])}
    for name, value in alg.critic.state_dict().items():
      assert torch.equal(critic[name], value)
    return result

  monkeypatch.setattr(alg, "_learn_to_see", watched)
  losses = alg.update()

  moved = (seen["after"] - seen["before"]).square().mean().sqrt().item()
  assert moved < 0.05 if keep_commands else moved > 0.05
  assert any(name.startswith("reader") for name in seen["changed"])
  assert losses["seeing_kl"] < 0.02 if keep_commands else losses["seeing_kl"] > 0


def test_a_pass_for_seeing_teaches_to_see() -> None:
  # However slowly PPO has to go.
  errors = []
  for passes in (0, 2):
    env = PointAtTheMark()
    runner = _runner(env, seeing_passes=passes, learning_rate=3e-5, schedule="fixed")
    runner.learn(8)
    alg = runner.alg
    _rollout(env, alg)
    errors.append(alg.update()["mark_cm"])

  assert errors[1] < 0.5 * errors[0]


def test_the_logged_error_is_of_rollouts_not_yet_learned_from() -> None:
  # Five passes over the same few robots teach their places by heart.
  env = PointAtTheMark()
  # As a turn, a mark's place is the double of the angle at which it is seen.
  turns = {"mark": 0}
  alg = _runner(env, learning_rate=1e-3, schedule="fixed", where_turns=turns).alg
  obs = env.get_observations()
  with torch.inference_mode():
    for _ in range(40):
      obs, rewards, dones, extras = env.step(alg.act(obs))
      alg.process_env_step(obs, rewards, dones, extras)
    alg.compute_returns(obs)
  measured = alg.symmetry.compute_loss
  errors, in_view, turned = [], [], []

  def measure(actor, batch, size):
    loss = measured(actor, batch, size)
    wrong = actor.where - unpad_trajectories(batch.observations["where"], batch.masks)
    wrong = 100 * wrong.detach().norm(dim=-1)
    shown = unpad_trajectories(batch.observations["in_view"], batch.masks)[..., 0]
    errors.append(wrong.median().item())
    in_view.append(wrong[shown].median().item())
    told, true = (
      torch.view_as_complex(x[..., :2].contiguous())
      for x in (
        actor.where.detach(),
        unpad_trajectories(batch.observations["where"], batch.masks),
      )
    )
    turned.append((told / true).angle().abs().rad2deg().median().item() / 2)
    return loss

  alg.symmetry.compute_loss = measure

  losses = alg.update()

  assert len(errors) == 20
  assert losses["mark_cm"] == pytest.approx(sum(errors[:4]) / 4, rel=1e-3)
  assert losses["mark_in_view_cm"] == pytest.approx(sum(in_view[:4]) / 4, rel=1e-3)
  assert losses["mark_in_view_cm"] > losses["mark_cm"] + 1, "those are far out"
  assert losses["mark_turn_deg"] == pytest.approx(sum(turned[:4]) / 4, rel=1e-3)
  assert 0 < losses["mark_in_view_turn_deg"] < 90
  assert sum(errors[-4:]) < 0.9 * sum(errors[:4])


def test_going_on_after_a_stop(tmp_path, monkeypatch) -> None:
  # What the exported file says about the robot needs a real environment.
  monkeypatch.setattr(ImageRunner, "get_export_metadata", lambda *_: {})
  before = _runner(PointAtTheMark(), str(tmp_path), seeing_passes=1)
  before.learn(3)
  before.save(str(tmp_path / "model.pt"))
  after = _runner(PointAtTheMark(seed=1), seeing_passes=1)
  after.load(str(tmp_path / "model.pt"))

  old, new = before.alg.save(), after.alg.save()
  assert before.alg.actor.where_normalizer.count == 3 * 40 * 64
  for part in ("actor_state_dict", "critic_state_dict"):
    for name, value in old[part].items():
      assert torch.equal(new[part][name], value), name
  assert (
    old["optimizer_state_dict"]["param_groups"]
    == (new["optimizer_state_dict"]["param_groups"])
  )
  for optimizer in ("optimizer_state_dict", "seeing_optimizer_state_dict"):
    assert old[optimizer]["state"]
    for number, state in old[optimizer]["state"].items():
      for name, value in state.items():
        assert torch.equal(new[optimizer]["state"][number][name], value)
  assert after.alg.learning_rate == before.alg.learning_rate
  assert after.current_learning_iteration == before.current_learning_iteration
  assert after.env.common_step_counter == before.env.common_step_counter
  assert list(tmp_path.glob("*.onnx")), "every checkpoint comes with an exported policy"
  after.learn(1)


@pytest.mark.skipif(DEVICE == "cpu", reason="counts GPU memory")
def test_memory_stays_flat() -> None:
  runner = _runner(PointAtTheMark())
  runner.learn(3)
  held, most = torch.cuda.memory_allocated(), torch.cuda.max_memory_allocated()

  runner.learn(20)

  assert torch.cuda.memory_allocated() < held + 1e6
  assert torch.cuda.max_memory_allocated() < 1.1 * most
