"""The packing task with the true state: what is seen, what is logged, and how it is judged."""

import math
from dataclasses import asdict

import mjlab
import onnx
import pytest
import torch
import tyro
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.scripts.train import TrainConfig
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
from onnx.reference import ReferenceEvaluator
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing import TASK
from pal_mjlab.tasks.manipulation.packing.env_cfg import packing_env_cfg
from pal_mjlab.tasks.manipulation.packing.progress import STAGES, stages
from pal_mjlab.tasks.manipulation.packing.scene import build, crate_height, crate_pose
from tensordict import TensorDict
from test_eurobox import unpainted

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)

OWN = {
  "joint_pos": 28,
  "joint_vel": 28,
  "grippers": 2,
  "gravity": 3,
  "turning": 3,
  "target": 16,
  "gripper_target": 2,
  "last_action": 18,
}
STATE = {
  "box_place": 3,
  "box_axes": 6,
  "box_speed": 6,
  "box_size": 3,
  "box_mass": 1,
  "hands_to_box": 6,
  "hands_on_box": 2,
  "crate_place": 3,
  "crate_turn": 2,
  "crate_size": 1,
  "table_place": 1,
  "way_left": 1,
}


@pytest.fixture(scope="module")
def env():
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 16
  with unpainted():
    env = ManagerBasedRlEnv(cfg, get_test_device())
  yield env
  env.close()


def test_the_observations_and_their_order(env) -> None:
  terms = env.observation_manager.active_terms
  dims = env.observation_manager.group_obs_term_dim
  found = {
    group: {name: size for name, (size,) in zip(names, dims[group], strict=True)}
    for group, names in terms.items()
  }
  assert {name: list(group.items()) for name, group in found.items()} == {
    "own": list(OWN.items()),
    "state": list(STATE.items()),
    "critic": list((OWN | STATE).items()),
    "where": [("where", 8)],
  }
  assert load_rl_cfg(TASK).obs_groups == {
    "actor": ("own", "state"),
    "critic": ("critic",),
  }
  assert env.action_manager.total_action_dim == 18


def test_two_hundred_random_steps(env) -> None:
  env.reset(seed=0)
  for _ in range(200):
    action = 2 * torch.rand((env.num_envs, 18), device=env.device) - 1
    observations, reward, *_ = env.step(action)
    assert all(value.isfinite().all() for value in observations.values())
    assert reward.isfinite().all() and reward.abs().max() < 1


def test_only_what_the_robot_feels_is_noisy(env) -> None:
  env.reset(seed=0)
  own, critic = env.obs_buf["own"], env.obs_buf["critic"]
  size = sum(OWN.values())
  assert not torch.equal(own, critic[:, :size])
  assert (own - critic[:, :size]).abs().max() <= 1.5
  assert torch.equal(env.obs_buf["state"], critic[:, size:])


def test_places_do_not_depend_on_where_the_robot_stands(env) -> None:
  """Everything is turned by 70 degrees and moved. The policy sees the same."""
  env.reset(seed=0)
  before = {name: env.obs_buf[name].clone() for name in ("state", "where")}
  turn = torch.tensor([[0.0], [0.0], [math.radians(70)]], device=env.device)
  quat = quat_from_euler_xyz(*turn).expand(env.num_envs, 4)
  cos, sin = math.cos(math.radians(70)), math.sin(math.radians(70))
  for entity in env.scene.entities.values():
    if entity.is_fixed_base:
      continue
    places = entity.indexing.free_joint_q_adr
    pose = env.sim.data.qpos[:, places].clone()
    x, y = (pose[:, :2] - env.scene.env_origins[:, :2]).unbind(1)
    moved = torch.stack([cos * x - sin * y + 0.2, sin * x + cos * y - 0.1], 1)
    pose[:, :2] = moved + env.scene.env_origins[:, :2]
    pose[:, 3:] = quat_mul(quat, pose[:, 3:])
    env.sim.data.qpos[:, places] = pose
  env.sim.forward()
  env.scene.update(0.0)

  after = env.observation_manager.compute()

  for name, value in before.items():
    assert torch.allclose(after[name], value, atol=2e-4), name


def test_where_is_what_the_camera_task_has_to_say(env) -> None:
  env.reset(seed=1)
  where = env.obs_buf["where"]
  base = env.scene["robot"].data.root_link_pos_w  # The robots face ahead at a reset.
  assert torch.allclose(
    where[:, :3], env.scene["box"].data.root_link_pos_w - base, atol=1e-3
  )
  crate = crate_pose(env)
  assert torch.allclose(where[:, 3:6], crate[:, :3] - base, atol=1e-3)
  angle = 2 * torch.atan2(crate[:, 6], crate[:, 3])
  turn = 0.1 * torch.stack([(2 * angle).cos(), (2 * angle).sin()], 1)
  assert torch.allclose(where[:, 6:], turn, atol=1e-3)


def test_stages_of_the_way(env) -> None:
  env.reset(seed=0)
  layout = {name: value.clone() for name, value in env.extras["packing"].items()}
  crate = crate_pose(env).clone()
  crate[:, :3] -= env.scene.env_origins
  everyone = torch.arange(env.num_envs, device=env.device)
  rim, half = crate_height(env), layout["box_half"][:, 2]

  def reached(x: float, height: torch.Tensor) -> dict[str, torch.Tensor]:
    box = crate.clone()
    box[:, 0] += x
    box[:, 2] += height
    build(env, everyone, layout, box, crate)
    env.sim.forward()
    env.scene.update(0.0)
    return dict(zip(STAGES, stages(env).unbind(1), strict=True))

  lying = reached(1.0, half + 0.001)
  assert not any(stage.any() for stage in lying.values())
  up = reached(1.0, half + 0.06)
  assert up["lifted"].all() and not up["over_crate"].any()
  over = reached(0.0, rim + 0.05)
  assert over["over_crate"].all() and not over["inside"].any()
  within = reached(0.0, 0.02 + half + 0.001)
  assert within["inside"].all() and within["done"].all()
  assert not within["touched"].any()


def test_the_log_says_how_far_episodes_get(env) -> None:
  env.reset(seed=0)
  env.episode_length_buf[:] = env.max_episode_length - 1
  _, _, _, time_outs, extras = env.step(torch.zeros((env.num_envs, 18)))

  log = extras["log"]
  assert time_outs.all()
  assert log["Starts/share_real"] == 1.0 and log["Starts/success_real"] == 0.0
  for stage in STAGES:
    assert log[f"Stages/real_{stage}"] == 0.0, stage
  assert {name for name in log if name.startswith("Episode_Reward/")} == {
    f"Episode_Reward/{name}"
    for name in ("packing", "in_view", "action_rate", "joint_limits", "hard_contact")
  }
  assert {name for name in log if name.startswith("Episode_Termination/")} == {
    f"Episode_Termination/{name}"
    for name in ("time_out", "packed", "fallen", "box_lost", "crate_lost", "broken")
  }


def test_the_exported_file_says_what_goes_in_and_out(env, tmp_path) -> None:
  env.reset(seed=0)
  agent = asdict(load_rl_cfg(TASK))
  wrapped = RslRlVecEnvWrapper(env)
  runner = load_runner_cls(TASK)(wrapped, agent, str(tmp_path), get_test_device())
  runner.save(str(tmp_path / "model_0.pt"))

  model = onnx.load(tmp_path / f"{tmp_path.name}.onnx")
  told = {entry.key: entry.value.split(",") for entry in model.metadata_props}
  assert told["observation_names"] == [*OWN, *STATE]
  assert told["action_names"] == [
    "pelvis_2_joint",
    *(f"arm_left_{number}_joint" for number in range(1, 8)),
    *(f"arm_right_{number}_joint" for number in range(1, 8)),
    "base_height",
    "gripper_left_finger_joint",
    "gripper_right_finger_joint",
  ]
  # What -1 and 1 stand for: rad/s, m/s for the height, and an opening in m.
  assert told["action_kinds"] == ["speed"] * 16 + ["position"] * 2
  low, high, fastest = (
    [float(value) for value in told[f"action_{name}"]]
    for name in ("low", "high", "max_speeds")
  )
  assert low == pytest.approx([-2.0] * 15 + [-0.15] + [0.0] * 2)
  assert high == pytest.approx([2.0] * 15 + [0.15] + [0.07] * 2)
  assert fastest == pytest.approx([2.0] * 15 + [0.15] + [0.14] * 2)

  seen = TensorDict(dict(env.obs_buf), batch_size=[env.num_envs])[:1]
  with torch.no_grad():
    wanted = runner.get_inference_policy(device=get_test_device())(seen)
  inputs = torch.cat([seen["own"], seen["state"]], 1).cpu().numpy()
  [name] = [entry.name for entry in model.graph.input]
  [said] = ReferenceEvaluator(model).run(None, {name: inputs})
  assert torch.allclose(torch.from_numpy(said), wanted.cpu(), atol=1e-4)


def test_folders_and_robots_come_from_the_command_line() -> None:
  args = "--env.scene.num-envs 7 --env.actions.upper-body.controller there/wbc "
  args += "--env.events.starts.params.library there/starts.pt --agent.resume True"
  cfg = tyro.cli(
    TrainConfig,
    args=args.split(),
    default=TrainConfig.from_task(TASK),
    config=mjlab.TYRO_FLAGS,
  )
  assert cfg.env.scene.num_envs == 7
  assert cfg.env.actions["upper_body"].controller == "there/wbc"
  assert cfg.env.events["starts"].params["library"] == "there/starts.pt"
  assert cfg.agent.resume


def test_playing_begins_at_the_real_start_without_noise() -> None:
  trained = packing_env_cfg(starts="there/starts.pt")
  played = packing_env_cfg(starts="there/starts.pt", play=True)
  assert trained.events["starts"].params["library"] == "there/starts.pt"
  assert trained.observations["own"].enable_corruption
  assert played.events["starts"].params["library"] == ""
  assert not played.observations["own"].enable_corruption


def test_packing_ends_the_episode_as_a_time_out(env) -> None:
  """So that PPO counts the reward to come. Else it would learn not to finish."""
  env.reset(seed=0)
  layout = {name: value.clone() for name, value in env.extras["packing"].items()}
  crate = crate_pose(env).clone()
  crate[:, :3] -= env.scene.env_origins
  box = crate.clone()
  box[:, 2] += 0.021 + layout["box_half"][:, 2]
  build(env, torch.arange(env.num_envs, device=env.device), layout, box, crate)
  env.sim.forward()

  for _ in range(55):
    _, _, terminated, time_outs, _ = env.step(torch.zeros((env.num_envs, 18)))
    if env.termination_manager.get_term("packed").any():
      break

  packed = env.termination_manager.get_term("packed")
  assert packed.all() and time_outs[packed].all() and not terminated.any()


def test_commands_stay_within_what_the_actions_take(env) -> None:
  env.reset(seed=0)
  wrapped = RslRlVecEnvWrapper(env)
  runner = load_runner_cls(TASK)(
    wrapped, asdict(load_rl_cfg(TASK)), device=get_test_device()
  )
  actor = runner.alg.get_policy()
  with torch.no_grad():
    actions = actor(wrapped.get_observations(), stochastic_output=True)
  assert actions.abs().max() <= 1
  assert actor.output_std.mean().item() == pytest.approx(0.3, abs=0.02)
