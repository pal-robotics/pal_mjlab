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
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_from_euler_xyz,
  quat_mul,
)
from onnx.reference import ReferenceEvaluator
from packing_env import build_at_the_table, layout_at_the_table
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing import TASK
from pal_mjlab.tasks.manipulation.packing import observations as seen
from pal_mjlab.tasks.manipulation.packing.env_cfg import packing_env_cfg
from pal_mjlab.tasks.manipulation.packing.progress import STAGES, stages, touched
from pal_mjlab.tasks.manipulation.packing.scene import (
  arm_force,
  crate_height,
  crate_pose,
)
from pal_mjlab.tasks.manipulation.scenarios.table import Table
from tensordict import TensorDict
from test_eurobox import unpainted

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)

OWN = {
  "joint_pos": 28,
  "joint_vel": 28,
  "hands_place": 6,
  "hands_axes": 12,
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
  "box_in_hands": 18,
  "hands_on_box": 2,
  "crate_place": 3,
  "crate_turn": 2,
  "crate_size": 1,
  "table_place": 1,
  "way_left": 1,
}
REWARDS = ("packing", "in_view", "action_rate", "joint_limits", "hard_contact")
REWARDS += ("loose_box", "crate_push")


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
    "where": [("where", 10)],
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


def test_every_real_start_has_another_posture(env) -> None:
  robot, starts = env.scene["robot"], []
  arms = robot.find_joints(("pelvis_2_joint", "arm_.*"))[0]
  others = [n for n in range(robot.num_joints) if n not in arms]
  for seed in range(20):
    env.reset(seed=seed)
    starts.append(robot.data.joint_pos - robot.data.default_joint_pos)
    target = env.action_manager.get_term("upper_body").target[:, :-1]
    assert torch.allclose(target, robot.data.joint_pos[:, _upper(env)])
    env.step(torch.zeros((env.num_envs, 18), device=env.device))
    assert arm_force(env).max() == 0, "an arm touches the table or the crate"
    assert not touched(env).any()
  off = torch.cat(starts)
  # The elbows start 0.065 before the end of their range.
  assert 0.06 < off[:, arms].amax(0).min() and off[:, arms].max() < 0.1 + 1e-5
  assert -0.09 > off[:, arms].amin(0).max() and off[:, arms].min() > -0.1 - 1e-5
  assert off[:, others].abs().max() < 1e-6


def _upper(env) -> list[int]:
  names = env.action_manager.get_term("upper_body").joint_names
  return env.scene["robot"].find_joints(names, preserve_order=True)[0]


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


def _anyhow(env, seed: int) -> None:
  """Every robot somewhere, turned and a little tilted, with its joints anywhere."""
  env.reset(seed=seed)
  robot = env.scene["robot"]
  low, high = robot.data.soft_joint_pos_limits[0].unbind(-1)
  joints = robot.data.joint_pos.clone()
  moved = robot.find_joints(["pelvis_2_joint", "arm_.*"])[0]
  share = torch.rand((env.num_envs, len(moved)), device=env.device)
  joints[:, moved] = low[moved] + (high - low)[moved] * share
  robot.write_joint_state_to_sim(joints, 0 * joints)
  pose = robot.data.root_link_pose_w.clone()
  pose[:, :3] += 0.3 * torch.rand((env.num_envs, 3), device=env.device)
  angles = torch.rand((3, env.num_envs), device=env.device) - 0.5
  angles *= torch.tensor([[0.4], [0.4], [2 * math.pi]], device=env.device)
  pose[:, 3:] = quat_from_euler_xyz(*angles)
  robot.write_root_link_pose_to_sim(pose)
  env.sim.forward()
  env.scene.update(0.0)


def test_the_hands_are_where_the_simulation_has_them(env) -> None:
  _anyhow(env, seed=2)
  robot = env.scene["robot"]

  def places(*names: str) -> torch.Tensor:
    found = robot.find_bodies(names, preserve_order=True)[0]
    return robot.data.body_link_pos_w[:, found]

  # The heading is where the robot's x points, seen from above.
  ahead = matrix_from_quat(robot.data.root_link_quat_w)[:, :2, 0]
  cos, sin = torch.nn.functional.normalize(ahead, dim=1).unbind(1)
  one, zero = torch.ones_like(cos), torch.zeros_like(cos)
  level = torch.stack([cos, sin, zero, -sin, cos, zero, zero, zero, one], 1)
  level = level.view(-1, 3, 3)
  hands = places("gripper_left_grasping_link", "gripper_right_grasping_link")
  way = hands - robot.data.root_link_pos_w[:, None]
  wanted = torch.einsum("nij,nhj->nhi", level, way)
  assert torch.allclose(seen.hands_place(env), wanted.flatten(1), atol=1e-5)

  told = seen.hands_axes(env).view(env.num_envs, 2, 2, 3)
  fingers = hands - places("arm_left_7_link", "arm_right_7_link")
  first = places(
    "gripper_left_fingertip_left_link", "gripper_right_fingertip_left_link"
  )
  last = places(
    "gripper_left_fingertip_right_link", "gripper_right_fingertip_right_link"
  )
  for number, along in enumerate((fingers, first - last)):
    along = torch.nn.functional.normalize(along, dim=2)
    along = torch.einsum("nij,nhj->nhi", level, along)
    cosine = (told[:, :, number] * along).sum(2)
    assert (cosine.abs() > 0.995).all(), number
  assert ((told[:, :, 0] * along).sum(2).abs() < 0.1).all()


@pytest.mark.parametrize("side", [0, 1])
def test_a_box_in_the_hand_reads_the_same_everywhere(env, side) -> None:
  """1 cm beyond the middle of the fingers, 2 cm aside, and turned in the hand."""
  _anyhow(env, seed=3 + side)
  robot = env.scene["robot"]
  name = ("gripper_left_grasping_link", "gripper_right_grasping_link")[side]
  place, quat = robot.data.body_link_pose_w[:, robot.find_bodies(name)[0][0]].split(
    [3, 4], 1
  )
  held = torch.tensor([[0.01, 0.0, 0.02]], device=env.device).expand(env.num_envs, 3)
  turn = quat_from_euler_xyz(*torch.tensor([[0.3], [-0.2], [0.5]], device=env.device))
  turn = turn.expand(env.num_envs, 4)
  pose = torch.cat([place + quat_apply(quat, held), quat_mul(quat, turn)], 1)
  env.scene["box"].write_root_link_pose_to_sim(pose)
  env.sim.forward()

  told = seen.box_in_hands(env).view(env.num_envs, 2, 9)[:, side]

  axes = matrix_from_quat(turn).mT[:, :2].flatten(1)
  assert torch.allclose(told, torch.cat([held, axes], 1), atol=1e-4)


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
  assert torch.allclose(where[:, 6:8], turn, atol=1e-3)
  box = env.scene["box"].data.root_link_quat_w  # It lies flat at a reset.
  angle = 2 * torch.atan2(box[:, 3], box[:, 0])
  turn = 0.1 * torch.stack([(2 * angle).cos(), (2 * angle).sin()], 1)
  assert torch.allclose(where[:, 8:], turn, atol=1e-3)


def test_the_turn_of_a_box_however_it_is_held(env) -> None:
  """Its long side points somewhere: from which end is the same, and on end it has no turn."""
  env.reset(seed=0)
  box = env.scene["box"]

  def turn_of(*euler: float) -> torch.Tensor:
    angles = torch.tensor([euler], device=env.device).expand(env.num_envs, 3)
    pose = torch.cat([box.data.root_link_pos_w, quat_from_euler_xyz(*angles.mT)], 1)
    box.write_root_link_pose_to_sim(pose)
    env.sim.forward()
    env.scene.update(0.0)
    return seen.box_turn(env)

  some, end = turn_of(0.0, 0.0, 0.5), turn_of(0.0, 0.0, 0.5 + math.pi)
  assert torch.allclose(some, end, atol=1e-3)
  wanted = torch.tensor([math.cos(1.0), math.sin(1.0)], device=env.device)
  assert torch.allclose(some, wanted.expand_as(some), atol=1e-3)
  assert torch.allclose(turn_of(1.2, 0.0, 0.5), some, atol=1e-3), "rolled about it"
  assert turn_of(0.0, math.pi / 2, 0.5).abs().max() < 1e-3, "standing on end"


def test_stages_of_the_way(env) -> None:
  env.reset(seed=0)
  layout = layout_at_the_table(env)
  crate = crate_pose(env).clone()
  crate[:, :3] -= env.scene.env_origins
  everyone = torch.arange(env.num_envs, device=env.device)
  rim, half = crate_height(env), layout["box_half"][:, 2]

  def reached(x: float, height: torch.Tensor) -> dict[str, torch.Tensor]:
    box = crate.clone()
    box[:, 0] += x
    box[:, 2] += height
    build_at_the_table(env, everyone, layout, box, crate)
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
    f"Episode_Reward/{name}" for name in REWARDS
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
  assert low == pytest.approx([-1.0] * 15 + [-0.15] + [0.0] * 2)
  assert high == pytest.approx([1.0] * 15 + [0.15] + [0.07] * 2)
  assert fastest == pytest.approx([1.0] * 15 + [0.15] + [0.14] * 2)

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
  starts = {"table": "there/starts.pt"}
  trained = packing_env_cfg([Table()], starts=starts)
  played = packing_env_cfg([Table()], starts=starts, play=True)
  assert trained.events["starts"].params["library"] == "there/starts.pt"
  assert trained.observations["own"].enable_corruption
  assert played.events["starts"].params["library"] == ""
  assert not played.observations["own"].enable_corruption


def test_packing_ends_the_episode_as_a_time_out(env) -> None:
  """So that PPO counts the reward to come. Else it would learn not to finish."""
  env.reset(seed=0)
  layout = layout_at_the_table(env)
  crate = crate_pose(env).clone()
  crate[:, :3] -= env.scene.env_origins
  box = crate.clone()
  box[:, 2] += 0.021 + layout["box_half"][:, 2]
  build_at_the_table(
    env, torch.arange(env.num_envs, device=env.device), layout, box, crate
  )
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
