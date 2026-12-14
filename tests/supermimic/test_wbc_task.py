"""The Kangaroo WBC task trained with SuperMimic (``tasks/supermimic_wbc``)."""

from pathlib import Path

import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.scripts.train import TrainConfig, run_train
from pal_mjlab.rl.supermimic.command_model import command_model_of
from pal_mjlab.rl.supermimic.contracts import check_contract
from pal_mjlab.rl.supermimic.heads import AnalyticHeads
from pal_mjlab.rl.supermimic.imagination import batch_source, sim_batch
from pal_mjlab.rl.supermimic.supermimic import (
  CriticUpdateCfg,
  PolicyUpdateCfg,
  SuperMimicCfg,
  WorldModelUpdateCfg,
)
from pal_mjlab.rl.supermimic.terms import imu_tilt, site_projected_gravity
from pal_mjlab.tasks.supermimic_wbc.kangaroo.env_cfgs import (
  FEET_BODIES,
  IMU_SITE,
  pal_kangaroo_grippers_flat_supermimic_wbc_env_cfg,
)
from pal_mjlab.tasks.supermimic_wbc.wbc_env_cfg import FAILURE_TERMS
from pal_mjlab.tasks.WBC.mdp.observations import ref_CoP_vs_CoM

TASK = "Mjlab-SuperMimic-WBC-Flat-Pal-Kangaroo-Grippers"
CSV = Path(__file__).parent / "fixtures" / "wbc_csv_tiny"  # 50 Hz (make_wbc_csv.py)


def _set_motion(motion) -> None:
  motion.motion_dir = str(CSV)
  motion.input_fps = 50.0
  motion.max_frames = 1000
  motion.precision = "float32"


def _env(rel_fixed_command: float = 0.0) -> ManagerBasedRlEnv:
  cfg = pal_kangaroo_grippers_flat_supermimic_wbc_env_cfg()
  cfg.scene.num_envs = 4
  _set_motion(cfg.commands["motion"])
  cfg.commands["motion"].rel_fixed_command = rel_fixed_command
  cfg.commands["motion"].max_timesteps_fixed = 25
  return ManagerBasedRlEnv(cfg=cfg, device=get_test_device())


@pytest.fixture(scope="module")
def env():
  env = _env()
  yield env
  env.close()


TOLERANCE = {"reward/": 1e-4, "obs/": 1e-4, "command/": 0.0}
# The self-contacts' 1 mm sigmoid (weight -10) turns the float32 noise of a state rebuilt
# from the heading state into ~1e-3 at touching capsules: noise, not a mismatch.
SELF_COLLISION_TOLERANCE = 5e-3


def _assert_contract(env: ManagerBasedRlEnv, steps: int) -> None:
  report = check_contract(env, steps=steps, action_std=0.5, end_terms=("motion_end",))
  assert report.missing == []
  assert report.resets > 0, "the rollout must cover episode ends and resets"
  expected = {f"reward/{n}" for n in env.cfg.rewards if env.cfg.rewards[n].weight} | {
    f"obs/{g}/{t}" for g, grp in env.cfg.observations.items() for t in grp.terms
  }
  assert expected <= set(report.errors)
  errors = dict(report.errors)
  assert errors.pop("reward/self_collisions") <= SELF_COLLISION_TOLERANCE
  for prefix, tol in TOLERANCE.items():
    name, err = max(
      ((n, e) for n, e in errors.items() if n.startswith(prefix)), key=lambda x: x[1]
    )
    assert err <= tol, f"{name}: {err:.2e} > {tol:.0e}"


def test_the_wbc_task_meets_the_contract(env):
  """Every reward and observation as imagination computes it; the command model moves
  and ends the command as the env does (clip ends included)."""
  _assert_contract(env, steps=120)


def test_held_poses_meet_the_contract_too():
  """Stand-still envs (``rel_fixed_command``) hold their first frame, with zero reference
  velocities, and end after ``max_timesteps_fixed`` steps."""
  env = _env(rel_fixed_command=0.5)
  try:
    _assert_contract(env, steps=80)
  finally:
    env.close()


def test_the_export_names_the_reference_joints(env):
  """reference_joint_names: the joints of the goal's ref_joint_pos / ref_joint_vel, in their
  order (the upper body), as the robot needs them to build those terms."""
  meta = env.command_manager.get_term("motion").export_metadata()
  robot = env.scene["robot"]
  for term in ("ref_joint_pos", "ref_joint_vel"):
    ids = env.observation_manager.get_term_cfg("goal", term).params["asset_cfg"].joint_ids
    assert meta["reference_joint_names"] == [robot.joint_names[i] for i in ids]
  assert all("leg" not in j for j in meta["reference_joint_names"])
  assert meta["reference_joint_names"][:2] == ["pelvis_1_joint", "pelvis_2_joint"]


def test_the_goal_is_the_wbc_command(env):
  """The goal terms give what the WBC command's own properties give at the target frame
  (root trajectory and joints from the CSV, CoP vs CoM from the WBC pipeline)."""
  env.reset()
  for _ in range(3):
    env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device))
  cmd = env.command_manager.get_term("motion")
  b = sim_batch(env)
  heads = AnalyticHeads(env, command_model_of(env, "motion"), compile_fk=False)
  goal = {name: fn(b, **p) for name, (fn, p) in heads.goal_terms.items()}
  torch.testing.assert_close(goal["ref_base_height"], cmd.ref_base_height)
  torch.testing.assert_close(goal["ref_base_lin_vel_b"], cmd.ref_base_lin_vel_b, atol=1e-4, rtol=1e-4)
  torch.testing.assert_close(goal["ref_base_ang_vel_b"], cmd.ref_base_ang_vel_b, atol=1e-4, rtol=1e-4)
  torch.testing.assert_close(goal["ref_gravity_b"], cmd.ref_gravity_b, atol=1e-5, rtol=1e-5)
  upper = env.observation_manager.get_term_cfg("goal", "ref_joint_pos").params["asset_cfg"]
  torch.testing.assert_close(goal["ref_joint_pos"], cmd.joint_pos[:, upper.joint_ids])
  torch.testing.assert_close(
    goal["ref_cop_vs_com"],
    ref_CoP_vs_CoM(env, "motion", FEET_BODIES),
    atol=1e-5,
    rtol=1e-5,
  )
  # The reference bodies agree with the WBC pipeline's (the same robot, another FK).
  ref = cmd.command_model().reference(cmd.command_model().state())
  torch.testing.assert_close(
    ref.bodies.pos + env.scene.env_origins[:, None], cmd.body_pos_w, atol=1e-4, rtol=1e-4
  )


def test_failures_are_analytic_and_xi_holds_the_randomization(env):
  heads = AnalyticHeads(env, command_model_of(env, "motion"), compile_fk=False)
  assert set(heads.failures) == set(FAILURE_TERMS) and heads.all_failures_analytic
  parts = batch_source(env).spec.context_parts
  assert {"friction", "encoder_bias", "com_offset", "frictionloss", "damping",
          "armature", "body_friction", "imu_tilt", "kp_scale", "kd_scale", "effort_scale"} <= set(parts)  # fmt: skip


def test_the_policy_reads_gravity_through_the_imu_tilt(env):
  source = batch_source(env)
  xi = source.context()
  tilt = xi[:, source.spec.context_parts["imu_tilt"].columns]
  torch.testing.assert_close(tilt, imu_tilt(env))
  assert 0 < tilt.abs().max() <= 0.02
  b = source.sim()._replace(context=xi)
  true = site_projected_gravity.imagined(b, IMU_SITE)
  read = site_projected_gravity.imagined(b, IMU_SITE, biased=True)
  angle = torch.acos((true * read).sum(-1).clamp(-1, 1))
  torch.testing.assert_close(angle, tilt.norm(dim=-1), atol=2e-3, rtol=0.05)


def test_encoder_offsets_are_largest_on_the_leg_pitch_joints(env):
  robot = env.scene["robot"]
  for name, bias in zip(robot.joint_names, robot.data.encoder_bias.T, strict=True):
    if "femur" in name or "knee" in name:  # passive: not measured
      assert (bias == 0).all(), name
      continue
    pitch = name.startswith("leg") and name.split("_")[2] in ("2", "4")
    limit = 0.05 if pitch else 0.01 if "length" in name else 0.02
    assert 0 < bias.abs().max() <= limit, name


def test_the_leg_drives_strength_is_randomized_and_in_xi(env):
  model, nominal = env.sim.model, env.sim.mj_model
  parts = batch_source(env).spec.context_parts
  xi = batch_source(env).context()
  # The legs' drives by name, in the joints' order, the same for the three factors.
  robot = env.scene["robot"]
  legs = [j for j in robot.joint_names if "leg" in j and "femur" not in j and "knee" not in j]
  drive = {a.target.split("/")[-1]: a.id for a in robot.spec.actuators}
  ids = [drive[j] for j in legs]
  others = [i for i in range(nominal.nu) if i not in ids]
  gains = (0.6 * 0.9, 1.2 * 1.1)  # the env's shared factor times the joint's
  for part, field, column, (low, high) in (
    ("kp_scale", "actuator_gainprm", 0, gains),
    ("kd_scale", "actuator_biasprm", 2, gains),
    ("effort_scale", "actuator_forcerange", 1, (0.8, 1.2)),
  ):
    default = torch.tensor(getattr(nominal, field)[:, column], device=env.device).float()
    scale = getattr(model, field)[..., column] / default
    assert (scale[:, ids] >= low - 1e-5).all() and (scale[:, ids] <= high + 1e-5).all()
    if part != "effort_scale":  # an env's joints share a factor: within +-10% of it
      ratio = scale[:, ids].amax(dim=1) / scale[:, ids].amin(dim=1)
      assert (ratio <= 1.1 / 0.9 + 1e-4).all()
    assert (scale[:, ids].std(dim=0) > 0).all()
    torch.testing.assert_close(scale[:, others], torch.ones_like(scale[:, others]))
    torch.testing.assert_close(xi[:, parts[part].columns], scale[:, ids])
  # Still position actuators: force = kp (target - q) - kd v, within symmetric limits.
  torch.testing.assert_close(model.actuator_biasprm[..., 1], -model.actuator_gainprm[..., 0])
  torch.testing.assert_close(
    model.actuator_forcerange[..., 0], -model.actuator_forcerange[..., 1]
  )


def test_the_sampler_is_checkpointed(env):
  cmd = env.command_manager.get_term("motion")
  state = {k: v.clone() for k, v in cmd.state_dict().items()}
  cmd.bin_failed_count.add_(1.0)
  cmd.load_state_dict(state)
  torch.testing.assert_close(cmd.bin_failed_count, state["bin_failed_count"])


def test_train_launches(tmp_path, monkeypatch):
  monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0" if get_test_device() == "cuda" else "")
  cfg = TrainConfig.from_task(TASK)
  cfg.env.scene.num_envs = 4
  _set_motion(cfg.env.commands["motion"])
  agent = cfg.agent
  agent.max_iterations = 1
  agent.compile, agent.warmup_steps, agent.replay_steps = False, 12, 60
  agent.algorithm = SuperMimicCfg(
    world_model=WorldModelUpdateCfg(batches=1, batch_size=16, hidden=(32,)),
    policy=PolicyUpdateCfg(
      horizon=4, num_rollouts=8, hidden_dims=(32,), encoder_dims=(32,), latent_dim=8
    ),
    critic=CriticUpdateCfg(hidden_dims=(16,)),
  )
  run_train(TASK, cfg, tmp_path)
  assert (tmp_path / "model_1.pt").exists() and (tmp_path / "model_1.onnx").exists()


def test_the_critic_is_bounded_by_the_largest_return():
  """A target critic, and values bounded by the rewards' largest return: the positive
  weights (10.5 per step) x dt 0.02 over 1 / (1 - 0.99) steps."""
  from mjlab.tasks.registry import load_rl_cfg

  critic = load_rl_cfg(TASK).algorithm.critic
  assert critic.target_update > 0.0
  assert critic.max_return == pytest.approx(10.5 * 0.02 / (1.0 - 0.99))


def test_self_collisions_match_mujoco():
  """The geometric self-collisions (``mdp/self_collision.py``) against MuJoCo: the capsule
  distances against ``mj_geomDistance`` (the knee linkage's, computed from the leg length,
  aside), and the contacts against the WBC task's contact sensor: no false contact, and
  most of the sensor's (it also sees the grippers' finger meshes, left out)."""
  import mujoco
  import numpy as np
  from mjlab.sensor import ContactMatch, ContactSensorCfg
  from mjlab.tasks.tracking.mdp import self_collision_cost as sensor_cost
  from pal_mjlab.tasks.supermimic_wbc.mdp.self_collision import (
    capsule_pair_distances,
    self_collision_capsule_pairs,
  )

  cfg = pal_kangaroo_grippers_flat_supermimic_wbc_env_cfg()
  cfg.scene.num_envs, cfg.auto_reset = 4, True
  _set_motion(cfg.commands["motion"])
  cfg.terminations = {"time_out": cfg.terminations["time_out"]}
  robot = ContactMatch(mode="subtree", pattern="base_link", entity="robot")
  cfg.scene.sensors = (
    ContactSensorCfg(
      name="self_collision", primary=robot, secondary=robot, fields=("found",),
      reduce="none", num_slots=1,
    ),
  )  # fmt: skip
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  try:
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    pairs = self_collision_capsule_pairs(model, "robot")
    linkage = [
      any(("femur" in model.geom(g).name or "knee" in model.geom(g).name) for g in p)
      for p in pairs
    ]
    rigid = ~np.array(linkage)
    torch.manual_seed(0)
    env.reset()
    sensor = geometric = both = 0
    for step in range(150):
      action = 2.0 * torch.randn(env.num_envs, env.action_manager.total_action_dim)
      env.step(action.to(env.device))
      distance = capsule_pair_distances(sim_batch(env))
      found = sensor_cost(env, "self_collision") > 0
      touching = (distance < 0).any(-1)
      sensor += found.sum().item()
      geometric += touching.sum().item()
      both += (found & touching).sum().item()
      if step % 25 == 0:
        data.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
        mujoco.mj_kinematics(model, data)
        ref = np.array([mujoco.mj_geomDistance(model, data, a, c, 1.0, None) for a, c in pairs])
        ours = distance[0].cpu().numpy()
        near = rigid & (ref < 0.5)
        np.testing.assert_allclose(ours[near], ref[near], atol=1e-3)
  finally:
    env.close()
  assert sensor > 50, "the rollout must cover self-contacts"
  assert geometric == both, "a geometric contact the sensor does not see"
  assert both >= 0.7 * sensor  # the rest: finger meshes against the thighs


def test_reset_noise_ramps_from_half_to_full(env):
  """The reset_noise curriculum: half the configured ranges at env step 0, full ones after
  ramp_steps."""
  cmd = env.command_manager.get_term("motion")
  term = env.curriculum_manager.get_term_cfg("reset_noise")
  full = term.func._velocity["x"]
  steps = env.common_step_counter
  try:
    env.common_step_counter = 0
    env.curriculum_manager.compute()
    assert cmd.cfg.velocity_range["x"] == pytest.approx((0.5 * full[0], 0.5 * full[1]))
    env.common_step_counter = term.params["ramp_steps"]
    env.curriculum_manager.compute()
    assert cmd.cfg.velocity_range["x"] == pytest.approx(full)
    assert cmd.cfg.pose_range["yaw"] == pytest.approx(term.func._pose["yaw"])
  finally:
    env.common_step_counter = steps
