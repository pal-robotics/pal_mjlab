"""Tests for the PAL Kangaroo full model and its flat environment."""

import mujoco
import numpy as np
import pal_mjlab.tasks  # noqa: F401  # Populates the task registry.
import pytest
import torch
import warp as wp
from conftest import get_test_device
from mjlab.entity import Entity
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg
from pal_mjlab.robots import (
  KANGAROO_FULL_ACTION_SCALE,
  KANGAROO_FULL_ACTUATED_JOINT_NAMES,
  KANGAROO_FULL_WAIST_ACTUATOR_HOME_POS,
  KANGAROO_FULL_WAIST_TRANSMISSION,
  get_kangaroo_full_robot_cfg,
)
from pal_mjlab.robots.pal_kangaroo_full.kangaroo_full_entity import (
  ARM_DOF,
  KANGAROO_JOINT_NAMES,
  KangarooFullEntity,
  get_simple_spec,
)
from pal_mjlab.robots.pal_kangaroo_full.transmissions.legs import (
  JOINT_NAMES,
  LegTransmissions,
)
from pal_mjlab.tasks.tracking.kangaroo_full.env_cfgs import (
  KangarooFullAction,
  KangarooFullActionCfg,
  pal_kangaroo_full_flat_tracking_env_cfg,
)


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
  return Entity(get_kangaroo_full_robot_cfg()).compile()


def test_initial_state_closes_the_leg_loops(model: mujoco.MjModel) -> None:
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
  mujoco.mj_forward(model, data)
  equality = data.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
  # 24 connects and, with them, the 14 couplings of the grippers.
  assert equality.sum() == 3 * 24 + (14 if ARM_DOF == 7 else 0)
  assert np.abs(data.efc_pos[equality]).max() < 1e-4
  assert data.ncon == 0


def _on_tendon(model: mujoco.MjModel) -> np.ndarray:
  return model.actuator_trntype == mujoco.mjtTrn.mjTRN_TENDON


def test_actuators_are_the_screws_arms_and_waist(model: mujoco.MjModel) -> None:
  on_tendon = _on_tendon(model)
  actuated = {
    (model.tendon if on_tendon[i] else model.joint)(model.actuator_trnid[i, 0]).name
    for i in range(model.nu)
  }
  assert model.nu == len(KANGAROO_JOINT_NAMES)
  assert actuated == set(KANGAROO_FULL_ACTION_SCALE)
  assert sum(name.startswith("leg_") for name in actuated) == 12
  assert all(name.endswith("_actuator") for name in actuated if "leg_" in name)
  assert set(KANGAROO_FULL_WAIST_TRANSMISSION) == {
    name for name in actuated if name.startswith("pelvis_")
  }
  # The joints the actuators move: the waist's two in place of its two actuators.
  assert len(KANGAROO_FULL_ACTUATED_JOINT_NAMES) == len(KANGAROO_JOINT_NAMES)
  assert all(model.joint(name).id >= 0 for name in KANGAROO_FULL_ACTUATED_JOINT_NAMES)
  # Position targets at the initial state hold it: the waist's are those of its
  # actuators at home, a third of a milliradian from the zero they start at.
  key = model.key("init_state")
  joints = np.flatnonzero(~on_tendon)
  targets = key.qpos[model.jnt_qposadr[model.actuator_trnid[joints, 0]]]
  np.testing.assert_allclose(key.ctrl[joints], targets)
  home = list(KANGAROO_FULL_WAIST_ACTUATOR_HOME_POS.values())
  np.testing.assert_allclose(key.ctrl[on_tendon], home, atol=1e-3)


def test_waist_is_a_differential_of_two_s_plus(model: mujoco.MjModel) -> None:
  """Each actuator of the waist is an S+ on a tendon: its rotor, its friction and
  its torque limit are the actuator's, and the two joints carry none."""
  q1, q2 = (model.joint(f"pelvis_{i}_joint") for i in (1, 2))
  reduction = 1.395348837  # Of the second joint, in the robot's transmission.
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
  rng = np.random.default_rng(0)
  for _ in range(5):
    pos = rng.uniform(-0.3, 0.3, 2)
    data.qpos[q1.qposadr[0]], data.qpos[q2.qposadr[0]] = pos
    mujoco.mj_forward(model, data)
    # ros2_control's DifferentialTransmission, with joint reductions -1 and 1.395.
    expected = [-pos[0] + reduction * pos[1], -pos[0] - reduction * pos[1]]
    lengths = [data.tendon(name).length[0] for name in KANGAROO_FULL_WAIST_TRANSMISSION]
    np.testing.assert_allclose(lengths, expected, atol=1e-9)
    # And back: the joints from the actuators.
    a1, a2 = lengths
    np.testing.assert_allclose(
      [-(a1 + a2) / 2.0, (a1 - a2) / (2.0 * reduction)], pos, atol=1e-9
    )

  s_plus = 3.3e-05 * 121**2  # Rotor inertia times the square of the gear ratio.
  for name in KANGAROO_FULL_WAIST_TRANSMISSION:
    tendon = model.tendon(name).id
    np.testing.assert_allclose(model.tendon_armature[tendon], s_plus)
    assert model.tendon_frictionloss[tendon] > 0.0
    assert np.ravel(model.tendon_damping[tendon])[0] > 0.0
  for joint in (q1, q2):
    dof = joint.dofadr[0]
    assert model.dof_armature[dof] == 0.0 and model.dof_frictionloss[dof] == 0.0
    assert model.dof_damping[dof] == 0.0 and not model.jnt_actfrclimited[joint.id]
  on_tendon = _on_tendon(model)
  np.testing.assert_allclose(model.actuator_forcerange[on_tendon], [[-50.0, 50.0]] * 2)
  # The gains of the other S+, those of the first two joints of the arms.
  arm = model.actuator("arm_left_1_joint").id
  np.testing.assert_allclose(
    model.actuator_gainprm[on_tendon, 0], model.actuator_gainprm[arm, 0]
  )
  np.testing.assert_allclose(
    model.actuator_biasprm[on_tendon, 2], model.actuator_biasprm[arm, 2]
  )
  assert all(abs(pos) < 1e-3 for pos in KANGAROO_FULL_WAIST_ACTUATOR_HOME_POS.values())


def test_joint_space_state_poses_the_simple_model(model: mujoco.MjModel) -> None:
  """The simple model, posed with the joint state the transmissions give for the
  simulated full model, has its feet and hands where the full model has them."""
  spec = get_simple_spec()
  for exclude in spec.excludes:  # They name the terrain, which is not here.
    spec.delete(exclude)
  simple = spec.compile()

  # States off the home pose: random position targets, the robot free in the air.
  rng = np.random.default_rng(0)
  data = mujoco.MjData(model)
  # The range of each actuator: its joint's, and for the waist's a part of what its
  # two joints leave it.
  lower, upper = np.full(model.nu, -0.3), np.full(model.nu, 0.3)
  joints = np.flatnonzero(~_on_tendon(model))
  lower[joints], upper[joints] = model.jnt_range[model.actuator_trnid[joints, 0]].T
  states = []
  for _ in range(10):
    mujoco.mj_resetDataKeyframe(model, data, model.key("init_state").id)
    data.qvel[:6] = rng.normal(0.0, 0.5, 6)
    target = data.ctrl + 0.4 * rng.uniform(-1.0, 1.0, model.nu) * (upper - lower)
    data.ctrl[:] = np.clip(target, lower, upper)
    for step in range(150):
      mujoco.mj_step(model, data)
      if step % 50 == 49:
        states.append((data.qpos.copy(), data.qvel.copy()))

  legs = LegTransmissions(
    lambda name: int(model.joint(name).qposadr[0]),
    lambda name: int(model.joint(name).dofadr[0]),
    len(states),
    "cpu",
  )
  qpos = np.stack([qpos for qpos, _ in states]).astype(np.float32)
  qvel = np.stack([qvel for _, qvel in states]).astype(np.float32)
  leg_pos, _ = legs.joint_state(
    wp.array(qpos, dtype=wp.float32, device="cpu"),
    wp.array(qvel, dtype=wp.float32, device="cpu"),
  )
  leg_pos = leg_pos.numpy()

  simple_data = mujoco.MjData(simple)
  for i, (full_qpos, full_qvel) in enumerate(states):
    data.qpos[:], data.qvel[:] = full_qpos, full_qvel
    mujoco.mj_kinematics(model, data)
    simple_data.qpos[:7] = full_qpos[:7]
    for name in KANGAROO_JOINT_NAMES:
      if name in JOINT_NAMES:
        pos = leg_pos[i, JOINT_NAMES.index(name)]
      else:
        pos = full_qpos[model.joint(name).qposadr[0]]
      simple_data.qpos[simple.joint(name).qposadr[0]] = pos
    mujoco.mj_kinematics(simple, simple_data)
    hand = "7_link" if ARM_DOF == 7 else "tip_link"
    for body, pos_tol in (
      (f"arm_left_{hand}", 1e-5),
      (f"arm_right_{hand}", 1e-5),
      # The linkage does not move the ankle on the straight line from the hip that
      # the simple model's leg length joint does: it leaves it by up to 2.6 mm.
      ("leg_left_5_link", 3e-3),
      ("leg_right_5_link", 3e-3),
    ):
      a, b = simple_data.body(body), data.body(body)
      assert np.linalg.norm(a.xpos - b.xpos) < pos_tol, body
      assert 1.0 - abs(float(a.xquat @ b.xquat)) < 1e-8, body


def test_env_observes_joint_space() -> None:
  cfg = load_env_cfg("Mjlab-Flat-Pal-Kangaroo-Full", play=True)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  obs, _ = env.reset()
  robot = env.scene["robot"]
  assert isinstance(robot, KangarooFullEntity)
  pos, vel = robot.joint_space_state()
  joints, actions = len(KANGAROO_JOINT_NAMES), env.action_manager.total_action_dim
  assert pos.shape == vel.shape == (2, joints) and actions == joints
  # The base's linear and angular velocity, the joint state and the last action.
  actor = obs["actor"]
  assert isinstance(actor, torch.Tensor)
  assert actor.shape == (2, 3 + 3 + 2 * joints + actions)
  torch.testing.assert_close(pos, robot.default_joint_space_pos, atol=1e-5, rtol=0.0)
  # The leg length at home, in metres: the legs are in joint space, not in screws.
  length = pos[0, KANGAROO_JOINT_NAMES.index("leg_left_length_joint")]
  assert 0.55 < float(length) < 0.65
  env.close()


def test_env_commands_the_waist_in_actuator_space() -> None:
  """The first two actions are the position targets of the waist's actuators:
  together they turn its first joint, against each other its second."""
  cfg = load_env_cfg("Mjlab-Flat-Pal-Kangaroo-Full", play=True)
  cfg.scene.num_envs = 2
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  env.reset()
  term = env.action_manager.get_term("joint_pos")
  assert isinstance(term, KangarooFullAction)
  waist = list(KANGAROO_FULL_WAIST_TRANSMISSION)
  assert term.target_names[:2] == waist
  assert term.action_dim == len(KANGAROO_JOINT_NAMES)
  assert term.target_names[2:] == [
    name
    for name in env.scene["robot"].joint_names
    if name in KANGAROO_FULL_ACTION_SCALE
  ]
  scale, offset = term.scale, term.offset
  assert isinstance(scale, torch.Tensor) and isinstance(offset, torch.Tensor)
  home = torch.tensor(
    [KANGAROO_FULL_WAIST_ACTUATOR_HOME_POS[name] for name in waist], device=env.device
  )
  torch.testing.assert_close(offset[0, :2], home)
  expected = torch.tensor(
    [KANGAROO_FULL_ACTION_SCALE[name] for name in term.target_names], device=env.device
  )
  torch.testing.assert_close(scale[0], expected)

  # A tenth of a radian on each actuator: the same way in the first env, opposite
  # ways in the second.
  target = 0.1
  action = torch.zeros_like(env.action_manager.action)
  action[0, :2] = target / scale[0, :2]
  action[1, :2] = target / scale[1, :2] * torch.tensor([1.0, -1.0], device=env.device)
  for _ in range(50):
    env.step(action)
  robot = env.scene["robot"]
  assert isinstance(robot, KangarooFullEntity)
  pos = robot.joint_space_state()[0]
  first, second = (KANGAROO_JOINT_NAMES.index(f"pelvis_{i}_joint") for i in (1, 2))
  ratio = KANGAROO_FULL_WAIST_TRANSMISSION[waist[0]]["pelvis_2_joint"]
  reached = pos[:, [first, second]].cpu()
  # Friction and the weight of the torso leave the joints short of the targets.
  torch.testing.assert_close(
    reached,
    torch.tensor([[-target, 0.0], [0.0, target / ratio]]),
    atol=0.02,
    rtol=0.0,
  )
  env.close()


def test_target_ramp_reaches_each_target_in_a_policy_step(monkeypatch) -> None:
  """With the ramp the actuators get a straight line to each target of the policy,
  from where they are after a reset, and the target itself at the end of the step."""
  cfg = load_env_cfg("Mjlab-Flat-Pal-Kangaroo-Full", play=True)
  cfg.scene.num_envs = 2
  action_cfg = cfg.actions["joint_pos"]
  assert isinstance(action_cfg, KangarooFullActionCfg)
  action_cfg.target_ramp = True
  env = ManagerBasedRlEnv(cfg=cfg, device=get_test_device())
  env.reset()
  term = env.action_manager.get_term("joint_pos")
  assert isinstance(term, KangarooFullAction)
  references = []
  apply_actions = term.apply_actions

  def recording_apply_actions() -> None:
    apply_actions()
    references.append(term._reference.clone())

  monkeypatch.setattr(term, "apply_actions", recording_apply_actions)
  robot = env.scene["robot"]
  start = torch.cat(
    [
      robot.data.tendon_len[:, term._tendon_ids],
      robot.data.joint_pos[:, term._joint_ids],
    ],
    dim=1,
  )
  # Before the first action the ramp starts where the actuators are.
  torch.testing.assert_close(
    term.ramp_start_action * term.scale + term.offset, start, atol=1e-5, rtol=0.0
  )
  action = torch.ones_like(env.action_manager.action)
  env.step(action)
  target = term._processed_actions
  torch.testing.assert_close(term.ramp_start_action, action, atol=1e-4, rtol=0.0)
  assert len(references) == cfg.decimation
  for step, reference in enumerate(references, start=1):
    expected = start + (target - start) * step / cfg.decimation
    torch.testing.assert_close(reference, expected, atol=1e-5, rtol=0.0)
  # The next target: from the last one, which the reference is on.
  references.clear()
  env.step(-action)
  halfway = target + (term._processed_actions - target) * 0.5
  torch.testing.assert_close(references[4], halfway, atol=1e-5, rtol=0.0)
  env.close()


def test_tracking_cfg_puts_the_full_model_in_the_simple_one() -> None:
  """The tracking configuration keeps the simple model's tracked bodies, with the
  full model's action, joint state and sim settings."""
  cfg = pal_kangaroo_full_flat_tracking_env_cfg()
  action_cfg = cfg.actions["joint_pos"]
  assert isinstance(action_cfg, KangarooFullActionCfg)
  assert action_cfg.scale == KANGAROO_FULL_ACTION_SCALE
  assert not action_cfg.target_ramp
  simple = get_simple_spec()
  motion_cfg = cfg.commands["motion"]
  assert all(simple.body(name) is not None for name in motion_cfg.body_names)
  assert cfg.rewards["joint_limit"].params["asset_cfg"].joint_names == (
    KANGAROO_FULL_ACTUATED_JOINT_NAMES
  )
  assert not any(name.startswith("convex_hull") for name in cfg.rewards)
  assert "encoder_bias" not in cfg.events and "nan" in cfg.terminations
  assert cfg.sim.mujoco.timestep * cfg.decimation == pytest.approx(0.02)
