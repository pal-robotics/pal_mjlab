"""The scene of the packing task: what is drawn, where things start, and that they stay."""

import subprocess
import sys

import mujoco
import numpy as np
import pytest
import torch
from conftest import get_test_device
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import (
  _DERIVED_FIELDS,
  _EXPANDED_WITH,
  recompute_groups,
)
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply,
  quat_apply_inverse,
  yaw_quat,
)
from mujoco_warp import SetConstGroup
from packing_env import (
  build_at_the_table,
  draw_again,
  layout_at_the_table,
  make_packing_env,
  packing_env_cfg,
)
from pal_mjlab.photoreal.camera_mount import TORSO_D435I
from pal_mjlab.tasks.manipulation.eurobox.shape import LENGTH, WIDTH
from pal_mjlab.tasks.manipulation.eurobox.spec import eurobox_weight
from pal_mjlab.tasks.manipulation.mdp.actions import UpperBodyActionCfg
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing.scene import (
  arm_force,
  crate_height,
  crate_pose,
  packing_scene_cfg,
)
from pal_mjlab.tasks.manipulation.scenarios.places import places
from pal_mjlab.tasks.manipulation.scenarios.scene import arrange
from pal_mjlab.tasks.manipulation.scenarios.table import Table, TableRanges
from pal_mjlab.tasks.manipulation.scenarios.table.scene import (
  CRATE_ENTITIES,
  CRATES,
)
from test_eurobox import unpainted

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)

RANGES = TableRanges()
HEIGHTS = (0.12, 0.17, 0.24, 0.32)
OWN = 2
"""Oscar's crate among them, 240 mm high."""


@pytest.fixture(scope="module")
def env():
  env = make_packing_env(64)
  env.reset(seed=0)
  yield env
  env.close()


def _place(env, name: str) -> torch.Tensor:
  """(n, 7) from the robot's origin, as written, without waiting for the kinematics."""
  pose = env.sim.data.qpos[:, env.scene[name].indexing.free_joint_q_adr].clone()
  pose[:, :3] -= env.scene.env_origins
  return pose


def _crate_place(env) -> torch.Tensor:
  poses = torch.stack([_place(env, name) for name in CRATE_ENTITIES], 1)
  return poses[torch.arange(env.num_envs), places(env).layouts["table"]["crate"]]


def _from_table(env, points: torch.Tensor) -> torch.Tensor:
  """(n, p, 2) points from the robot's origin, now from the middle of the table's near edge:
  metres in from it, and to the left."""
  ids, data = env.scene["table"].indexing.mocap_id, env.sim.data
  pos = data.mocap_pos[:, ids].reshape(-1, 3) - env.scene.env_origins
  quat = data.mocap_quat[:, ids].reshape(-1, 1, 4).expand(-1, points.shape[1], 4)
  way = torch.nn.functional.pad(points - pos[:, None, :2], (0, 1))
  return quat_apply_inverse(quat, way)[..., :2]


def _table(env) -> tuple[torch.Tensor, ...]:
  """Its height, depth and width, how far its near edge is from the robot, how far its middle
  is to the left of it, and its turn in degrees, from the model."""
  model, top = env.sim.model, env.scene["table"].indexing.geom_ids[0]
  middle, half = model.geom_pos[:, top], model.geom_size[:, top]
  assert torch.allclose(middle[:, 0], half[:, 0]), "it does not begin at its near edge"
  origin, ahead = _from_table(
    env,
    torch.tensor([[0.0, 0.0], [1.0, 0.0]], device=env.device).repeat(len(half), 1, 1),
  ).unbind(1)
  x, y = (ahead - origin).unbind(1)
  sizes = middle[:, 2] + half[:, 2], 2 * half[:, 0], 2 * half[:, 1]
  return *sizes, -origin[:, 0], -origin[:, 1], -torch.rad2deg(torch.atan2(y, x))


def _outline(pose: torch.Tensor, half: torch.Tensor, number: int) -> torch.Tensor:
  """(n, 4 * number, 2) points along the sides of a rectangle that lies at `pose`."""
  along = torch.linspace(-1, 1, number, device=pose.device)
  one = torch.ones_like(along)
  sides = [(along, one), (along, -one), (one, along), (-one, along)]
  unit = torch.cat([torch.stack(side, 1) for side in sides])
  points = torch.cat([unit * half[:, None], 0 * (unit * half[:, None])[..., :1]], 2)
  quat = pose[:, None, 3:].expand(-1, points.shape[1], 4)
  return (quat_apply(quat, points) + pose[:, None, :3])[..., :2]


def _box_half(env) -> torch.Tensor:
  return env.sim.model.geom_size[:, env.scene["box"].indexing.geom_ids[0]]


def test_what_is_drawn_stays_in_its_range(env) -> None:
  everyone = torch.arange(env.num_envs, device=env.device)
  model, qpos = env.sim.model, env.sim.data.qpos
  weights = torch.tensor([eurobox_weight(h) for h in HEIGHTS], device=env.device)
  heights = torch.tensor(HEIGHTS, device=env.device)
  crates = [env.scene[name] for name in CRATE_ENTITIES]
  bodies = torch.cat([crate.indexing.body_ids for crate in crates])
  floors = [c.indexing.geom_ids[c.find_geoms("floor_collision")[0][0]] for c in crates]
  floors, box = torch.stack(floors), env.scene["box"].indexing
  names = ("table_height", "table_depth", "table_width", "table_edge", "table_aside")
  names += ("table_turn", "box_long", "box_short", "box_short", "box_mass")
  names += ("crate_weight", "crate_friction", "box_ahead", "box_aside", "rim")

  rows, own = [], []
  for _ in range(2000):
    draw_again(env, RANGES)
    layout = places(env).layouts["table"]
    used = layout["crate"]
    table, sides = torch.stack(_table(env), 1), 2 * _box_half(env)
    # From the robot, but along the sides of the table.
    place = qpos[:, box.free_joint_q_adr[:2]] - env.scene.env_origins[:, :2]
    place = _from_table(env, place[:, None])[:, 0] + table[:, 3:5]
    mass = model.body_mass[:, box.body_ids]
    crate = torch.stack(
      [
        model.body_mass[everyone, bodies[used]] / weights[used],
        model.geom_friction[everyone, floors[used], 0],
      ],
      1,
    )
    rim = table[:, :1] + heights[used, None]
    kept = torch.cat([layout["table_height"][:, None], 2 * layout["box_half"]], 1)
    rows.append(torch.cat([table, sides, mass, crate, place, rim, kept], 1))
    own.append(used == OWN)
  rows = torch.cat(rows)

  values, kept = rows[:, : len(names)], rows[:, len(names) :]
  assert torch.equal(kept, values[:, [0, 6, 7, 8]]), "the layout is not what was built"
  assert values[:, -1].max() <= RANGES.highest_rim + 1e-5
  for name, value in zip(names[:-1], values.unbind(1), strict=False):
    first, last = getattr(RANGES, name)
    if name == "box_ahead":  # The table's edge comes first.
      first = RANGES.table_edge[0] + 0.02 + RANGES.box_short[0] / 2
    margin = 0.05 * (last - first)
    assert first - 1e-5 <= value.min() < first + margin, name
    assert last - margin < value.max() <= last + 1e-5, name
  assert 0.45 < torch.cat(own).float().mean() < 0.55


def test_one_crate_is_on_the_table_and_the_others_are_far_away(env) -> None:
  env.reset()
  used = places(env).layouts["table"]["crate"]
  for number, name in enumerate(CRATE_ENTITIES):
    place = _place(env, name)
    away = place[:, :2].norm(dim=1)
    assert (away[used == number] < 1.2).all()
    assert (away[used != number] > 25).all()
  assert len(used.unique()) == len(CRATES)
  pose = crate_pose(env)
  here = _crate_place(env)
  assert torch.allclose(pose[:, :3] - env.scene.env_origins, here[:, :3], atol=1e-5)
  assert torch.allclose(here[:, 2], _table(env)[0], atol=1e-3)
  assert torch.allclose(crate_height(env), torch.tensor(HEIGHTS).to(used.device)[used])


def test_box_starts_beside_the_crate(env) -> None:
  crate_half = torch.tensor([[LENGTH / 2, WIDTH / 2]], device=env.device)
  for _ in range(100):
    draw_again(env, RANGES)
    height, depth, width, *_ = _table(env)
    box, half = _place(env, "box"), _box_half(env)
    crate = _crate_place(env)
    around_box = _outline(box, half[:, :2], 21)
    around_crate = _outline(crate, crate_half.expand(env.num_envs, 2), 121)
    # Points along the crate are 5 mm apart.
    assert torch.cdist(around_box, around_crate).amin((1, 2)).min() > 0.05 - 1e-4
    aside = quat_apply(
      yaw_quat(crate[:, 3:]) * box.new_tensor([1, -1, -1, -1]),
      box[:, :3] - crate[:, :3],
    )
    assert (aside[:, :2].abs() > crate_half).any(1).all(), "a box is in the crate"
    for around, free in ((around_box, 0.02), (around_crate, -0.04)):
      inwards, left = _from_table(env, around).unbind(-1)
      assert inwards.min() > free - 1e-4
      assert (depth[:, None] - inwards).min() > free - 1e-4
      assert ((width / 2)[:, None] - left.abs()).min() > free - 1e-4
    assert torch.allclose(box[:, 2], height + half[:, 2], atol=2e-3)


def test_box_can_be_grasped(env) -> None:
  """In a posture that the action allows, the real camera has it in its picture."""
  env.reset()
  robot = env.scene["robot"]
  box = env.scene["box"].data.root_link_pos_w.clone()
  place = box - env.scene.env_origins
  assert (place[:, 0] > 0.1).all() and (place[:, :2].norm(dim=1) < 1.0).all()

  waist = robot.find_joints("pelvis_2_joint")[0]
  torso = robot.find_bodies(TORSO_D435I.body.split("/")[1])[0][0]
  limit = robot.data.soft_joint_pos_limits[0, waist[0], 1].item()
  low, high = UpperBodyActionCfg().heights
  root, joints = robot.data.root_link_pose_w.clone(), robot.data.joint_pos.clone()
  mount = matrix_from_quat(torch.tensor(TORSO_D435I.quat, device=env.device))
  pos = torch.tensor(TORSO_D435I.pos, device=env.device)
  half = torch.tan(torch.deg2rad(torch.tensor(TORSO_D435I.fovy / 2))).item()
  wide = half * TORSO_D435I.width / TORSO_D435I.height
  seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  for height in torch.linspace(low, high, 8).tolist():
    for turn in torch.linspace(-limit, limit, 19).tolist():
      root[:, 2], joints[:, waist] = height, turn
      robot.write_root_link_pose_to_sim(root)
      robot.write_joint_state_to_sim(joints, 0 * joints)
      env.sim.forward()
      body = matrix_from_quat(robot.data.body_link_quat_w[:, torso])
      eye = robot.data.body_link_pos_w[:, torso] + body @ pos
      x, y, z = torch.einsum("nji,nj->ni", body @ mount, box - eye).unbind(1)
      seen |= (z < 0) & (x.abs() < -z * wide) & (y.abs() < -z * half)
  assert seen.all()


def test_reset_leaves_the_others_alone() -> None:
  env = make_packing_env(4)
  env.reset(seed=1)
  model, data = env.sim.model, env.sim.data
  fields = ("geom_size", "geom_pos", "geom_friction", "body_mass", "body_inertia")
  fields += ("body_gravcomp", "body_subtreemass", "body_invweight0", "geom_rbound")

  def state() -> dict[str, torch.Tensor]:
    now = {name: getattr(model, name).clone() for name in fields}
    now |= {name: getattr(data, name).clone() for name in ("qpos", "qvel", "mocap_pos")}
    return now | layout_at_the_table(env)

  before = state()
  env.reset(env_ids=torch.tensor([0, 2], device=env.device))
  after = state()

  for name, value in after.items():
    assert torch.equal(value[[1, 3]], before[name][[1, 3]]), name
  for name in ("qpos", "geom_size", "body_mass"):
    changed = (after[name] != before[name]).flatten(1).any(1)
    assert changed.tolist() == [True, False, True, False], name
  env.close()


def test_nothing_moves_by_itself(env) -> None:
  env.reset()
  start = {name: _place(env, name) for name in ("box", *CRATE_ENTITIES)}
  action = torch.zeros((env.num_envs, env.action_manager.total_action_dim))
  most = torch.zeros(env.num_envs, device=env.device)
  for _ in range(100):
    env.step(action)
    most = torch.maximum(most, arm_force(env).amax(1))
    assert not env.scene["box_in_hand"].data.found.any()

  for name, place in start.items():
    moved = (_place(env, name)[:, :3] - place[:, :3]).norm(dim=1)
    assert moved.max() < 2e-3, name
  assert most.max() == 0, "an arm touches the table or the crate"
  assert env.scene["robot"].data.projected_gravity_b[:, 2].max() < -0.99


def test_a_layout_can_be_built_again_for_another_robot(env) -> None:
  env.reset()
  layout = layout_at_the_table(env)
  box, crate, table = _place(env, "box"), _crate_place(env), _table(env)
  others = torch.arange(env.num_envs, device=env.device).roll(1)

  build_at_the_table(env, others, layout, box, crate)

  for name, value in layout.items():
    assert torch.equal(places(env).layouts["table"][name][others], value), name
  assert torch.allclose(_place(env, "box")[others], box, atol=1e-5)
  assert torch.allclose(_crate_place(env)[others], crate, atol=1e-5)
  for now, before in zip(_table(env), table, strict=True):
    assert torch.allclose(now[others], before, atol=1e-3)
  parked = torch.stack([_place(env, name)[:, 0] for name in CRATE_ENTITIES], 1) < -25
  assert (parked.sum(1) == len(CRATES) - 1).all()


def test_every_constant_is_as_mujoco_works_it_out(env) -> None:
  """`build` sees to them itself, also when no event manager recomputes any after it."""
  derived = [*_DERIVED_FIELDS.values(), *_EXPANDED_WITH.values()]
  names = {name for group in derived for name in group}
  # Only a light that follows a centre of mass reads this one, and there is none.
  follows = (
    mujoco.mjtCamLight.mjCAMLIGHT_TRACKCOM,
    mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODYCOM,
  )
  assert not np.isin(env.sim.mj_model.light_mode, [int(mode) for mode in follows]).any()
  names.discard("light_poscom0")
  model = env.sim.model
  draw_again(env, RANGES)
  built = {name: getattr(model, name).clone() for name in names}

  env.sim.recompute_constants(SetConstGroup.ALL)

  wrong = [
    name
    for name, value in built.items()
    if not torch.allclose(value, getattr(model, name).clone(), rtol=1e-4, atol=1e-6)
  ]
  assert not wrong


def test_a_dropped_box_falls_straight_down(env) -> None:
  """Wherever the robot is: they stand up to 7 m from the origin of the world."""
  env.reset()
  everyone = torch.arange(env.num_envs, device=env.device)
  draw_again(env, RANGES)  # other masses than at the reset
  assert env.scene.env_origins[:, :2].norm(dim=1).max() > 5
  layout = layout_at_the_table(env)
  box, crate = _place(env, "box"), _crate_place(env)
  box[:, :3] = box.new_tensor([-1.0, 0.0, 2.0])  # behind the robot
  build_at_the_table(env, everyone, layout, box, crate)
  spin = torch.zeros((env.num_envs, 6), device=env.device)
  spin[:, 5] = 3.0
  env.scene["box"].write_root_link_velocity_to_sim(spin)

  action = torch.zeros((env.num_envs, env.action_manager.total_action_dim))
  for _ in range(10):
    env.step(action)
  env.sim.forward()

  moved = _place(env, "box")[:, :3] - box[:, :3]
  speed = env.scene["box"].data.root_link_vel_w
  falling = spin + spin.new_tensor([0, 0, -9.81 * 0.2, 0, 0, 0])
  assert moved[:, :2].abs().max() < 1e-4
  assert (speed - falling).abs().max() < 5e-3


def test_a_reset_does_not_recompute_everything(env) -> None:
  groups = recompute_groups(arrange.model_fields, env.sim.mj_model)
  assert groups == SetConstGroup.FIXED


def test_without_masses_of_its_own_it_says_so() -> None:
  cfg = packing_env_cfg(2)
  del cfg.events["scenarios"]
  with unpainted():
    env = ManagerBasedRlEnv(cfg, get_test_device())
  with pytest.raises(RuntimeError, match="share_out"):
    env.reset()
  env.close()


def test_contacts_tell_the_hands_apart(env) -> None:
  env.reset()
  robot, layout = env.scene["robot"], places(env).layouts["table"]
  layout = {name: value.clone() for name, value in layout.items()}
  everyone = torch.arange(env.num_envs, device=env.device)
  tips = ["gripper_left_fingertip_left_link", "gripper_right_fingertip_left_link"]
  tips = robot.find_bodies(tips, preserve_order=True)[0]
  tips = robot.data.body_link_pos_w[:, tips] - env.scene.env_origins[:, None]
  box, crate = _place(env, "box"), _crate_place(env)
  box[:, :3], crate[:, :3] = tips.unbind(1)

  build_at_the_table(env, everyone, layout, box, crate)
  env.sim.forward()
  env.scene.update(0.0)

  touches = env.scene["box_in_hand"].data.found > 0
  force = arm_force(env)
  assert touches[:, 0].all() and not touches[:, 1].any()
  assert (force[:, 1] > 1).all() and (force[:, 0] == 0).all()


def test_a_range_without_width_fixes_its_value(env) -> None:
  fixed = TableRanges(
    table_height=(0.75, 0.75),
    table_edge=(0.3, 0.3),
    table_aside=(0.05, 0.05),
    table_turn=(10.0, 10.0),
    box_long=(0.1, 0.1),
    box_mass=(0.2, 0.2),
    box_ahead=(0.45, 0.45),
    crate_turn=(90.0, 90.0),
    own_crate_share=1.0,
  )
  draw_again(env, fixed)

  height, _, _, *stands = _table(env)
  assert torch.allclose(height, torch.full_like(height, 0.75))
  for value, wanted in zip(stands, (0.3, 0.05, 10.0), strict=True):
    assert torch.allclose(value, torch.full_like(value, wanted), atol=1e-3)
  assert torch.allclose(2 * _box_half(env)[:, 0], torch.full_like(height, 0.1))
  inwards = _from_table(env, _place(env, "box")[:, None, :2])[:, 0, 0]
  assert torch.allclose(inwards, torch.full_like(height, 0.45 - 0.3), atol=1e-4)
  assert (places(env).layouts["table"]["crate"] == OWN).all()
  half_turn = torch.deg2rad(torch.full_like(height, (90.0 + 10.0) / 2))
  assert torch.allclose(_crate_place(env)[:, 3], half_turn.cos())


def test_the_scene_has_the_entities_of_the_plan() -> None:
  scene = packing_scene_cfg(1, [Table()])
  assert set(scene.entities) == {"robot", "table", "box", *CRATE_ENTITIES}
  assert CRATE_ENTITIES == ("crate_120", "crate_170", "crate_240", "crate_320")


def test_it_needs_no_ray_tracer() -> None:
  code = (
    "import mjlab, sys, pal_mjlab.tasks.manipulation.packing.scene;"
    "assert not [name for name in sys.modules if 'raywarp' in name]"
  )
  subprocess.run([sys.executable, "-c", code], check=True)
