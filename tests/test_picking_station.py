"""The picking station as a scenario of the packing skill: where things are, that they stay
there, and that its conveyors can move them."""

import math

import mujoco
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import (
  matrix_from_quat,
  quat_apply_inverse,
  quat_box_minus,
)
from pal_mjlab.tasks.manipulation.eurobox.shape import FLOOR, INNER_LENGTH, INNER_WIDTH
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.packing.env_cfg import packing_env_cfg
from pal_mjlab.tasks.manipulation.packing.progress import (
  box_lost,
  crate_lost,
  done,
  inside,
)
from pal_mjlab.tasks.manipulation.packing.scene import crate_pose
from pal_mjlab.tasks.manipulation.packing.starts import StartStates, start_at
from pal_mjlab.tasks.manipulation.scenarios import LIBRARY
from pal_mjlab.tasks.manipulation.scenarios.picking_station import (
  PickingStation,
  StationRanges,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.conveyor import send
from pal_mjlab.tasks.manipulation.scenarios.places import facts, places
from pal_mjlab.tasks.manipulation.scenarios.scene import build, put
from pal_mjlab.tasks.manipulation.scenarios.table import Table
from test_eurobox import unpainted

pytestmark = pytest.mark.skipif(
  not STORED_CONTROLLERS.is_dir(), reason="needs pal_kangaroo_policies"
)
ROBOTS = 12


def _make_env(scenario: PickingStation, robots: int) -> ManagerBasedRlEnv:
  """Episodes without an end: a box that is done would start another one after a second."""
  cfg = packing_env_cfg([scenario], robots)
  cfg.episode_length_s = 1000.0
  for ending in cfg.terminations.values():
    ending.func, ending.params = _never, {}
  with unpainted():
    return ManagerBasedRlEnv(cfg, "cpu")


def _never(env: ManagerBasedRlEnv) -> torch.Tensor:
  return torch.zeros(env.num_envs, dtype=torch.bool)


@pytest.fixture(scope="module")
def env():
  env = _make_env(PickingStation(), ROBOTS)
  yield env
  env.close()


@pytest.fixture(scope="module")
def full():
  """With six boxes in the tilted crate, on a floor that they do not slide on."""
  rough = StationRanges(crate_friction=(0.5, 0.5))
  env = _make_env(PickingStation(rough, more_boxes=5), 4)
  yield env
  env.close()


def _wait(env, steps: int) -> None:
  still = torch.zeros((env.num_envs, 18))
  still[:, -2:] = 1  # open hands
  for _ in range(steps):
    env.step(still)


def _place(env, name: str) -> torch.Tensor:
  """(n, 7) from the robot's origin, as the simulation has it now."""
  entity, data = env.scene[name], env.sim.data
  if entity.is_mocap:
    number = entity.indexing.mocap_id
    pose = torch.cat([data.mocap_pos[:, number], data.mocap_quat[:, number]], -1)
    pose = pose.view(env.num_envs, 7).clone()
  else:
    pose = data.qpos[:, entity.indexing.free_joint_q_adr].clone()
  pose[:, :3] -= env.scene.env_origins
  return pose


def _in(env, crate: str, box: str) -> tuple[torch.Tensor, torch.Tensor]:
  """The place of a box in the axes of a crate, and the third column of its turn there."""
  a, b = _place(env, crate), _place(env, box)
  up = matrix_from_quat(b[:, 3:])[:, :, 2]
  local = quat_apply_inverse(a[:, 3:], b[:, :3] - a[:, :3])
  return local, quat_apply_inverse(a[:, 3:], up)


def _layout(env) -> dict[str, torch.Tensor]:
  return places(env).layouts["picking_station"]


@pytest.mark.parametrize("height", [0.24, 0.12])
def test_the_label_is_on_the_wall_of_the_tilted_crate(height: float) -> None:
  spec = PickingStation(crate_height=height).entities()["station_full"].spec_fn()
  model = spec.compile()
  label = model.geom("label").id
  start = model.mesh_vertadr[model.geom_dataid[label]]
  count = model.mesh_vertnum[model.geom_dataid[label]]
  points = model.mesh_vert[start : start + count].astype(float).copy()
  for i, point in enumerate(points):
    mujoco.mju_rotVecQuat(points[i], point, model.geom_quat[label])
  up = points[:, 2] + model.geom_pos[label, 2]
  assert 0 < up.min() and up.max() < height - 0.02


def test_feet_sink_into_the_foam_as_far_as_it_is_soft() -> None:
  """And robots at the table stand on the hard floor that they always had."""
  soft = StationRanges(sink=(0.006, 0.006))
  cfg = packing_env_cfg([Table(), PickingStation(soft)], 4)
  with unpainted():
    env = ManagerBasedRlEnv(cfg, "cpu")
  env.reset(seed=0)
  robot, model = env.scene["robot"], env.sim.model
  ids, names = robot.find_geoms(".*_foot.*_collision")
  feet = robot.indexing.geom_ids[ids]
  table = places(env).which == 0
  usual = env.sim.get_default_field("geom_solref")[feet]
  assert torch.equal(model.geom_solref[table][:, feet], usual.expand(2, -1, -1))
  low = []
  _wait(env, 50)
  for _ in range(25):
    _wait(env, 1)
    low.append(env.sim.data.geom_xpos[:, feet, 2] - model.geom_size[:, feet, 0])
  deep = -torch.stack(low).mean((0, 2))
  # Half of Kangaroo, on 12 springs that give way by 6 mm under 40 kg.
  mass = env.sim.get_default_field("body_mass")[robot.indexing.body_ids].sum()
  assert deep[~table].tolist() == pytest.approx(
    [0.006 * float(mass) / 80] * 2, abs=1e-3
  )
  assert deep[table].max() < deep[~table].min() / 2
  env.close()


def test_the_crates_are_where_they_were_measured(env) -> None:
  env.reset(seed=0)
  station, layout = _place(env, "station"), _layout(env)
  assert set(layout["side"].tolist()) == {1.0, -1.0}

  def measured(name: str) -> torch.Tensor:
    return quat_apply_inverse(station[:, 3:], _place(env, name)[:, :3] - station[:, :3])

  one, side = torch.ones(ROBOTS), layout["side"]
  tilted = torch.stack([0.714 * one, 0.354 * side, 1.346 * one], 1)
  assert (measured("station_full") - tilted).abs().max() < 0.006  # known to 15 mm
  below = torch.stack([0.42 * one, 0.25 * side, 0.923 * one], 1)
  assert (measured("station_goal") - below).abs().max() < 0.002
  up = matrix_from_quat(_place(env, "station_full")[:, 3:])[:, 2, 2]
  assert torch.rad2deg(up.acos()).numpy() == pytest.approx(16.9, abs=0.5)
  # The opening that it stands at is right in front of the robot.
  goal = _place(env, "station_goal")
  assert goal[:, 1].abs().max() < 0.04 + 0.7 * math.sin(math.radians(4)) + 1e-3


def test_boxes_lie_still_on_the_tilted_floor(env) -> None:
  for seed in range(3):
    env.reset(seed=seed)
    before = _place(env, "box")[:, :3]
    assert (_in(env, "station_full", "box")[1][:, 2] > 0.999).all(), "it lies flat"
    _wait(env, 75)
    moved = (_place(env, "box")[:, :3] - before).norm(dim=1)
    assert moved.max() < 0.003, moved


def _touching(env) -> set[tuple[str, ...]]:
  """Which entities touch each other now."""
  model = env.sim.mj_model
  body = [model.body(model.geom_bodyid[g]).name for g in range(model.ngeom)]
  contacts = env.sim.data.contact.geom[: int(env.sim.data.nacon[0])]
  return {
    tuple(sorted(body[g].split("/")[0] for g in pair)) for pair in contacts.tolist()
  }


def test_nothing_touches_the_robot_at_first(env) -> None:
  env.reset(seed=1)
  _wait(env, 60)
  # Only the feet on the ground, and the box in its crate.
  assert _touching(env) == {("robot", "terrain"), ("box", "station_full")}


HEIGHTS = (0.20, 0.30, 0.40, 0.50)


@pytest.fixture(scope="module")
def heights():
  """Two robots on a mat at each of the heights, all in one simulation: as near to the counter
  as they get, and turned as far as they are, to the left and to the right."""
  scenario = PickingStation()
  env = _make_env(scenario, 2 * len(HEIGHTS))
  env.reset(seed=4)
  draws = []
  for height in HEIGHTS:
    for turn in (-4.0, 4.0):
      closest = StationRanges(
        platform=(height, height), ahead=(0.0, 0.0), turn=(turn, turn)
      )
      draws.append(scenario.draw(env, 1, closest))
  layout, poses = (
    {name: torch.cat([one[part][name] for one in draws]) for name in draws[0][part]}
    for part in (0, 1)
  )
  build(env, torch.arange(len(draws)), layout, poses)
  env.sim.forward()
  yield env
  env.close()


def _spans(env, pattern: str) -> tuple[torch.Tensor, torch.Tensor]:
  """The lowest and the highest point of what is seen of these geoms, (n,), from the ground."""
  station, model = env.scene["station"], env.sim.mj_model
  low, high = [], []
  for geom in station.indexing.geom_ids[station.find_geoms(pattern)[0]].tolist():
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
      mesh = model.geom_dataid[geom]
      start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
      points = torch.tensor(model.mesh_vert[start : start + count])
      points = points.expand(env.num_envs, -1, -1)
    else:
      signs = torch.cartesian_prod(*3 * [torch.tensor([-1.0, 1.0])])
      points = signs * env.sim.model.geom_size[:, geom][:, None]
    turn = matrix_from_quat(env.sim.data.geom_xquat[:, geom])
    up = (points @ turn.mT)[..., 2] + env.sim.data.geom_xpos[:, geom, 2:]
    low.append(up.min(1).values)
    high.append(up.max(1).values)
  return torch.stack(low).min(0).values, torch.stack(high).max(0).values


def test_the_mat_is_under_every_robots_feet_at_its_height(heights) -> None:
  height = _layout(heights)["platform"]
  assert height.tolist() == pytest.approx([h for h in HEIGHTS for _ in range(2)])
  mat_low, mat_high = _spans(heights, "platform_inner_platform")
  assert mat_high.abs().max() < 2e-3, "the robot's ground is where the mat is seen"
  _, outer = _spans(heights, "platform_outer_platform")
  assert torch.allclose(outer, 0.202 - height, atol=2e-3), "the outer part stays"
  lift_low, lift_high = _spans(heights, "platform_lift")
  assert (lift_high > mat_low).all() and (lift_high < mat_high).all(), "no gap above it"
  assert (lift_low < outer).all() and (lift_low > -height).all(), "nor below"


def test_robots_stand_on_the_mat_at_every_height(heights) -> None:
  """For 5 s, near the counter and turned, and only their feet touch anything."""
  robot = heights.scene["robot"].data
  _wait(heights, 60)
  pairs = _touching(heights)
  _wait(heights, 190)
  pairs |= _touching(heights)
  assert pairs == {("robot", "terrain"), ("box", "station_full")}
  assert (robot.root_link_pos_w[:, 2] > 0.85).all()
  assert (robot.projected_gravity_b[:, 2] < -0.98).all()


def test_the_mat_has_limits(env) -> None:
  with pytest.raises(ValueError, match="0.19 to 0.54"):
    PickingStation().draw(env, 1, StationRanges(platform=(0.3, 0.6)))


def test_a_box_below_the_opening_is_done(env) -> None:
  env.reset(seed=2)
  assert not inside(env).any()
  everyone = torch.arange(ROBOTS)
  place = _place(env, "station_goal")
  place[:, 2] += FLOOR + facts(env)["box_half"][:, 2]
  put(env, everyone, "box", place)
  env.sim.forward()
  assert inside(env).all() and done(env).all()
  assert not box_lost(env).any() and not crate_lost(env).any()
  place[:, 0] -= 0.8  # on the platform, between the robot and the station
  place[:, 2] = 0.05
  put(env, everyone, "box", place)
  env.sim.forward()
  assert box_lost(env).all()


def test_no_neighbour_stands_outside_the_station(env) -> None:
  env.reset(seed=3)
  beside = env.scene["station_neighbours"]
  geoms = [n for n, name in enumerate(beside.geom_names) if "collision" not in name]
  env.sim.forward()
  seen = env.sim.data.geom_xpos[:, beside.indexing.geom_ids[geoms]]
  station = _place(env, "station")
  way = seen - (station[:, :3] + env.scene.env_origins)[:, None]
  turn = station[:, None, 3:].expand(-1, len(geoms), 4)
  along = quat_apply_inverse(turn, way)[..., 1].sort(1).values
  openings = torch.tensor([-1.25, -0.75, -0.25, 0.25, 0.75, 1.25])
  for row, side in zip(along, _layout(env)["side"], strict=True):
    others = openings[(openings - 0.25 * side).abs() > 0.01]
    assert torch.allclose(row, others, atol=0.01)


def test_the_waiting_crate_is_on_the_other_lane(env) -> None:
  env.reset(seed=3)
  env.sim.forward()
  station = env.scene["station"]
  shapes = station.indexing.geom_ids[station.find_geoms("crate_waiting.*")[0]]
  middle = env.sim.data.geom_xpos[:, shapes].mean(1) - env.scene.env_origins
  tilted = _place(env, "station_full")[:, :3]
  place = _place(env, "station")
  along = [
    quat_apply_inverse(place[:, 3:], one - place[:, :3])[:, 1]
    for one in (middle, tilted)
  ]
  assert (along[0] * along[1] < 0).all()
  assert ((along[0] - along[1]).abs() > 0.6).all()


def test_crates_do_not_give_way(env) -> None:
  env.reset(seed=4)
  before = {name: _place(env, name) for name in ("station_full", "station_goal")}
  dice = torch.Generator().manual_seed(0)
  for _ in range(60):
    env.step(2 * torch.rand((ROBOTS, 18), generator=dice) - 1)
  for name, place in before.items():
    assert (_place(env, name) - place).abs().max() < 1e-3


def _ride(env, conveyor: str, crate: str, boxes: list[str], to: float, speed: float):
  """Send it there. How far boxes got from where they lay in the crate, their greatest
  changes of speed from step to step, and how upright they stayed."""
  everyone = torch.arange(env.num_envs)
  scenario = places(env).scenarios[0]
  start = {name: _in(env, crate, name)[0] for name in boxes}
  send(env, everyone, scenario, conveyor, to, speed)
  slipped, jerk, last = 0.0, 0.0, None
  far = (_layout(env)[f"{conveyor}_at"] - to).abs().max().item()
  for _ in range(round(far / speed / env.step_dt) + 25):
    _wait(env, 1)
    speeds = torch.stack([env.scene[name].data.root_link_lin_vel_w for name in boxes])
    if last is not None:
      jerk = max(jerk, (speeds - last).norm(dim=-1).max().item())
    last = speeds.clone()
    for name in boxes:
      local, up = _in(env, crate, name)
      slipped = max(slipped, (local - start[name]).norm(dim=1).max().item())
      assert (local[:, 2] > FLOOR + 0.015).all(), f"{name} fell through"
      assert (local[:, 0].abs() < INNER_LENGTH / 2).all()
      assert (local[:, 1].abs() < INNER_WIDTH / 2).all()
      assert (up[:, 2].abs() > 0.95).all() or name != "box"
  return slipped, jerk


@pytest.mark.parametrize("speed", [0.1, 0.3])
def test_a_full_crate_goes_up_the_ramp_and_comes_back(full, speed) -> None:
  """Onto the rollers behind and down again, over the edge, with six boxes in it."""
  full.reset(seed=0)
  _wait(full, 50)
  boxes = ["box", *places(full).scenarios[0].boxes]
  first = _place(full, "station_full")
  slipped, jerk = _ride(full, "ramp", "station_full", boxes, 0.45, speed)
  away = _place(full, "station_full")
  assert (away[:, :3] - first[:, :3]).norm(dim=1).numpy() == pytest.approx(
    0.448, abs=0.01
  )
  level = matrix_from_quat(away[:, 3:])[:, 2, 2]
  assert (level > 0.9999).all(), "on the rollers it stands level"
  assert slipped < 0.03 and jerk < 0.35, (slipped, jerk)

  _ride(full, "ramp", "station_full", boxes, 0.0, speed)
  assert (_place(full, "station_full") - first).abs().max() < 1e-3


def test_a_filled_order_leaves_with_its_box(env) -> None:
  env.reset(seed=5)
  everyone = torch.arange(ROBOTS)
  place = _place(env, "station_goal")
  place[:, 2] += FLOOR + facts(env)["box_half"][:, 2] + 0.001
  put(env, everyone, "box", place)
  env.sim.forward()
  _wait(env, 25)
  first, beside = _place(env, "station_goal"), _place(env, "station_neighbours")
  slipped, jerk = _ride(env, "orders", "station_goal", ["box"], 0.5, 0.25)
  # A conveyor starts at full speed. Until friction has a box as fast, it lags behind.
  lag = 0.25**2 / (2 * 9.81 * _layout(env)["crate_friction"].min().item())
  assert slipped < lag + 0.002 and jerk < 0.3, (slipped, jerk)
  for name, start in (("station_goal", first), ("station_neighbours", beside)):
    way = (_place(env, name) - start)[:, :3].norm(dim=1)
    assert way.numpy() == pytest.approx(0.5, abs=1e-3)


def test_conveyors_move_only_who_is_asked(env) -> None:
  env.reset(seed=6)
  before = _place(env, "station_goal")
  scenario = places(env).scenarios[0]
  send(env, torch.tensor([1, 3]), scenario, "orders", -0.1, 0.2)
  _wait(env, 40)
  way = (_place(env, "station_goal") - before)[:, :3].norm(dim=1)
  wanted = torch.zeros(ROBOTS)
  wanted[[1, 3]] = 0.1
  assert torch.allclose(way, wanted, atol=1e-3)


def test_a_moving_scene_goes_on_from_a_stored_state(env) -> None:
  env.reset(seed=7)
  everyone, scenario = torch.arange(ROBOTS), places(env).scenarios[0]
  send(env, everyone, scenario, "orders", 0.4, 0.2)
  _wait(env, 30)
  state = StartStates.capture(env, everyone)
  _wait(env, 40)
  later = {name: _place(env, name) for name in ("station_goal", "station_full", "box")}
  env.reset(seed=8)
  start_at(env, everyone, state, everyone)
  _wait(env, 40)
  for name, place in later.items():
    now = _place(env, name)
    assert (now - place)[:, :3].norm(dim=1).max() < 0.006, name
    assert quat_box_minus(now[:, 3:], place[:, 3:]).norm(dim=1).max() < 0.02, name


def test_the_crates_touch_only_what_is_free() -> None:
  spec = PickingStation().entities()["station_full"].spec_fn()
  model = spec.compile()
  shapes = [g for g in range(model.ngeom) if model.geom_conaffinity[g]]
  assert shapes and not model.geom_contype[shapes].any()
  assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, 1) == "eurobox"


def test_there_is_no_room_for_a_seventh_box() -> None:
  with pytest.raises(ValueError, match="room for 6"):
    PickingStation(more_boxes=6)


def test_table_and_station_share_the_robots() -> None:
  """As in the tasks of the library: each has what is its own, and the rest is far away."""
  with unpainted():
    env = ManagerBasedRlEnv(packing_env_cfg(LIBRARY, 6), "cpu")
  env.reset(seed=0)
  _wait(env, 10)
  here = places(env)
  numbers = {one.name: number for number, one in enumerate(here.scenarios)}
  at_station = here.which == numbers["picking_station"]
  assert at_station.sum() == 3
  for name in ("station", "station_full", "station_goal", "table"):
    near = _place(env, name)[:, 0].abs() < 2
    assert (near == (at_station if name != "table" else ~at_station)).all(), name
  # What is parked touches nothing, not even the other parked things.
  contacts = env.sim.data.contact.geom[: int(env.sim.data.nacon[0])]
  model = env.sim.mj_model
  touched = {model.body(model.geom_bodyid[g]).name for g in contacts.flatten().tolist()}
  worlds = env.sim.data.contact.worldid[: len(contacts)].long()
  boxes = env.scene["station_full"].indexing.geom_ids
  on_station = torch.isin(contacts, boxes).any(1)
  assert touched and at_station[worlds[on_station]].all()
  assert crate_pose(env)[:, 2].min() > 0.6
  env.close()
