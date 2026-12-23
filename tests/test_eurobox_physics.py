"""What happens to a euro box on a table: nothing falls through, shakes or drifts."""

import mujoco
import pytest
import torch
from conftest import get_test_device
from mjlab.entity import EntityCfg
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import SimulationCfg
from mjlab.sim.sim import Simulation
from pal_mjlab.robots.pal_kangaroo.pal_pro_gripper import grasping_solver_cfg
from pal_mjlab.tasks.manipulation.eurobox.shape import (
  DESIGNS,
  FLOOR,
  INNER_LENGTH,
  INNER_WIDTH,
  LENGTH,
  SIDE,
  handle_holes,
)
from pal_mjlab.tasks.manipulation.eurobox.spec import eurobox_spec, eurobox_weight
from test_eurobox import unpainted

DEVICE = get_test_device()
TABLE = 0.8
NUM_ENVS = 8
BOXES = ("box_1", "box_2", "box_3")


@pytest.fixture(autouse=True)
def _unpainted():
  with unpainted():
    yield


every_crate = pytest.mark.parametrize(
  ("design", "height"), [*((design, 0.24) for design in DESIGNS), ("ribbed", 0.12)]
)


def _block_spec(size: tuple[float, float, float], mass: float = 0.0) -> mujoco.MjSpec:
  """A box that moves if it has a mass."""
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="block")
  shape = {"type": mujoco.mjtGeom.mjGEOM_BOX, "size": [side / 2 for side in size]}
  if mass:
    body.add_freejoint()
    shape["mass"] = mass
  body.add_geom(name="block", **shape)
  return spec


class _World:
  """A crate on a table, with small boxes far away until they are needed."""

  def __init__(self, design: str, height: float) -> None:
    def at(*pos: float) -> EntityCfg.InitialStateCfg:
      return EntityCfg.InitialStateCfg(pos=pos)

    entities = {
      "table": EntityCfg(
        spec_fn=lambda: _block_spec((1.6, 1.2, TABLE)), init_state=at(0, 0, TABLE / 2)
      ),
      "crate": EntityCfg(
        spec_fn=lambda: eurobox_spec(height, design), init_state=at(0, 0, TABLE)
      ),
    }
    for number, name in enumerate(BOXES):
      entities[name] = EntityCfg(
        spec_fn=lambda: _block_spec((0.05, 0.06, 0.12), 0.2),
        init_state=at(0.6, 0.2 * number - 0.2, TABLE + 0.061),
      )
    self.scene = Scene(SceneCfg(num_envs=NUM_ENVS, entities=entities), DEVICE)
    cfg = SimulationCfg(nconmax=100, njmax=500, mujoco=grasping_solver_cfg())
    self.sim = Simulation(NUM_ENVS, cfg, self.scene.compile(), DEVICE)
    self.scene.initialize(self.sim.mj_model, self.sim.model, self.sim.data)
    self.crate = self.scene["crate"]
    for entity in self.scene.entities.values():
      if not entity.is_fixed_base:
        state = entity.data.default_root_state.clone()
        state[:, :3] += self.scene.env_origins
        entity.write_root_state_to_sim(state)
    self.sim.forward()

  def place(self, name: str) -> torch.Tensor:
    """(num_envs, 3) from the middle of the table's top."""
    where = self.scene[name].data.root_link_pos_w - self.scene.env_origins
    return where - torch.tensor([0, 0, TABLE], device=DEVICE)

  def speed(self, name: str) -> torch.Tensor:
    return self.scene[name].data.root_link_vel_w.abs().amax(1)

  def run(self, seconds: float) -> None:
    for _ in range(round(seconds / 0.005)):
      self.sim.step()
      self.scene.update(0.005)

  def push(self, newtons: float) -> None:
    force = torch.zeros((NUM_ENVS, 1, 3), device=DEVICE)
    force[..., 0] = newtons
    self.crate.write_external_wrench_to_sim(force, 0 * force)


@every_crate
def test_small_boxes_stay_in_it(design, height):
  world = _World(design, height)
  torch.manual_seed(0)
  for number, name in enumerate(BOXES):
    pose = torch.zeros((NUM_ENVS, 7), device=DEVICE)
    # Anywhere over the opening, any way around, 0.3 m over the rim.
    pose[:, :2] = torch.rand((NUM_ENVS, 2), device=DEVICE) - 0.5
    pose[:, :2] *= torch.tensor(
      [INNER_LENGTH - 0.15, INNER_WIDTH - 0.15], device=DEVICE
    )
    pose[:, 2] = TABLE + height + 0.3 + 0.2 * number
    pose[:, :3] += world.scene.env_origins
    quat = torch.randn((NUM_ENVS, 4), device=DEVICE)
    pose[:, 3:] = quat / quat.norm(dim=1, keepdim=True)
    world.scene[name].write_root_link_pose_to_sim(pose)
  world.run(3.0)

  crate = world.place("crate")
  before = {name: world.place(name).clone() for name in BOXES}
  world.run(1.0)
  for name in BOXES:
    inside = world.place(name) - crate
    assert (inside[:, 0].abs() < INNER_LENGTH / 2 - 0.02).all()
    assert (inside[:, 1].abs() < INNER_WIDTH / 2 - 0.02).all()
    assert (inside[:, 2] > FLOOR + 0.024).all(), "it has sunk into the floor"
    assert ((world.place(name) - before[name]).norm(dim=1) < 1e-3).all(), "it drifts"
    assert (world.speed(name) < 0.02).all(), "it shakes"
  assert (crate[:, 2].abs() < 1e-3).all()


@every_crate
def test_it_rests_without_moving(design, height):
  world = _World(design, height)
  world.run(0.5)
  start = world.place("crate").clone()
  world.run(4.0)
  assert (start[:, 2].abs() < 1e-3).all()
  assert ((world.place("crate") - start).norm(dim=1) < 1e-4).all()
  assert (world.speed("crate") < 1e-3).all()


@every_crate
def test_it_slides_like_plastic_on_wood(design, height):
  """At 0.3 of its weight, although the table has MuJoCo's own friction of 1."""
  world = _World(design, height)
  world.run(0.5)
  start = world.place("crate").clone()
  holds = 0.3 * 9.81 * eurobox_weight(height)
  world.push(0.8 * holds)
  world.run(1.0)
  assert ((world.place("crate") - start).norm(dim=1) < 1e-3).all()
  world.push(1.5 * holds)
  world.run(0.4)
  # Half of its friction is left over to speed it up: 0.5 x 0.3 g for 0.4 s.
  moved = (world.place("crate") - start)[:, 0]
  assert moved.mean().item() == pytest.approx(0.5 * 0.5 * 0.3 * 9.81 * 0.4**2, rel=0.15)


def _lifting_spec(design: str, height: float, by: str) -> mujoco.MjSpec:
  """The crate between two pairs of fingers, which close and then go up.

  The fingers are as thick and wide as the tips of the Kangaroo's grippers, and have their
  friction. They hold the bar over a handle, or the rim from above.
  """
  spec = mujoco.MjSpec()
  solver = grasping_solver_cfg()
  spec.option.timestep, spec.option.impratio = solver.timestep, solver.impratio
  spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
  spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 1])
  spec.worldbody.add_frame().attach_body(
    eurobox_spec(height, design).body("eurobox"), "crate/", ""
  )
  thick, wide, long = 0.0125 / 2, 0.02 / 2, 0.035 / 2
  _, hole = handle_holes(height, design)[0]
  bar, apart = (hole.top + height) / 2, (height - hole.top) / 2 + thick + 0.002
  slide = mujoco.mjtJoint.mjJNT_SLIDE
  for name, side in (("front", 1), ("back", -1)):
    hand = spec.worldbody.add_body(name=name)
    hand.add_joint(name=name, type=slide, axis=[0, 0, 1])
    hand.add_geom(size=[0.01] * 3, pos=[side * 0.4, 0, 0.5], mass=1)
    up = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
    up.set_to_position(kp=5000, kv=400)
    for finger, closes in (("low", 1), ("high", -1)):
      if by == "handle":
        at = [side * (LENGTH / 2 - 0.01), 0, bar - closes * apart]
        axis, size = [0, 0, closes], [long, wide, thick]
      else:
        at = [side * (LENGTH / 2 - SIDE / 2) - closes * 0.02, 0, height - 0.01]
        axis, size = [closes, 0, 0], [thick, wide, long]
      tip = hand.add_body(name=f"{name}_{finger}", pos=at)
      tip.add_joint(name=f"{name}_{finger}", type=slide, axis=axis, armature=0.5)
      tip.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=size,
        mass=0.05,
        friction=[0.9, 5e-3, 1e-4],
        priority=1,
        condim=4,
      )
      closing = spec.add_actuator(
        name=f"{name}_{finger}",
        target=f"{name}_{finger}",
        trntype=mujoco.mjtTrn.mjTRN_JOINT,
      )
      closing.set_to_motor()
    # As in the real gripper, both fingers close by as much.
    spec.add_equality(
      type=mujoco.mjtEq.mjEQ_JOINT,
      objtype=mujoco.mjtObj.mjOBJ_JOINT,
      name1=f"{name}_low",
      name2=f"{name}_high",
      data=[0, 1, *[0] * 10],
    )
  return spec


@pytest.mark.parametrize("by", ["handle", "rim"])
@pytest.mark.parametrize("design", DESIGNS)
def test_two_grippers_lift_it(design, by):
  height = 0.24
  model = _lifting_spec(design, height, by).compile()
  data = mujoco.MjData(model)
  crate = model.body("crate/eurobox").id
  tips = [i for i in range(model.nu) if "_" in model.actuator(i).name]
  hands = [i for i in range(model.nu) if i not in tips]
  mujoco.mj_forward(model, data)
  assert data.ncon <= 4, "the fingers start inside the crate"

  def run(seconds: float) -> None:
    for _ in range(round(seconds / model.opt.timestep)):
      mujoco.mj_step(model, data)

  data.ctrl[tips] = 40.0  # newtons, a third of what the gripper can do
  run(0.5)
  for step in range(100):
    data.ctrl[hands] = 0.2 * (step + 1) / 100
    run(0.01)
  run(0.5)
  start = data.xpos[crate].copy()
  assert start[2] == pytest.approx(0.2, abs=0.01)
  run(2.0)
  assert abs(data.xpos[crate] - start).max() < 1e-3, "it slides out of the fingers"
  assert data.xmat[crate][8] > 0.999, "it hangs level"
