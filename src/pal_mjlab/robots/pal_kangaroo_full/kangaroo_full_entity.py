"""The full Kangaroo as an entity whose state can be read and written in joint
space: the joints of the simple model, through the transmissions of the legs."""

import re
from dataclasses import dataclass, field
from types import ModuleType

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp
from mjlab.entity import Entity, EntityCfg

from pal_mjlab.robots.pal_kangaroo.kangaroo_constants import (
  KANGAROO_ARTICULATION,
  KANGAROO_GRIPPERS_ARTICULATION,
  get_kangaroo_grippers_spec,
  get_kangaroo_spec,
)
from pal_mjlab.robots.pal_kangaroo_full.transmissions import legs

# The arms of the full model: 7 for those of the grippers model, with wrists and
# grippers, or 4 for those of the 4-DoF robot, whose joint space is then the simple
# 4-DoF model's.
ARM_DOF = 7
assert ARM_DOF in (4, 7), f"ARM_DOF is 4 or 7, not {ARM_DOF}"
# The simple model with the arms of the full one: its actuators and its spec.
SIMPLE_ACTUATORS = (
  KANGAROO_ARTICULATION if ARM_DOF == 4 else KANGAROO_GRIPPERS_ARTICULATION
).actuators
get_simple_spec = get_kangaroo_spec if ARM_DOF == 4 else get_kangaroo_grippers_spec


def _joint_names() -> tuple[str, ...]:
  exprs = [e for a in SIMPLE_ACTUATORS for e in a.target_names_expr]
  spec = get_simple_spec()
  return tuple(
    joint.name
    for joint in spec.joints
    if any(re.fullmatch(expr, joint.name) for expr in exprs)
  )


# The actuated joints of the simple model, in its order: the joints the
# motions hold. The waist and the arms, which the full model has too, then the legs.
KANGAROO_JOINT_NAMES = _joint_names()
_NUM_LEG_JOINTS = len(legs.COMMAND_NAMES)
assert KANGAROO_JOINT_NAMES[-_NUM_LEG_JOINTS:] == legs.COMMAND_NAMES


def get_kangaroo_joint_space_model() -> mujoco.MjModel:
  """The simple model on its own: the kinematics of the joint space."""
  spec = get_simple_spec()
  for exclude in spec.excludes:  # They name the terrain, which is not here.
    spec.delete(exclude)
  return spec.compile()


# A mechanism further than this from its targets [m or rad] cannot reach them.
_SOLVE_TOLERANCE = 1.0e-6
# The joint velocities are the change of the solved pose over this time [s] at the
# target velocities.
_RATE_STEP = 1.0e-6
# The generated solver stays on the branch of the pose it starts from, and for
# targets far from it stops on other assemblies of the bars. So each mechanism has
# a table of its solved poses on a grid of its targets, built once from the home
# pose by continuation: to each target in this many solves along a straight line.
# A solve then starts from the nearest pose of the table.
_TABLE_STEPS = 16
# Points of the grid along each target, by the number of targets of the mechanism.
# The ankle has three: its own two and the leg length, which moves its linkage.
_TABLE_POINTS = {1: 33, 2: 17, 3: 13}


def _linkage_kernel(module: ModuleType) -> wp.Kernel:
  """A kernel that solves one generated mechanism for joint space targets."""
  na, np_, ng, nd, nc = module.NA, module.NP, module.NG, module.ND, module.NC
  vec_a, vec_p, vec_g, vec_d = module.VecA, module.VecP, module.VecG, module.VecD
  mat_p = wp.types.matrix(shape=(np_, np_), dtype=wp.float64)
  solve_inverse, eval_output = module.solve_inverse, module.eval_output
  eval_loops = module.eval_loops
  g_home = wp.constant(vec_g(*module.G_HOME)) if ng else wp.constant(vec_g())
  iterations, damping = module.SOLVER_ITERATIONS, module.DAMPING
  passive_step = module.PASSIVE_STEP

  @wp.func
  def close_loops(a: vec_a, p_start: vec_p, g: vec_g):  # ty: ignore[invalid-type-form]
    """The linkage joints that close the loops on the screws ``a``, from
    ``p_start``: the generated solver's Gauss-Newton, on the loops alone."""
    p = p_start
    for _iteration in range(iterations):
      c, c_p, _c_a, _y, _h_p, _h_a = eval_loops(a, p, g)
      # Normal equations, solved by Cholesky.
      normal = mat_p()
      step = vec_p()
      for i in range(np_):
        s = wp.float64(0.0)
        for k in range(nc):
          s -= c_p[k, i] * c[k]
        step[i] = s
        for j in range(i + 1):
          s = wp.float64(0.0)
          for k in range(nc):
            s += c_p[k, i] * c_p[k, j]
          normal[i, j] = s
        normal[i, i] += wp.float64(damping)
      for j in range(np_):
        s = normal[j, j]
        for k in range(j):
          s -= normal[j, k] * normal[j, k]
        diagonal = wp.sqrt(wp.max(s, wp.float64(1.0e-300)))
        normal[j, j] = diagonal
        for i in range(j + 1, np_):
          s = normal[i, j]
          for k in range(j):
            s -= normal[i, k] * normal[j, k]
          normal[i, j] = s / diagonal
      for i in range(np_):
        s = step[i]
        for k in range(i):
          s -= normal[i, k] * step[k]
        step[i] = s / normal[i, i]
      scale = wp.float64(1.0)
      for ii in range(np_):
        i = np_ - 1 - ii
        s = step[i]
        for k in range(i + 1, np_):
          s -= normal[k, i] * step[k]
        step[i] = s / normal[i, i]
        bound = wp.float64(passive_step) / wp.max(wp.abs(step[i]), wp.float64(1.0e-12))
        scale = wp.min(scale, bound)
      for j in range(np_):
        p[j] += scale * step[j]
    return p

  # The loops stay loops: unrolled, the solver's iterations make a function whose
  # stack CUDA reserves for every thread the device can run, 10 GB on an RTX 5090.
  @wp.kernel(module="unique", module_options={"max_unroll": 0})
  def kernel(
    target: wp.array2d(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    target_rate: wp.array2d(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    target_column: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    a_column: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    p_column: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    g_column: wp.array(dtype=wp.int32),  # ty: ignore[invalid-type-form]
    steps: int,
    error_column: int,
    joint_pos: wp.array2d(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    joint_vel: wp.array2d(dtype=wp.float32),  # ty: ignore[invalid-type-form]
    error: wp.array2d(dtype=wp.float32),  # ty: ignore[invalid-type-form]
  ):
    """Screws and linkage joints, and their velocities, that give the targets and
    their rates, solved from those in ``joint_pos``: in one solve, or with
    ``steps`` by continuation from there with the inputs at home. The inputs of the
    mechanism are read from ``joint_pos`` and ``joint_vel``, where their own
    mechanism wrote them.

    Screws that cannot reach the targets stay where the solver took them, as far
    toward the targets as they go, and the linkage closes on them."""
    world = wp.tid()
    rate_step = wp.float64(_RATE_STEP)
    a = vec_a()
    p = vec_p()
    g = vec_g()
    g_next = vec_g()
    y = vec_d()
    y_next = vec_d()
    for j in range(na):
      a[j] = wp.float64(joint_pos[world, a_column[j]])
    for j in range(np_):
      p[j] = wp.float64(joint_pos[world, p_column[j]])
    for j in range(ng):
      g[j] = wp.float64(joint_pos[world, g_column[j]])
      g_next[j] = g[j] + rate_step * wp.float64(joint_vel[world, g_column[j]])
    for i in range(nd):
      y[i] = wp.float64(target[world, target_column[i]])
      y_next[i] = y[i] + rate_step * wp.float64(target_rate[world, target_column[i]])

    mismatch = wp.float64(0.0)
    if steps > 0:
      y_start, _h_p, _h_a, _h_g = eval_output(a, p, g_home)
      y_step = vec_d()
      g_step = vec_g()
      for k in range(steps):
        t = wp.float64(k + 1) / wp.float64(steps)
        for i in range(nd):
          y_step[i] = y_start[i] + t * (y[i] - y_start[i])
        for j in range(ng):
          g_step[j] = g_home[j] + t * (g[j] - g_home[j])
        a, p, mismatch = solve_inverse(y_step, a, p, g_step)
    a, p, mismatch = solve_inverse(y, a, p, g)
    a_next = a
    p_next = p
    if mismatch > wp.float64(_SOLVE_TOLERANCE):
      p = close_loops(a, p, g)
      p_next = close_loops(a, p, g_next)
      reached, _r_p, _r_a, _r_g = eval_output(a, p, g)
      mismatch = wp.float64(0.0)
      for i in range(nd):
        mismatch = wp.max(mismatch, wp.abs(y[i] - reached[i]))
    else:
      a_next, p_next, _mismatch = solve_inverse(y_next, a, p, g_next)

    for j in range(na):
      joint_pos[world, a_column[j]] = wp.float32(a[j])
      joint_vel[world, a_column[j]] = wp.float32((a_next[j] - a[j]) / rate_step)
    for j in range(np_):
      joint_pos[world, p_column[j]] = wp.float32(p[j])
      joint_vel[world, p_column[j]] = wp.float32((p_next[j] - p[j]) / rate_step)
    error[world, error_column] = wp.float32(mismatch)  # ty: ignore[invalid-argument-type]

  return kernel


@dataclass
class _Linkage:
  """One mechanism of a leg, with the columns of its joints and of its targets."""

  kernel: wp.Kernel
  target_column: wp.array
  a_column: wp.array
  p_column: wp.array
  g_column: wp.array
  joints: torch.Tensor
  """The mechanism's screws and linkage joints among the robot's joints."""
  keys: torch.Tensor
  """The leg joints the mechanism's pose depends on, among ``COMMAND_NAMES``."""
  lower: torch.Tensor = field(init=False)
  upper: torch.Tensor = field(init=False)
  table: torch.Tensor = field(init=False)
  """The mechanism's joints on the grid of its keys between their limits."""

  def grid(self) -> torch.Tensor:
    """The grid's points, shape (points ** keys, keys)."""
    points = _TABLE_POINTS[len(self.keys)]
    axes = [
      torch.linspace(float(lo), float(hi), points, device=self.keys.device)
      for lo, hi in zip(self.lower, self.upper, strict=True)
    ]
    return torch.cartesian_prod(*axes).reshape(-1, len(axes))

  def nearest(self, leg_pos: torch.Tensor) -> torch.Tensor:
    """The mechanism's joints at the point of the grid nearest to ``leg_pos``."""
    points = _TABLE_POINTS[len(self.keys)]
    unit = (leg_pos[:, self.keys] - self.lower) / (self.upper - self.lower)
    index = (unit * (points - 1)).round().long().clamp(0, points - 1)
    strides = points ** torch.arange(len(self.keys) - 1, -1, -1, device=index.device)
    return self.table[(index * strides).sum(dim=1)]


class KangarooFullEntity(Entity):
  def initialize(
    self,
    mj_model: mujoco.MjModel,
    model: mjwarp.Model,
    data: mjwarp.Data,
    device: str,
  ) -> None:
    super().initialize(mj_model, model, data, device)
    self._device = device
    self._wp_data: mjwarp.Data = data.struct  # ty: ignore[missing-attribute]
    q_adr = dict(zip(self.joint_names, self.indexing.joint_q_adr.tolist(), strict=True))
    v_adr = dict(zip(self.joint_names, self.indexing.joint_v_adr.tolist(), strict=True))
    self._legs = legs.LegTransmissions(
      q_adr.__getitem__, v_adr.__getitem__, data.nworld, device
    )
    self._leg_pos = wp.to_torch(self._legs.joint_position)[:, :_NUM_LEG_JOINTS]
    self._leg_vel = wp.to_torch(self._legs.joint_velocity)[:, :_NUM_LEG_JOINTS]
    num_upper = len(KANGAROO_JOINT_NAMES) - _NUM_LEG_JOINTS
    self._upper_ids = torch.tensor(
      [self.joint_names.index(n) for n in KANGAROO_JOINT_NAMES[:num_upper]],
      device=device,
    )

    # The joint space position of the initial state, the same in every world.
    qpos = torch.zeros(data.nworld, mj_model.nq, device=device)
    qpos[:, self.indexing.joint_q_adr] = self.data.default_joint_pos
    qvel = torch.zeros(data.nworld, mj_model.nv, device=device)
    self._legs.joint_state(wp.from_torch(qpos), wp.from_torch(qvel))
    self.default_joint_space_pos = torch.cat(
      [self.data.default_joint_pos[:, self._upper_ids], self._leg_pos], dim=1
    )

    # The joint space limits are those of the simple model, and the soft ones scale
    # them about their midpoint as the entity scales its own. Shape (joints, 2).
    simple = get_simple_spec()
    limits = torch.tensor(
      [list(simple.joint(name).range) for name in KANGAROO_JOINT_NAMES],
      dtype=torch.float,
      device=device,
    )
    mean = limits.mean(dim=-1, keepdim=True)
    assert self.cfg.articulation is not None
    factor = self.cfg.articulation.soft_joint_pos_limit_factor
    self.soft_joint_space_pos_limits = mean + (limits - mean) * factor

    def ints(names, among) -> list[int]:
      return [among.index(name) for name in names]

    def array(values: list[int]) -> wp.array:
      return wp.array(values, dtype=wp.int32, device=device)

    # The mechanisms in the order they are solved: the ankle after the leg length,
    # whose femur and tibia joints it takes as inputs.
    self._linkages: list[_Linkage] = []
    for side in legs.SIDES:
      for kind in ("hip_z", "hip_xy", "leg_length", "ankle"):
        module = legs._MODULES[(kind, side)]
        # A mechanism without inputs reads one ignored value: any valid column does.
        inputs = module.INPUT_NAMES or module.ACTUATOR_NAMES[:1]
        targets = ints(module.OUTPUT_NAMES[: module.ND], legs.COMMAND_NAMES)
        screws = ints(module.ACTUATOR_NAMES, self.joint_names)
        passives = ints(module.PASSIVE_NAMES, self.joint_names)
        keys = list(targets)
        if module.INPUT_NAMES:
          keys += ints([f"leg_{side}_length_joint"], legs.COMMAND_NAMES)
        linkage = _Linkage(
          kernel=_linkage_kernel(module),
          target_column=array(targets),
          a_column=array(screws),
          p_column=array(passives),
          g_column=array(ints(inputs, self.joint_names)),
          joints=torch.tensor(screws + passives, device=device),
          keys=torch.tensor(keys, device=device),
        )
        linkage.lower, linkage.upper = limits[num_upper:][linkage.keys].unbind(-1)
        self._linkages.append(linkage)

    home = self.default_joint_space_pos[:1, num_upper:]
    for linkage in self._linkages:
      grid = linkage.grid()
      leg_pos = home.repeat(len(grid), 1)
      leg_pos[:, linkage.keys] = grid
      joint_pos = self.data.default_joint_pos[:1].repeat(len(grid), 1)
      self._solve_linkages(leg_pos, torch.zeros_like(leg_pos), joint_pos, _TABLE_STEPS)
      linkage.table = joint_pos[:, linkage.joints]

  def joint_space_state(self) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions and velocities of ``KANGAROO_JOINT_NAMES``, shape (num_envs, joints).

    The waist and arm joints are the simulated ones; the leg joints come from the
    simulated screws and linkage joints through the transmissions.
    """
    self._legs.joint_state(self._wp_data.qpos, self._wp_data.qvel)
    pos = torch.cat([self.data.joint_pos[:, self._upper_ids], self._leg_pos], dim=1)
    vel = torch.cat([self.data.joint_vel[:, self._upper_ids], self._leg_vel], dim=1)
    return pos, vel

  def joint_state_from_joint_space(
    self, pos: torch.Tensor, vel: torch.Tensor
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Positions and velocities of all the robot's joints, shape (N, num_joints),
    that give those of ``KANGAROO_JOINT_NAMES``, shape (N, joints).

    The screws and the linkage joints of the legs are solved with the loops closed;
    the grippers, if any, stay at home. Also returns, per row, how far the solution is from
    the leg joints [m or rad]: screws that cannot reach them leave it short.
    """
    num_upper = len(self._upper_ids)
    joint_pos = self.data.default_joint_pos[:1].repeat(pos.shape[0], 1)
    joint_pos[:, self._upper_ids] = pos[:, :num_upper]
    leg_pos, leg_vel = pos[:, num_upper:].float(), vel[:, num_upper:].float()
    for linkage in self._linkages:
      joint_pos[:, linkage.joints] = linkage.nearest(leg_pos)
    joint_vel, error = self._solve_linkages(leg_pos, leg_vel, joint_pos, steps=0)
    joint_vel[:, self._upper_ids] = vel[:, :num_upper]
    return joint_pos, joint_vel, error

  def _solve_linkages(
    self,
    leg_pos: torch.Tensor,
    leg_vel: torch.Tensor,
    joint_pos: torch.Tensor,
    steps: int,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Solve the mechanisms from ``joint_pos``, in place. Returns the joint
    velocities and, per row, the largest distance from the leg joints."""
    joint_vel = torch.zeros_like(joint_pos)
    error = torch.zeros(len(joint_pos), len(self._linkages), device=self._device)
    if len(joint_pos) > 0:
      target = wp.from_torch(leg_pos.contiguous())
      target_rate = wp.from_torch(leg_vel.contiguous())
      arrays = [wp.from_torch(x) for x in (joint_pos, joint_vel, error)]
      for column, linkage in enumerate(self._linkages):
        wp.launch(
          linkage.kernel,
          dim=len(joint_pos),
          inputs=[
            target,
            target_rate,
            linkage.target_column,
            linkage.a_column,
            linkage.p_column,
            linkage.g_column,
            steps,
            column,
            *arrays,
          ],
          device=self._device,
        )
    return joint_vel, error.max(dim=1).values


@dataclass
class KangarooFullEntityCfg(EntityCfg):
  def build(self) -> KangarooFullEntity:
    return KangarooFullEntity(self)
