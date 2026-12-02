"""Both legs of a simulated full model through the generated transmissions.

`LegTransmissions` binds the eight mechanisms to the joint addresses of a simulation and
launches their kernels on its state arrays (float32, one row per world):

- `joint_state(qpos, qvel)`: positions and velocities of the simple-URDF leg joints
  (`JOINT_NAMES`), from the generated output maps on the simulated screws and linkage joints.
- `screw_targets(qpos, joint_targets)`: screw positions (`SCREW_NAMES`) for target positions
  of the commanded leg joints (`COMMAND_NAMES`), solved from the simulated configuration.
"""
import importlib
from collections.abc import Callable

import numpy as np
import warp as wp

SIDES = ("left", "right")
_KINDS = ("hip_z", "hip_xy", "leg_length", "ankle")
_MODULES = {
    (kind, side): importlib.import_module(f"{__package__}.generated.{kind}_{side}")
    for side in SIDES
    for kind in _KINDS
}

# Per leg in the order of the simple model: hip yaw, hip pitch, hip roll, leg length, ankle
# pitch, ankle roll; then the femur and knee angles, which are state only.
COMMAND_NAMES = tuple(
    f"leg_{side}_{index}_joint" for side in SIDES for index in ("1", "2", "3", "length", "4", "5")
)
JOINT_NAMES = COMMAND_NAMES + tuple(f"leg_{side}_{name}_joint" for side in SIDES for name in ("femur", "knee"))
SCREW_NAMES = tuple(
    f"leg_{side}_{index}_actuator" for side in SIDES for index in ("1", "2", "3", "4", "5", "length")
)
MODEL_HASH = _MODULES[("hip_z", "left")].MODEL_HASH


class LegTransmissions:
    def __init__(
        self,
        qpos_address: Callable[[str], int],
        dof_address: Callable[[str], int],
        num_worlds: int,
        device,
    ) -> None:
        """`qpos_address` and `dof_address` give the column of a full-model joint, by its MJCF
        name, in the qpos and qvel arrays."""
        self.num_worlds = num_worlds
        self.device = device

        def ints(values) -> wp.array:
            return wp.array(np.asarray(list(values), dtype=np.int32), dtype=wp.int32, device=device)

        self._mechanisms = []
        for index, module in enumerate(_MODULES.values()):
            # A mechanism without inputs reads one ignored value: any valid column does.
            inputs = module.INPUT_NAMES or module.ACTUATOR_NAMES[:1]
            self._mechanisms.append({
                "module": module,
                "error_column": index,
                "a_qpos": ints(qpos_address(n) for n in module.ACTUATOR_NAMES),
                "a_dof": ints(dof_address(n) for n in module.ACTUATOR_NAMES),
                "p_qpos": ints(qpos_address(n) for n in module.PASSIVE_NAMES),
                "p_dof": ints(dof_address(n) for n in module.PASSIVE_NAMES),
                "g_qpos": ints(qpos_address(n) for n in inputs),
                "g_dof": ints(dof_address(n) for n in inputs),
                "y_column": ints(JOINT_NAMES.index(n) for n in module.OUTPUT_NAMES),
                "target_column": ints(COMMAND_NAMES.index(n) for n in module.OUTPUT_NAMES[: module.ND]),
                "a_column": ints(SCREW_NAMES.index(n) for n in module.ACTUATOR_NAMES),
            })

        def zeros(columns: int) -> wp.array:
            return wp.zeros((num_worlds, columns), dtype=wp.float32, device=device)

        self.joint_position = zeros(len(JOINT_NAMES))
        self.joint_velocity = zeros(len(JOINT_NAMES))
        self.screw_target = zeros(len(SCREW_NAMES))
        # Per mechanism (hip z, hip xy, leg length, ankle; left then right): the largest
        # mismatch left by the last `screw_targets` solve, loops in m and outputs in rad or m.
        self.solve_error = zeros(len(self._mechanisms))

    def joint_state(self, qpos: wp.array, qvel: wp.array) -> tuple[wp.array, wp.array]:
        """Positions and velocities of JOINT_NAMES, shape (num_worlds, 16)."""
        for m in self._mechanisms:
            wp.launch(
                m["module"].outputs_kernel, dim=self.num_worlds, device=self.device,
                inputs=[qpos, qvel, m["a_qpos"], m["a_dof"], m["p_qpos"], m["p_dof"], m["g_qpos"], m["g_dof"],
                        m["y_column"]],
                outputs=[self.joint_position, self.joint_velocity],
            )
        return self.joint_position, self.joint_velocity

    def screw_targets(self, qpos: wp.array, joint_targets: wp.array) -> wp.array:
        """Screw positions (SCREW_NAMES, shape (num_worlds, 12)) for `joint_targets`
        (COMMAND_NAMES, shape (num_worlds, 12))."""
        for m in self._mechanisms:
            wp.launch(
                m["module"].inverse_kernel, dim=self.num_worlds, device=self.device,
                inputs=[qpos, m["a_qpos"], m["p_qpos"], m["g_qpos"], joint_targets, m["target_column"],
                        m["a_column"], m["error_column"]],
                outputs=[self.screw_target, self.solve_error],
            )
        return self.screw_target
