"""CSV clips of the SuperMimic WBC tests, in ``wbc_csv_tiny/``: the synthetic clips of
``library_tiny/`` (``make_fixtures.py``) in the WBC task's CSV format, at 50 Hz.

  uv run python tests/supermimic/fixtures/make_wbc_csv.py

One row per frame: root position, root quaternion (x, y, z, w), then every joint of the
Kangaroo with grippers in the robot's order, the passive knee linkage included (computed
from the leg lengths).
"""

import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from pal_mjlab.robots import kangaroo_passive_leg_joints
from pal_mjlab.robots.pal_kangaroo.kangaroo_constants import KANGAROO_GRIPPERS_XML

HERE = Path(__file__).parent
SOURCE, OUT = HERE / "library_tiny", HERE / "wbc_csv_tiny"


def main() -> None:
  spec = mujoco.MjSpec.from_file(str(KANGAROO_GRIPPERS_XML))
  robot_joints = [j.name for j in spec.joints if j.name and j.type != mujoco.mjtJoint.mjJNT_FREE]
  meta = json.loads((SOURCE / "clips.json").read_text())
  assert meta["fps"] == 50
  qpos = np.load(SOURCE / "qpos.npy")
  names = meta["joint_names"]
  OUT.mkdir(exist_ok=True)
  for clip in meta["clips"]:
    q = qpos[clip["start"] : clip["start"] + clip["length"]]
    pos = {n: torch.from_numpy(q[:, 7 + i]) for i, n in enumerate(names)}
    passive = kangaroo_passive_leg_joints(pos, {n: torch.zeros_like(v) for n, v in pos.items()})
    joints = np.stack(
      [pos[n].numpy() if n in pos else passive[n][0].numpy() for n in robot_joints], axis=1
    )
    quat_xyzw = q[:, [4, 5, 6, 3]]
    rows = np.concatenate([q[:, :3], quat_xyzw, joints], axis=1)
    np.savetxt(OUT / f"{clip['name']}.csv", rows, delimiter=",")


if __name__ == "__main__":
  main()
