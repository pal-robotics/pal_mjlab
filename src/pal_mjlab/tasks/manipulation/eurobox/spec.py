"""A euro box for a scene: what is seen of it, what is touched, and what it weighs."""

import mujoco
import numpy as np

from pal_mjlab.tasks.manipulation.eurobox.shape import (
  FLOOR,
  FOOT,
  INNER_LENGTH,
  INNER_WIDTH,
  LENGTH,
  SIDE,
  WALL,
  Design,
  crate_mesh,
  handle_holes,
  sheet,
)

_BOX = mujoco.mjtGeom.mjGEOM_BOX
_FRICTION = 0.3
"""Of polypropylene on wood, cardboard and most else, by common tables: 0.25 to 0.35."""


def eurobox_weight(height: float) -> float:
  """Kilograms, from the listed weights of three plain 600 x 400 mm boxes of one maker."""
  return float(np.interp(height, [0.12, 0.22, 0.32], [1.404, 2.136, 2.51]))


def eurobox_spec(height: float = 0.24, design: Design = "panelled") -> mujoco.MjSpec:
  """One crate that can be moved. Its origin is the middle of its underside.

  Its shapes to touch have the priority of the grippers, so that it slides on any table as
  plastic does, while the fingers keep their own friction on it.
  """
  spec = mujoco.MjSpec()
  spec.add_material(
    name="plastic", rgba=[0.012, 0.1, 0.42, 1], roughness=0.45, metallic=0
  )
  body = spec.worldbody.add_body(name="eurobox")
  body.add_freejoint()
  _add_look(spec, body, height, design)
  for name, low, high in collision_boxes(height, design):
    body.add_geom(
      name=f"{name}_collision",
      type=_BOX,
      pos=(low + high) / 2,
      size=(high - low) / 2,
      mass=0,
      group=3,
      priority=1,
      friction=[_FRICTION, 0.005, 0.0001],
    )
  return spec


def _add_look(
  spec: mujoco.MjSpec, body: mujoco.MjsBody, height: float, design: Design
) -> None:
  shape = crate_mesh(height, design)
  mesh = spec.add_mesh(name="eurobox")
  mesh.uservert = shape.points.ravel()
  mesh.userface = shape.faces.ravel()
  # MuJoCo has the origin of a texture at its top.
  places = shape.places / sheet(height).size
  mesh.usertexcoord = np.stack([places[:, 0], 1 - places[:, 1]], 1).ravel()
  mesh.userfacetexcoord = shape.place_faces.ravel()
  mesh.smoothnormal = True
  # The weight is spread over the surface, as in anything with walls of one thickness.
  mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
  body.add_geom(
    name="eurobox",
    type=mujoco.mjtGeom.mjGEOM_MESH,
    meshname="eurobox",
    material="plastic",
    mass=eurobox_weight(height),
    contype=0,
    conaffinity=0,
    group=2,
  )


def collision_boxes(
  height: float, design: Design
) -> list[tuple[str, np.ndarray, np.ndarray]]:
  """What can be touched: names, and the lowest and highest corners of boxes.

  Walls are as thick as the rim and the ribs, 16 mm, without the hollows between the ribs.
  """
  x, y = INNER_LENGTH / 2 + WALL, INNER_WIDTH / 2 + WALL
  boxes = [("floor", np.array([-x, -y, 0]), np.array([x, y, FLOOR]))]
  holes = dict(handle_holes(height, design))
  for side, name in enumerate(("front", "left", "back", "right")):
    long = side % 2 == 1
    # The long walls have the corners.
    half = LENGTH / 2 if long else INNER_WIDTH / 2
    pieces = [("", -half, half, FOOT, height)]
    if side in holes:
      left, right, bottom, top = holes[side]
      pieces = [
        ("_lower", -half, half, FOOT, bottom),
        ("_bar", -half, half, top, height),
        ("_1", -half, left, bottom, top),
        ("_2", right, half, bottom, top),
      ]
    inner = (INNER_WIDTH if long else INNER_LENGTH) / 2
    turn = np.round([np.cos(side * np.pi / 2), np.sin(side * np.pi / 2)])
    along = np.array([-turn[1], turn[0]])
    for piece, left, right, bottom, top in pieces:
      ends = np.stack(
        [inner * turn + left * along, (inner + SIDE) * turn + right * along]
      )
      low, high = ends.min(0), ends.max(0)
      boxes.append((name + piece, np.append(low, bottom), np.append(high, top)))
  return boxes
