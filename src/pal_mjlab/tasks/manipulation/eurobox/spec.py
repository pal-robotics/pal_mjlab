"""A euro box for a scene: what is seen of it, what is touched, and what it weighs."""

import mujoco
import numpy as np

from pal_mjlab.photoreal.materials import add_texture
from pal_mjlab.tasks.manipulation.eurobox.shape import (
  FLOOR,
  FOOT,
  INNER_LENGTH,
  INNER_WIDTH,
  LENGTH,
  SIDE,
  Design,
  Mesh,
  crate_mesh,
  handle_holes,
  label_mesh,
  sheet,
)
from pal_mjlab.tasks.manipulation.eurobox.surface import (
  BLUES,
  WEARS,
  label,
  plastic,
)

_BOX = mujoco.mjtGeom.mjGEOM_BOX
_FRICTION = 0.3
"""Of polypropylene on steel, by a maker of it. An estimate for wood and cardboard."""


def eurobox_weight(height: float) -> float:
  """Kilograms, from the listed weights of three 600 x 400 mm boxes of one maker.

  Mecalux gives none. Two other makers list 1.7 kg at 220 mm, with a flat base. Over 320 mm
  the line goes on straight: others list 2.75 to 4.15 kg at 420 mm.
  """
  return float(np.interp(height, [0.12, 0.22, 0.32, 0.42], [1.404, 2.136, 2.51, 2.88]))


def eurobox_spec(
  height: float = 0.24, design: Design = "ribbed", with_label: bool = True
) -> mujoco.MjSpec:
  """One crate that can be moved. Its origin is the middle of its underside.

  Its shapes to touch have the priority of the grippers, so that it slides on any table as
  plastic does, while the fingers keep their own friction on it.
  """
  spec = mujoco.MjSpec()
  add_materials(spec, height, design)
  body = spec.worldbody.add_body(name="eurobox")
  body.add_freejoint()
  _add_mesh(
    spec, body, "eurobox", crate_mesh(height, design), sheet(height, design).size
  )
  if with_label:
    _add_mesh(spec, body, "label", label_mesh(height, design), (1, 1))
  spec.geom("eurobox").mass = eurobox_weight(height)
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


def add_materials(spec: mujoco.MjSpec, height: float, design: Design) -> None:
  """The crate wears "plastic" and "label". The others are what `randomize_look` may choose
  from: "plastic_<blue>_<wear>" and "label_<number>"."""
  roles = mujoco.mjtTextureRole
  for wear, amount in enumerate(WEARS):
    for kind, image in plastic(height, design, amount).items():
      add_texture(spec, f"plastic_{wear}_{kind}", image, colour="colour" in kind)

  def add_plastic(name: str, blue: int, wear: int) -> None:
    material = spec.add_material(name=name, rgba=[1, 1, 1, 1], roughness=1, metallic=0)
    material.textures[roles.mjTEXROLE_RGB] = f"plastic_{wear}_colour_{blue}"
    material.textures[roles.mjTEXROLE_NORMAL] = f"plastic_{wear}_normal"
    material.textures[roles.mjTEXROLE_ORM] = f"plastic_{wear}_orm"

  add_plastic("plastic", 0, 1)
  for blue, wear in np.ndindex(len(BLUES), len(WEARS)):
    add_plastic(f"plastic_{blue}_{wear}", blue, wear)

  for number in range(3):
    add_texture(spec, f"label_{number}", label(number), colour=True)
  for name in ("label", "label_0", "label_1", "label_2"):
    material = spec.add_material(
      name=name, rgba=[1, 1, 1, 1], roughness=0.6, metallic=0
    )
    material.textures[roles.mjTEXROLE_RGB] = name if name[-1].isdigit() else "label_0"


def _add_mesh(
  spec: mujoco.MjSpec,
  body: mujoco.MjsBody,
  name: str,
  shape: Mesh,
  size: tuple[float, float],
) -> None:
  """Something to see and not to touch, in the material of its name."""
  mesh = spec.add_mesh(name=name)
  mesh.uservert = shape.points.ravel()
  mesh.userface = shape.faces.ravel()
  mesh.usernormal = shape.normals.ravel()
  mesh.userfacenormal = shape.normal_faces.ravel()
  mesh.usertexcoord = (shape.places / size).ravel()
  mesh.userfacetexcoord = shape.place_faces.ravel()
  # The weight is spread over the surface, as in anything with walls of one thickness.
  mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
  body.add_geom(
    name=name,
    type=mujoco.mjtGeom.mjGEOM_MESH,
    meshname=name,
    material="plastic" if name == "eurobox" else name,
    mass=0,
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
  # The foot has round corners, which these would stick out of if they were any wider.
  x, y = INNER_LENGTH / 2, INNER_WIDTH / 2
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
