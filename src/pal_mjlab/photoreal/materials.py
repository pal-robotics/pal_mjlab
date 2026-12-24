"""What robot, tables and objects are made of. None of it changes the physics."""

import json
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from pal_mjlab.photoreal.cubemap import linear_to_srgb

_GROUPS = (0, 1, 2)
"""Of the geoms that are drawn."""
_PREFIX = "photoreal_"


@dataclass(frozen=True)
class SurfaceCfg:
  colour: tuple[float, float, float]
  """Linear, the share of light that it gives back."""
  roughness: float
  metallic: float = 0.0
  worn: bool = True
  """Whether it is a little uneven, like anything that is used."""


# Kangaroo is matt black all over, about as dark as in PAL's own photographs.
_SHELL = SurfaceCfg((0.024, 0.023, 0.023), roughness=0.5)
_ANODISED = SurfaceCfg((0.02, 0.02, 0.021), roughness=0.4)
_PRINTED = SurfaceCfg((0.018, 0.018, 0.018), roughness=0.6)
_RUBBER = SurfaceCfg((0.015, 0.015, 0.015), roughness=0.9)

_PARTS = {
  _SHELL: (
    *("base_link_with_pelvis", "pelvis_base_link", "torso_link"),
    *(f"arm{i}_link" for i in range(1, 8)),
    *("leg_left_3_link", "leg_right_3_link", "leg_femur_link", "leg_tibia_link"),
  ),
  _ANODISED: (
    *("handle", "pelvis_1_link", "pelvis_2_link", "arm_base_link"),
    *(f"leg_{side}_{i}_link" for side in ("left", "right") for i in (1, 2)),
    *("leg_6_link", "outer_finger", "inner_finger"),
  ),
  _PRINTED: ("base_link_tc",),
  _RUBBER: ("fingertip", "leg_7_link"),
}


def robot_material(mesh_name: str) -> SurfaceCfg:
  """What a part of Kangaroo is made of, by the name of its mesh."""
  for surface, names in _PARTS.items():
    if mesh_name in names:
      return surface
  raise KeyError(f"'{mesh_name}' is not a part of Kangaroo that photoreal knows")


def dress(spec: mujoco.MjSpec) -> None:
  """Give every drawn part of a robot its material.

  The meshes come without texture coordinates. Each triangle gets them from the side that it
  faces most, in metres, so that a texture moves with its part.
  """
  image = _wear()
  names = {}
  for number, surface in enumerate(_PARTS):
    names[surface] = f"{_PREFIX}{number}"
    material = spec.add_material(
      name=names[surface],
      rgba=[*(c / _MEAN_WEAR for c in surface.colour), 1],
      roughness=min(1.0, surface.roughness / _MEAN_WEAR),
      metallic=surface.metallic,
      specular=0.5,
      texrepeat=[1 / _WEAR_METRES] * 2,
    )
    if surface.worn:
      # A copy for each material. mjlab's viewer draws the parts of a body that share a
      # texture as one mesh, and garbles the texture if their materials differ.
      wear = f"{names[surface]}_wear"
      add_texture(spec, wear, image)
      for role in (mujoco.mjtTextureRole.mjTEXROLE_RGB, _ROUGHNESS):
        material.textures[role] = wear

  used = set()
  for geom in spec.geoms:
    if geom.group not in _GROUPS:
      continue
    surface = _ANODISED
    if geom.type == mujoco.mjtGeom.mjGEOM_MESH:
      surface = robot_material(geom.meshname)
      used.add(geom.meshname)
    geom.material = names[surface]
    geom.rgba = [0.5, 0.5, 0.5, 1]  # MuJoCo's default: the material's colour counts
  for name in used:
    _unfold(spec, spec.mesh(name))


def for_plain_pictures(model: mujoco.MjModel) -> None:
  """Give a dressed robot colours for MuJoCo's own renderer.

  It takes them as they are on a screen, not as shares of light, and shows the wear, which
  is for our camera, as stains.
  """
  for number, surface in enumerate(_PARTS):
    for material in range(model.nmat):
      if model.material(material).name.split("/")[-1] == f"{_PREFIX}{number}":
        model.mat_texid[material] = -1
        model.mat_rgba[material, :3] = linear_to_srgb(np.array(surface.colour))


def add_library(
  spec: mujoco.MjSpec, folder: Path
) -> tuple[dict[str, list[str]], list[str]]:
  """Add the materials of a folder of textures to a scene, for tables and objects to wear.

  Every material is a folder with colour.png, and normal.png and roughness.png if it has them.
  library.json says what it suits ("for"), how wide one repeat of it is ("metres"), for bare
  metal, "metallic", and, for what is sold in any colour, "dyed".

  Returns:
    For each use, such as "table", the names of the materials that suit it; and the names of
    those that come in any colour.
  """
  uses: dict[str, list[str]] = {}
  dyed = []
  library = json.loads((folder / "library.json").read_text())
  for name, about in library.items():
    if name.startswith("_"):
      continue
    material = spec.add_material(
      name=_PREFIX + name,
      rgba=[1, 1, 1, 1],
      roughness=1.0,
      metallic=about.get("metallic", 0.0),
      specular=0.5,
      texuniform=True,  # by the metre, whatever the size of the object
      texrepeat=[1 / about["metres"]] * 2,
    )
    for file, role in _MAPS.items():
      path = folder / name / f"{file}.png"
      if path.exists():
        texture = f"{_PREFIX}{name}_{file}"
        add_texture(spec, texture, np.asarray(Image.open(path)), file == "colour")
        material.textures[role] = texture
    for use in about["for"]:
      uses.setdefault(use, []).append(material.name)
    if about.get("dyed"):
      dyed.append(material.name)
  return uses, dyed


def add_texture(
  spec: mujoco.MjSpec, name: str, image: np.ndarray, colour: bool = False
) -> None:
  if image.ndim == 2:
    image = image[..., None].repeat(3, -1)
  space = mujoco.mjtColorSpace
  texture = spec.add_texture(
    name=name,
    type=mujoco.mjtTexture.mjTEXTURE_2D,
    colorspace=space.mjCOLORSPACE_SRGB if colour else space.mjCOLORSPACE_LINEAR,
    width=image.shape[1],
    height=image.shape[0],
    nchannel=3,
  )
  texture.data = np.ascontiguousarray(image, np.uint8).tobytes()


_ROUGHNESS = mujoco.mjtTextureRole.mjTEXROLE_ROUGHNESS
_MAPS = {
  "colour": mujoco.mjtTextureRole.mjTEXROLE_RGB,
  "normal": mujoco.mjtTextureRole.mjTEXROLE_NORMAL,
  "roughness": _ROUGHNESS,
}
_WEAR_METRES = 0.3
_MEAN_WEAR = 0.8


def _wear() -> np.ndarray:
  """Soft stains and fine grain, (256, 256) uint8, that repeat without a seam."""
  rng, size = np.random.default_rng(0), 256
  across = np.fft.fftfreq(size) * size
  waves = np.hypot(across[:, None], across[None])
  noise = np.fft.fft2(rng.normal(size=(size, size)))
  soft, fine = (
    np.fft.ifft2(noise * np.exp(-((waves - at) ** 2) / (2 * wide**2))).real
    for at, wide in ((0, 5), (40, 15))
  )
  mixed = 0.09 * soft / soft.std() + 0.03 * fine / fine.std()
  return np.uint8(255 * np.clip(_MEAN_WEAR + mixed - mixed.mean(), 0, 1))


def _unfold(spec: mujoco.MjSpec, mesh: mujoco.MjsMesh) -> None:
  """Texture coordinates for a mesh, in metres."""
  alone = mujoco.MjSpec()
  alone.assets, alone.meshdir = spec.assets, spec.meshdir
  alone.modelfiledir = spec.modelfiledir
  alone.add_mesh(name="mesh", file=mesh.file, scale=mesh.scale)
  alone.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="mesh")
  model = alone.compile()
  corners = model.mesh_vert[model.mesh_face]  # (faces, 3, 3)
  across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
  side = np.abs(across).argmax(1)
  flat = np.stack([(side + 1) % 3, (side + 2) % 3], 1)
  points = np.take_along_axis(corners, flat[:, None].repeat(3, 1), 2)
  mesh.usertexcoord = points.reshape(-1).astype(np.float32)
  mesh.userfacetexcoord = np.arange(3 * len(corners), dtype=np.int32)
