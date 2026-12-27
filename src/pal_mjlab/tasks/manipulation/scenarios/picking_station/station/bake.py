"""Prepares the station for simulation: few meshes, all on one sheet of texture.

    python -m pal_mjlab.tasks.manipulation.scenarios.picking_station.station.bake        # writes all of assets/ but the wood

Run it after any change of measurements.yaml, shape.py or surface.py. It needs scipy and
yaml, which the station itself does not.

The renderer of the simulation knows no light that comes back from other surfaces, and
no corners that get little of it. So the share of the hall's light that reaches each
place is found here, by casting rays, and goes into the texture. What nobody can see is
left out.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
import yaml
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates

from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.geometry import (
  normals,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.measures import (
  FILE,
  measures,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.shape import (
  Part,
  station_parts,
)
from pal_mjlab.tasks.manipulation.scenarios.picking_station.station.surface import (
  LOOKS,
  UNLIT,
  decoded,
  encoded,
  sticker,
  textures,
)

HERE = Path(__file__).resolve().parent.parent
ASSETS = HERE / "assets"
SHEET, LIGHT_SHEET = 2048, 512
"""Texels along each side, of the station's sheet and of that of its six lights."""
GROUPS = {
  "wood": ("wood", "joint"),
  "grey": ("grey", "trim", "trim_edge"),
  "blue": ("blue",),
  "platform": (
    "foam",
    "foam_worn",
    "aluminium",
    "aluminium_dark",
    "platform_blue",
    "post",
  ),
  "glow": ("led", "ring", "ring_face", "screen", "lamp_blue", "lamp_green"),
}
"""Materials that the simulation can tint one by one, by what they are made of. The rest
are "details". Only "bodywork" and the platform are split like this."""
BRIGHTEST = 2.2
"""The emission of the material that glows. Its texture is a share of this."""
_BOUNCED = 0.2
"""The share of the missing light that comes back from what is in the way."""
_FINE = {
  "ring_face": 1300,
  "ring": 700,
  "two_buttons": 1300,
  "screen": 800,
  "ramp": 520,
  "trim": 520,
  "wood": 480,
  "rail_blue": 300,
  "belt": 300,
  "black": 200,
  "trim_edge": 220,
  "glass": 330,
  "foam": 200,
  "foam_worn": 260,
  "pad": 160,
  "logo": 120,
  "led": 120,
  "dark": 60,
}
"""Texels per metre. Others get 130."""


def group_of(part: Part) -> str:
  if part.name.startswith("light_"):
    return part.name.rsplit("_", 1)[0]
  group = next((g for g, names in GROUPS.items() if part.material in names), "details")
  if part.body in ("ramp", "screen") and group != "glow":
    return "details"
  return group


class Corners:
  """All triangles of the station at once."""

  def __init__(self, parts: list[Part]) -> None:
    self.parts = parts
    self.points = np.concatenate(
      [p.mesh.points[p.mesh.faces] for p in parts]
    )  # (m, 3, 3)
    self.normals = np.concatenate([normals(p.mesh) for p in parts])
    self.places = np.concatenate([p.mesh.places for p in parts])
    self.part = np.concatenate(
      [np.full(len(p.mesh.faces), i) for i, p in enumerate(parts)]
    )

  def keep(self, which: np.ndarray) -> None:
    for name in ("points", "normals", "places", "part"):
      setattr(self, name, getattr(self, name)[which])


class Rays:
  """How much of the hall each place sees."""

  def __init__(self, corners: Corners, rays: int = 64) -> None:
    spec = mujoco.MjSpec()
    mesh = spec.add_mesh(name="all")
    mesh.uservert = corners.points.reshape(-1).astype(np.float32)
    mesh.userface = np.arange(3 * len(corners.points), dtype=np.int32)
    mesh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.worldbody.add_geom(
      type=mujoco.mjtGeom.mjGEOM_MESH, meshname="all", contype=0, conaffinity=0
    )
    self.model = spec.compile()
    self.data = mujoco.MjData(self.model)
    mujoco.mj_forward(self.model, self.data)
    k = np.arange(rays) + 0.5
    r, a = np.sqrt(k / rays), np.pi * (1 + 5**0.5) * k
    self.local = np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r**2)], 1)

  def open_sky(
    self, points: np.ndarray, normal: np.ndarray, seed: int = 0
  ) -> np.ndarray:
    rng = np.random.default_rng(seed)
    turn = rng.uniform(0, 2 * np.pi, len(points))
    helper = np.where(np.abs(normal[:, 2:]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    a = np.cross(helper, normal)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(normal, a)
    c, s = np.cos(turn)[:, None], np.sin(turn)[:, None]
    a, b = c * a + s * b, c * b - s * a
    start = points + 0.0012 * normal
    out = np.empty(len(points))
    n = len(self.local)

    def work(chunk):
      data = mujoco.MjData(self.model)
      mujoco.mj_forward(self.model, data)
      geom, dist = np.zeros(n, np.int32), np.zeros(n)
      for i in chunk:
        ways = self.local @ np.stack([a[i], b[i], normal[i]])
        mujoco.mj_multiRay(
          self.model,
          data,
          start[i],
          ways.ravel(),
          None,
          1,
          -1,
          geom,
          dist,
          None,
          n,
          mujoco.mjMAXVAL,
        )
        out[i] = np.mean(dist < 0)

    with ThreadPoolExecutor(8) as pool:
      list(pool.map(work, np.array_split(np.arange(len(points)), 64)))
    return out


def charts(corners: Corners) -> np.ndarray:
  """The number of the flat piece each triangle belongs to: neighbours that share an
  edge both in space and on their texture."""
  m = len(corners.points)
  spot = np.concatenate([corners.points, corners.places], -1).reshape(-1, 5).round(5)
  spot = np.column_stack([spot, np.repeat(corners.part, 3)])
  _, number = np.unique(spot, axis=0, return_inverse=True)
  number = number.reshape(m, 3)
  root = np.arange(m)

  def find(i):
    while root[i] != i:
      root[i] = root[root[i]]
      i = root[i]
    return i

  seen = {}
  flat = np.cross(
    corners.points[:, 1] - corners.points[:, 0],
    corners.points[:, 2] - corners.points[:, 0],
  )
  flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-20)
  for i in range(m):
    for a, b in ((0, 1), (1, 2), (2, 0)):
      key = tuple(sorted((number[i, a], number[i, b])))
      if key in seen:
        j = seen[key]
        if flat[i] @ flat[j] > 0.3:
          root[find(i)] = find(j)
      else:
        seen[key] = i
  return np.unique([find(i) for i in range(m)], return_inverse=True)[1]


def lay_out(
  corners: Corners, chart: np.ndarray, density: np.ndarray, share: float, side: int
):
  """Where on the sheet every corner goes, texels (m, 3, 2); None if it does not fit."""
  count = chart.max() + 1
  sizes, spots = np.zeros((count, 2)), np.zeros_like(corners.places)
  order_faces = np.argsort(chart, kind="stable")
  splits = np.split(order_faces, np.cumsum(np.bincount(chart))[:-1])
  for c, faces in enumerate(splits):
    q, x = corners.places[faces], corners.points[faces]
    dq, dx = np.roll(q, -1, 1) - q, np.roll(x, -1, 1) - x
    long = (dx**2).sum(-1).ravel()
    if np.ptp(q.reshape(-1, 2), 0).min() < 1e-9:  # no texture: a dot will do
      scale = np.zeros(2)
    else:
      scale = np.sqrt(
        np.maximum(np.linalg.lstsq(dq.reshape(-1, 2) ** 2, long, rcond=None)[0], 1e-12)
      )
      scale = np.where(scale < 1e-3, 1.0, scale)
    per = density[faces[0]] * share
    low = q.reshape(-1, 2).min(0)
    size = np.ptp(q.reshape(-1, 2), 0) * scale * per
    shrink = np.minimum(1, (side - 12) / np.maximum(size, 1))
    size = size * shrink
    spots[faces] = (q - low) * scale * per * shrink
    if size[1] > size[0]:  # lying pieces waste less
      spots[faces] = spots[faces][..., ::-1]
      size = size[::-1]
    sizes[c] = np.ceil(size) + 5
  x = y = shelf = 0
  corner = np.zeros((count, 2))
  for c in np.lexsort((-sizes[:, 0], -sizes[:, 1])):
    if x + sizes[c, 0] > side:
      x, y, shelf = 0, y + shelf, 0
    corner[c] = x, y
    x, shelf = x + sizes[c, 0], max(shelf, sizes[c, 1])
  if y + shelf > side:
    return None
  return spots + corner[chart][:, None] + 2.5


def paint_faces(spots: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
  """For every texel, the triangle that covers it (-1: none) and where in it, (h, w,
  3)."""
  face = np.full((side, side), -1)
  inside = np.full((side, side), -np.inf)
  where = np.zeros((side, side, 3))
  for i, t in enumerate(spots):
    low = np.maximum(np.floor(t.min(0) - 1.5).astype(int), 0)
    high = np.minimum(np.ceil(t.max(0) + 1.5).astype(int), side - 1)
    u, v = np.meshgrid(
      np.arange(low[0], high[0] + 1) + 0.5, np.arange(low[1], high[1] + 1) + 0.5
    )
    e1, e2 = t[1] - t[0], t[2] - t[0]
    area = e1[0] * e2[1] - e1[1] * e2[0]
    if abs(area) < 1e-9:
      continue
    du, dv = u - t[0, 0], v - t[0, 1]
    b = (du * e2[1] - dv * e2[0]) / area
    c = (dv * e1[0] - du * e1[1]) / area
    w = np.stack([1 - b - c, b, c], -1)
    sides = np.array(
      [np.linalg.norm(t[2] - t[1]), np.linalg.norm(e2), np.linalg.norm(e1)]
    )
    depth = (w * abs(area) / np.maximum(sides, 1e-9)).min(
      -1
    )  # texels from the nearest side
    box = np.s_[low[1] : high[1] + 1, low[0] : high[0] + 1]
    better = (depth > -0.75) & (depth > inside[box])
    inside[box] = np.where(better, depth, inside[box])
    face[box] = np.where(better, i, face[box])
    where[box][better] = w[better]
  return face, where


def main() -> None:
  read_measurements()
  Image.fromarray(sticker(128)["colour"]).save(ASSETS / "sticker.png", optimize=True)
  parts = station_parts()
  corners = Corners(parts)
  rays = Rays(corners)
  before = len(corners.points)
  corners.keep(can_be_seen(corners))
  print(f"{before} triangles, {len(corners.points)} can be seen")
  names = np.array([group_of(p) for p in parts])[corners.part]
  light = np.char.startswith(names, "light_")
  arrays, about = {}, {}
  for sheet, mine, side in (("station", ~light, SHEET), ("light", light, LIGHT_SHEET)):
    some = Corners(parts)
    for kind in ("points", "normals", "places", "part"):
      setattr(some, kind, getattr(corners, kind)[mine])
    spots = bake(some, rays, sheet, side)
    collect(some, names[mine], spots / side, arrays, about)
  np.savez_compressed(ASSETS / "station.npz", **arrays)
  (ASSETS / "station.json").write_text(json.dumps(about, indent=1) + "\n")
  counts = {name: entry["triangles"] for name, entry in about.items()}
  print(counts, sum(counts.values()))


def read_measurements() -> None:
  """The bare values of measurements.yaml, for `measures`."""
  groups = yaml.safe_load((HERE / "measurements.yaml").read_text())
  values = {
    group: {name: entry["value"] for name, entry in entries.items()}
    for group, entries in groups.items()
    if isinstance(entries, dict)
  }
  FILE.write_text(json.dumps(values, indent=1) + "\n")
  measures.cache_clear()


def can_be_seen(corners: Corners) -> np.ndarray:
  """Which triangles see anything of the hall."""
  a, b = (
    corners.points[:, 1] - corners.points[:, 0],
    corners.points[:, 2] - corners.points[:, 0],
  )
  flat = np.cross(a, b)
  area = np.linalg.norm(flat, axis=1) / 2
  flat /= np.maximum(2 * area[:, None], 1e-20)
  longest = np.linalg.norm(corners.points - np.roll(corners.points, 1, 1), axis=2).max(
    1
  )
  # Large and long ones may be hidden only in part.
  count = np.clip(np.maximum(area / 0.0007, longest / 0.012), 4, 600).astype(int)
  of = np.repeat(np.arange(len(count)), count)
  a, b = np.random.default_rng(0).random((2, len(of)))
  a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
  spots = np.einsum("nc,ncd->nd", np.stack([1 - a - b, a, b], 1), corners.points[of])
  seen = np.zeros(len(count))
  np.maximum.at(seen, of, Rays(corners, 24).open_sky(spots, flat[of]))
  return seen > 0


def bake(corners: Corners, rays: Rays, name: str, side: int) -> np.ndarray:
  """Paints one sheet of texture, `side` texels wide. Returns where every corner is on
  it."""
  parts = corners.parts
  material = np.array([p.material for p in parts])[corners.part]
  density = np.array([_FINE.get(kind, 130) for kind in material], float)
  chart = charts(corners)
  share = 1.6
  while (sheet := lay_out(corners, chart, density, share, side)) is None:
    share *= 0.96
  face, where = paint_faces(sheet, side)
  bare = np.setdiff1d(chart, chart[np.unique(face[face >= 0])])
  if len(bare):
    names = {parts[corners.part[chart == c][0]].name for c in bare}
    raise RuntimeError(f"no texels for {sorted(names)}")
  covered = face >= 0
  print(
    f"{name}: {chart.max() + 1} pieces, {share:.2f} times the wanted texels, "
    f"{covered.mean():.0%} used"
  )
  f, w = face[covered], where[covered]

  def blend(values):
    return np.einsum("nc,ncd->nd", w, values[f])

  points, places, normal = map(blend, (corners.points, corners.places, corners.normals))
  normal /= np.linalg.norm(normal, axis=1, keepdims=True)

  # The light that arrives, on a coarser grid of places, and smoothed within each piece.
  v, u = np.nonzero(covered)
  step = np.clip((0.018 * density[f] * share).round().astype(int), 1, 12)
  some = (u % step == 0) & (v % step == 0)
  missed = np.setdiff1d(chart[f], chart[f][some])
  if len(missed):  # pieces smaller than the grid
    some |= np.isin(chart[f], missed) & (u % 3 == 0)
  piece = np.where(covered, chart[face], -1)
  open_sky = _spread(
    piece, v, u, some, rays.open_sky(points[some], normal[some], 1), step
  )

  colour, rough, metal, glow = paint(material[f], places, LOOKS)
  # What sees little of the hall must not mirror its lamps.
  rough += np.clip(1 - 1.6 * open_sky, 0, 1) * (1 - rough)
  shade = open_sky + _BOUNCED * (1 - open_sky)
  images = {
    "colour": encoded(colour),
    "orm": np.stack([shade, rough, metal], 1),
    "glow": encoded(glow),
  }
  if name == "light":
    images["off"] = encoded(paint(material[f], places, LOOKS | UNLIT)[0])
  gaps = distance_transform_edt(~covered, return_distances=False, return_indices=True)
  for kind, values in images.items():
    image = np.zeros((side, side, 3))
    image[covered] = values
    image = image[gaps[0], gaps[1]]  # spreads over the gaps between pieces
    Image.fromarray(np.uint8(image * 255 + 0.5)).save(
      ASSETS / f"{name}_{kind}.png", optimize=True
    )
  return sheet


def paint(material: np.ndarray, places: np.ndarray, looks: dict):
  """Colour, roughness, metalness and what glows, at places (n, 2) on these
  materials."""
  maps = textures()
  count = len(material)
  colour, glow = np.zeros((count, 3)), np.zeros((count, 3))
  rough, metal = np.zeros(count), np.zeros(count)
  for name in np.unique(material):
    mine, look = material == name, looks[name]
    colour[mine], rough[mine], metal[mine] = look.colour, look.roughness, look.metallic
    # From where the robot stands, the weave of the knee pads would only shimmer.
    source = maps.get(look.texture or "", {}) if name != "pad" else {}
    if "colour" in source:
      q = places[mine] / (look.metres or 1)
      picture = decoded(source["colour"] / 255.0)
      colour[mine] = _sampled(picture, q, wrap=bool(look.metres))
      if "roughness" in source:
        picture = source["roughness"][..., :1] / 255.0
        rough[mine] = _sampled(picture, q, wrap=bool(look.metres))[:, 0]
    if look.emission:
      glow[mine] = colour[mine] * look.emission / BRIGHTEST
      colour[mine] *= 0.1
  return colour, rough, metal, glow


def collect(
  corners: Corners, group: np.ndarray, places: np.ndarray, arrays: dict, about: dict
) -> None:
  """Few meshes: one for each body and group. Rows of texture count from the top, as
  MuJoCo's."""
  parts = corners.parts
  body_of = np.array([p.body for p in parts])[corners.part]
  for body in dict.fromkeys(p.body for p in parts):
    for name in dict.fromkeys(group[body_of == body]):
      mine = (body_of == body) & (group == name)
      key = name if name.startswith("light_") else f"{body}_{name}"
      kinds = {"points": corners.points, "normals": corners.normals, "places": places}
      for kind, values in kinds.items():
        flat = values[mine].reshape(-1, values.shape[-1]).round(6)
        unique, numbers = np.unique(flat, axis=0, return_inverse=True)
        arrays[f"{key}/{kind}"] = unique.astype(np.float32)
        arrays[f"{key}/{kind}_faces"] = numbers.reshape(-1, 3).astype(np.int32)
      about[key] = {"body": body, "material": name, "triangles": int(mine.sum())}


def _sampled(image: np.ndarray, q: np.ndarray, wrap: bool) -> np.ndarray:
  """The image at places (n, 2): to the right and up, 1 is once across."""
  h, w = image.shape[:2]
  at = [(1 - q[:, 1]) * h - 0.5, q[:, 0] * w - 0.5]
  mode = "grid-wrap" if wrap else "nearest"
  return np.stack(
    [
      map_coordinates(image[..., k], at, order=1, mode=mode)
      for k in range(image.shape[-1])
    ],
    -1,
  )


def _spread(piece, v, u, some, values, step) -> np.ndarray:
  """Values known at some texels, at all texels, without mixing pieces."""
  out = np.zeros(len(v))
  known = np.zeros(len(v))
  known[some] = values
  numbers = piece[v, u]
  order = np.argsort(numbers, kind="stable")
  for mine in np.split(order, np.cumsum(np.bincount(numbers))[:-1]):
    if not len(mine):
      continue
    vv, uu = v[mine] - v[mine].min(), u[mine] - u[mine].min()
    mask, value = (
      np.zeros((vv.max() + 1, uu.max() + 1)),
      np.zeros((vv.max() + 1, uu.max() + 1)),
    )
    mask[vv, uu], value[vv, uu] = some[mine], known[mine] * some[mine]
    if not mask.any():
      out[mine] = 1.0
      continue
    sigma = 0.9 * step[mine[0]]
    total, weight = (
      gaussian_filter(value, sigma, mode="constant"),
      gaussian_filter(mask, sigma, mode="constant"),
    )
    thin = weight < 1e-6
    if thin.any():
      near = distance_transform_edt(thin, return_distances=False, return_indices=True)
      total, weight = total[near[0], near[1]], weight[near[0], near[1]]
    out[mine] = (total / weight)[vv, uu]
  return np.clip(out, 0, 1)


if __name__ == "__main__":
  main()
