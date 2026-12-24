"""What the robot is made of, and that looks do not change the physics."""

import json
import re

import mujoco
import numpy as np
import pytest
import warp as wp
from PIL import Image

pytest.importorskip("mujoco_warp", minversion="4.2")

import mujoco_warp as mjwarp
import torch
from mjlab.scene import Scene
from mjviser.conversions import group_geoms_by_visual_compat, merge_geoms
from pal_mjlab.photoreal import materials
from pal_mjlab.photoreal.camera_mount import CameraMount
from pal_mjlab.photoreal.demo_scene import manipulation_scene_cfg
from pal_mjlab.photoreal.materials import (
  add_library,
  dress,
  for_plain_pictures,
  robot_material,
)
from pal_mjlab.robots import get_kangaroo_moving_grippers_robot_cfg

DEVICE = "cuda:0"
needs_gpu = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")
_LOOKS = {"geom_matid", "geom_rgba", "names", "name_geomadr", "text_data"}


def _bare_robot() -> mujoco.MjSpec:
  return get_kangaroo_moving_grippers_robot_cfg().spec_fn()


def _compiled(spec_fn) -> mujoco.MjModel:
  """The robot alone in a scene, since its contact pairs need mjlab's ground."""
  cfg = manipulation_scene_cfg(1)
  cfg.entities = {"robot": cfg.entities["robot"]}
  cfg.entities["robot"].spec_fn = spec_fn
  return Scene(cfg, "cpu").compile()


def _dressed() -> mujoco.MjSpec:
  spec = _bare_robot()
  dress(spec)
  return spec


def test_every_drawn_part_is_made_of_something() -> None:
  model = _compiled(_dressed)
  drawn = np.flatnonzero(model.geom_group < 3)
  parts = [model.material(model.geom_matid[g]).name for g in drawn]

  assert (model.geom_matid[drawn] >= 0).all()
  assert all("photoreal" in part for part in parts)
  # Kangaroo is black, its fingers too.
  assert model.mat_rgba[model.geom_matid[drawn], :3].max() < 0.05


def test_the_viewer_shows_every_part_as_black() -> None:
  model = _compiled(_dressed)
  for body in range(model.nbody):
    drawn = np.flatnonzero((model.geom_bodyid == body) & (model.geom_group < 3))
    for geoms in group_geoms_by_visual_compat(model, drawn.tolist()):
      visual = merge_geoms(model, geoms).visual
      if visual.kind == "texture":
        tint = visual.material.baseColorFactor  # None if the texture has it already
        shown = np.asarray(visual.material.baseColorTexture)[..., :3] / 255
        shown = shown * (1 if tint is None else tint[:3] / 255)
      else:
        shown = visual.vertex_colors[:, :3] / 255
      assert shown.max() < 0.05, model.body(body).name


def test_plain_pictures_show_an_even_dark_grey() -> None:
  model = _compiled(_dressed)
  for_plain_pictures(model)

  drawn = np.flatnonzero(model.geom_group < 3)
  used = np.unique(model.geom_matid[drawn])
  assert (model.mat_texid[used] < 0).all(), "the wear shows as stains"
  shown = model.mat_rgba[used, :3]
  assert shown.min() > 0.1 and shown.max() < 0.2  # 0.015 to 0.024 of the light


def test_unknown_parts_are_named() -> None:
  with pytest.raises(KeyError, match="left_wing"):
    robot_material("left_wing")


def test_looks_leave_the_physics_alone() -> None:
  before, after = _compiled(_bare_robot), _compiled(_dressed)
  names = [n for n in dir(before) if not n.startswith("_")]
  same = [n for n in names if n.startswith(("body_", "geom_", "jnt_", "dof_", "pair_"))]
  same += [n for n in names if n.startswith(("actuator_", "exclude_", "eq_"))]
  same += ["mesh_vert", "mesh_face", "mesh_pos", "mesh_quat", "qpos0"]

  assert len(same) > 80
  for name in same:
    if name not in _LOOKS:
      a, b = getattr(before, name), getattr(after, name)
      if isinstance(a, np.ndarray):
        assert np.array_equal(a, b), name


def _forearm(monkeypatch, bent: float, pattern=None) -> tuple[np.ndarray, np.ndarray]:
  """The forearm filmed by a camera fixed to it, in white light, as (light, coverage)."""
  pytest.importorskip("raywarp")
  from pal_mjlab.photoreal.foreground import RaywarpForeground

  if pattern is not None:
    monkeypatch.setattr(materials, "_wear", lambda: pattern)
  spec = _dressed() if pattern is not None else _bare_robot()
  for geom in spec.geoms:
    if geom.meshname != "arm5_link":
      geom.group = 4
  for exclude in list(spec.excludes):  # some name mjlab's ground
    spec.delete(exclude)
  mount = CameraMount(
    "at_arm", "arm_left_5_link", (0.5, 0, 0), (0.5, 0.5, 0.5, 0.5), 40.0, 96, 96
  )
  mount.add_to(spec)
  mj_model = spec.compile()
  mj_data = mujoco.MjData(mj_model)
  mj_data.joint("arm_left_4_joint").qpos = bent
  mujoco.mj_forward(mj_model, mj_data)
  with wp.ScopedDevice(DEVICE):
    model = mjwarp.put_model(mj_model)
    data = mjwarp.put_data(mj_model, mj_data)
    white = np.ones((32, 64, 3), np.float32)
    film = RaywarpForeground(mj_model, model, data, mount, [(white, None)])
    film.draw(wp.zeros(1, dtype=wp.int32))
  return film.linear.numpy()[0], film.coverage.numpy()[0]


@needs_gpu
def test_texture_shows_on_a_mesh_and_moves_with_it(monkeypatch) -> None:
  checks = np.uint8(np.indices((64, 64)).sum(0) // 8 % 2 * 200 + 40)
  plain, there = _forearm(monkeypatch, 0.0)
  checked, _ = _forearm(monkeypatch, 0.0, checks)
  bent, _ = _forearm(monkeypatch, np.radians(30), checks)
  arm = there == 1
  contrast = [image[arm].std() / image[arm].mean() for image in (plain, checked)]

  assert arm.sum() > 500
  assert contrast[0] < 0.1 and contrast[1] > 0.15
  assert np.abs(bent - checked)[arm].mean() < 0.05 * checked[arm].mean()


@needs_gpu
def test_each_environment_can_have_its_own_materials(tmp_path) -> None:
  pytest.importorskip("raywarp")
  from pal_mjlab.photoreal.foreground import RaywarpForeground

  checks = np.uint8(np.indices((64, 64)).sum(0) // 32 % 2 * 255)[..., None].repeat(
    3, -1
  )
  library = {"_source": "made up"}
  for name, tint in {"red": [1, 0, 0], "blue": [0, 0, 1]}.items():
    (tmp_path / name).mkdir()
    Image.fromarray(np.uint8(checks * tint)).save(tmp_path / name / "colour.png")
    library[name] = {"for": ["table"], "metres": 0.4, "dyed": name == "blue"}
  (tmp_path / "library.json").write_text(json.dumps(library))

  spec = mujoco.MjSpec()
  uses, dyed = add_library(spec, tmp_path)
  spec.add_material(name="matt", rgba=[1, 1, 1, 1], roughness=1, specular=0)
  spec.add_material(name="unused glass", rgba=[1, 1, 1, 0.2])
  spec.worldbody.add_geom(
    type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.4, 0.1], material="matt"
  )
  mount = CameraMount("top", "world", (0, 0, 3), (1, 0, 0, 0), 20.0, 64, 64)
  mount.add_to(spec)
  mj_model = spec.compile()
  mj_data = mujoco.MjData(mj_model)
  mujoco.mj_forward(mj_model, mj_data)
  with wp.ScopedDevice(DEVICE):
    model = mjwarp.put_model(mj_model)
    data = mjwarp.put_data(mj_model, mj_data, nworld=3)
    white = np.ones((32, 64, 3), np.float32)
    film = RaywarpForeground(mj_model, model, data, mount, [(white, None)])
    ids = [mj_model.material(name).id for name in uses["table"]]
    film.set_materials(
      torch.tensor([0, 2], device=DEVICE),
      torch.tensor([mj_model.material("matt").id], device=DEVICE),
      torch.tensor([[ids[0]], [ids[1]]], device=DEVICE),
    )
    film.draw(wp.array([0, 1, 2], dtype=wp.int32))
  # Drawing see-through things is slower, and here there are none.
  assert re.search(r"transparency +off", str(film._renderer.explain()))
  red, plain, blue = film.linear.numpy()[:, 16:48, 16:48]

  assert dyed == ["photoreal_blue"]
  assert red[..., 0].mean() > 5 * red[..., 2].mean()
  assert blue[..., 2].mean() > 5 * blue[..., 0].mean()
  assert plain.std() < 0.05
  # Squares of 20 cm: as many bright as dark ones, where 0.8 m are 48 pixels.
  assert (red[..., 0] > 0.5).mean() == pytest.approx(0.5, abs=0.12)
