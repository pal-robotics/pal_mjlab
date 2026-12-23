"""Every environment has a different euro box in its pictures."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")
pytest.importorskip("raywarp")

from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.event_manager import EventTermCfg
from pal_mjlab.photoreal.dice import EnvDice
from pal_mjlab.photoreal.randomize import UNCHANGED, randomize_look
from pal_mjlab.photoreal.scene_pack import make_pack
from pal_mjlab.tasks.manipulation.eurobox.events import (
  eurobox_materials,
  randomize_label,
)
from pal_mjlab.tasks.manipulation.eurobox.spec import eurobox_spec
from photoreal_rooms import make_room
from test_photoreal_sensor import _make_env

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")

DEVICE = "cuda:0"
SEEN = {"sensor_name": "camera"}


@pytest.fixture(scope="module")
def env(tmp_path_factory) -> ManagerBasedRlEnv:
  folder: Path = tmp_path_factory.mktemp("packs") / "room"
  make_pack(make_room(), "room", "made up", "CC0", spots=1).save(folder)
  # The side with the label faces the camera, 0.8 m in front of it.
  start = EntityCfg.InitialStateCfg(pos=(1.1, 0.05, 0.7))
  crate = EntityCfg(spec_fn=eurobox_spec, init_state=start)
  look = EventTermCfg(
    func=randomize_look,
    mode="reset",
    params={**SEEN, "ranges": UNCHANGED, "materials": eurobox_materials("crate")},
  )
  label = EventTermCfg(
    func=randomize_label,
    mode="reset",
    params={**SEEN, "entity_name": "crate", "share": 1.0},
  )
  return _make_env(
    folder,
    6,
    foreground=None,
    room=False,
    look=look,
    more={"crate": crate},
    label=label,
  )


def _film(env, share: float, materials: bool) -> torch.Tensor:
  """The first images after a reset, always with the same dice and in the same place."""
  camera = env.scene["camera"]
  camera.dice = EnvDice(env.num_envs, DEVICE, 0)
  env.event_manager.get_term_cfg("label").params["share"] = share
  look = env.event_manager.get_term_cfg("look").params
  look["ranges"] = replace(UNCHANGED, materials=materials)
  env.reset()
  return camera.data.rgb.clone().int()


def test_label_can_be_there_or_not(env) -> None:
  with_label, without = _film(env, 1.0, False), _film(env, 0.0, False)
  changed = (with_label - without).abs().amax(-1) > 30
  # 90 x 52 mm, a metre away, is some 14 x 8 pixels.
  assert ((changed.flatten(1).sum(1) > 40) & (changed.flatten(1).sum(1) < 300)).all()
  some = _film(env, 0.5, False)
  there = (some == with_label).flatten(1).all(1)
  gone = (some == without).flatten(1).all(1)
  assert (there ^ gone).all() and there.any() and gone.any()


def test_crates_are_worn_and_blue_in_different_ways(env) -> None:
  plain, varied = _film(env, 0.0, False), _film(env, 0.0, True)
  blue = (plain[..., 2] - plain[..., 0]) > 30
  assert (blue.flatten(1).float().mean(1) > 0.05).all()
  shades = torch.stack(
    [image[mask].float().mean(0) for image, mask in zip(varied, blue, strict=True)]
  )
  assert (shades[:, 2] > shades[:, 0] + 20).all(), "they all stay blue"
  assert len(shades.round().unique(dim=0)) >= 3
