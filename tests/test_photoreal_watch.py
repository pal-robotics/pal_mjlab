"""The live view shows what the camera sees, of a robot that plays motions."""

from pathlib import Path

import mujoco
import numpy as np
import pytest
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")
pytest.importorskip("raywarp")

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from pal_mjlab.photoreal.scene_pack import make_pack
from pal_mjlab.photoreal.watch import PictureViewer, WatchCfg, watch_env_cfg
from pal_mjlab.tasks.manipulation.mdp.controller import STORED_CONTROLLERS
from pal_mjlab.tasks.manipulation.mdp.motions import MotionPlayer
from photoreal_rooms import make_room
from test_motion_player import make_library

pytestmark = pytest.mark.skipif(
  not (wp.is_cuda_available() and STORED_CONTROLLERS.is_dir()),
  reason="needs a GPU and pal_kangaroo_policies",
)


@pytest.fixture(scope="module")
def viewer(tmp_path_factory):
  scans = tmp_path_factory.mktemp("scans")
  pack = make_pack(make_room(), "room", "made up", "CC0", spots=4)
  pack.save(scans / "room" / "pack")
  env_cfg = watch_env_cfg(WatchCfg(scans))
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(env_cfg, "cuda:0"))
  library = tmp_path_factory.mktemp("library")
  make_library(library)
  viewer = PictureViewer(env, MotionPlayer(env.unwrapped, library))
  viewer.setup()
  yield viewer
  viewer.close()


def _shown_after(viewer: PictureViewer, steps: int) -> np.ndarray:
  for _ in range(steps):
    assert viewer._execute_step()
  viewer.sync_env_to_viewer()
  rgb = viewer.env.unwrapped.scene["camera"].data.rgb[0].cpu().numpy()
  assert np.array_equal(viewer.picture.image[1::3, 1::3], rgb)
  return viewer.picture.image


def test_the_picture_is_live_and_the_robot_moves_on_its_feet(viewer) -> None:
  env = viewer.env.unwrapped
  robot, action = env.scene["robot"], env.action_manager.get_term("upper_body")
  arms = robot.find_joints(action.joint_names, preserve_order=True)[0]
  start, before = _shown_after(viewer, 1), action.target.clone()

  later = _shown_after(viewer, 300)

  assert (start != later).any()
  assert not robot.is_fixed_base
  assert (action.target - before).abs().max() > 0.3
  assert (robot.data.joint_pos[:, arms] - action.target[:, :-1]).abs().max() < 0.1
  assert robot.data.projected_gravity_b[0, 2] < -0.99


def test_a_reset_shows_another_place(viewer) -> None:
  rooms = viewer.env.unwrapped.scene["camera"].rooms
  before, yaw = _shown_after(viewer, 0), rooms.yaw.numpy()
  viewer.reset_environment()

  assert (_shown_after(viewer, 0) != before).any()
  assert rooms.yaw.numpy() != yaw


def test_the_objects_can_be_grasped(viewer) -> None:
  solver = viewer.env.unwrapped.sim.mj_model.opt

  assert solver.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
  assert solver.impratio == 100


def test_the_table_stays_below_the_arms(viewer) -> None:
  env = viewer.env.unwrapped
  top = env.scene["table"].indexing.geom_ids[0]
  box = env.scene["box"].indexing.geom_ids[0]
  for _ in range(3):
    viewer.reset_environment()

    place, half = env.sim.data.geom_xpos[0], env.sim.model.geom_size[0]
    assert (place[top, 2] + half[top, 2]).item() == pytest.approx(0.47)
    assert (place[box, 2] + half[box, 2]).item() < 0.58


def test_a_room_is_shown_from_the_wanted_height(tmp_path) -> None:
  for name in (
    "a/pack",
    "a/pack_low",
    "a/pack_low_clean",
    "b/pack",
    "b/pack_low",
    "c/pack",
  ):
    (tmp_path / name).mkdir(parents=True)

  def shown(**wanted) -> list[str]:
    packs = watch_env_cfg(WatchCfg(tmp_path, **wanted)).scene.sensors[0].packs
    return [str(Path(pack).relative_to(tmp_path)) for pack in packs]

  assert shown() == ["a/pack_low", "b/pack_low", "c/pack"]
  assert shown(bake="pack") == ["a/pack", "b/pack", "c/pack"]
  assert shown(bake="pack_low_clean") == ["a/pack_low_clean", "b/pack_low", "c/pack"]
