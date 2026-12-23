"""The live view shows what the camera sees, of a robot that stays where it is."""

import numpy as np
import pytest
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")
pytest.importorskip("raywarp")

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from pal_mjlab.photoreal.scene_pack import make_pack
from pal_mjlab.photoreal.watch import PictureViewer, Sway, WatchCfg, watch_env_cfg
from photoreal_rooms import make_room

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def viewer(tmp_path_factory):
  scans = tmp_path_factory.mktemp("scans")
  pack = make_pack(make_room(), "room", "made up", "CC0", spots=4)
  pack.save(scans / "room" / "pack")
  env_cfg = watch_env_cfg(WatchCfg(scans))
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(env_cfg, "cuda:0"))
  viewer = PictureViewer(env, Sway(env))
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


def test_the_picture_is_live_and_the_robot_stays_up(viewer) -> None:
  robot = viewer.env.unwrapped.scene["robot"]
  waist = robot.find_joints("pelvis_2_joint")[0][0]
  start, turned = _shown_after(viewer, 1), _shown_after(viewer, 75)

  assert (start != turned).any()
  assert robot.data.joint_pos[0, waist].item() == pytest.approx(0.2, abs=0.05)
  _shown_after(viewer, 175)  # by now it would have fallen
  assert robot.data.root_link_pos_w[0].tolist() == pytest.approx([0, 0, 0.9])


def test_a_reset_shows_another_place(viewer) -> None:
  rooms = viewer.env.unwrapped.scene["camera"].rooms
  before, yaw = _shown_after(viewer, 0), rooms.yaw.numpy()
  viewer.reset_environment()

  assert (_shown_after(viewer, 0) != before).any()
  assert rooms.yaw.numpy() != yaw
