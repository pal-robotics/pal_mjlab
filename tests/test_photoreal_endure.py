"""The endurance run tests what it says."""

import json
from pathlib import Path

import pytest
import warp as wp

pytest.importorskip("mujoco_warp", minversion="4.2")
pytest.importorskip("raywarp")

from pal_mjlab.photoreal.endure import EndureCfg, endure
from pal_mjlab.photoreal.scene_pack import make_pack
from photoreal_rooms import make_room

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")


def test_some_reset_while_others_go_on_also_after_a_swap(
  tmp_path: Path, capsys
) -> None:
  make_pack(make_room(), "room", "made up", "CC0", spots=2).save(tmp_path / "room")
  # A swap every 5 s, and a line every 6 s and at the end.
  cfg = EndureCfg((str(tmp_path / "room"),), num_envs=16, minutes=0.3)
  cfg.swap_minutes, cfg.report_minutes = 5 / 60, 0.1
  good = endure(cfg)
  out = capsys.readouterr().out.splitlines()
  printed = [json.loads(line) for line in out if line.startswith("{")]
  lines = [line for line in printed if "resets" in line]

  assert good and len(lines) >= 2 and len(printed) > len(lines)
  for line in lines:
    assert line["resets"] > 0 and line["most_resets_at_once"] < 16
