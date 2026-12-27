"""The library of backgrounds: what a robot only sees behind the things that it works with, and
the light that falls on them. Any task in any scenario can have any of them."""

import os
from pathlib import Path

BACKGROUNDS = {
  "rooms": "scans/training_rooms.txt",
  "showroom": "scans/mecalux_showroom/training.txt",
}
"""Scans of real rooms, and Mecalux's showroom in Barcelona, modelled in Blender. Each is a list
for `read_rooms`, in the folder of `DATA`. To add one, bake its scene packs and list them here."""

EVERY_BACKGROUND = ",".join(BACKGROUNDS)

DATA = "PAL_PHOTOREAL_DATA"
"""The environment variable that names the folder with `scans` and `backbones`."""


def find_data(given: str, usual: str) -> Path:
  """The folder or file that was given, or where it usually is."""
  if given:
    return Path(given)
  if DATA not in os.environ:
    raise ValueError(f"give the path of {usual}, or set {DATA} to the folder it is in")
  return Path(os.environ[DATA]) / usual


def background_lists(names: str) -> list[Path]:
  """The files of these backgrounds, whose names are separated by commas."""
  chosen = [name.strip() for name in names.split(",")]
  if any(name not in BACKGROUNDS for name in chosen):
    raise ValueError(f"backgrounds are {', '.join(BACKGROUNDS)}, not '{names}'")
  return [find_data("", BACKGROUNDS[name]) for name in chosen]


def read_rooms(path: Path, for_testing: bool = False) -> tuple[str, ...]:
  """The folders of scene packs that a file lists, one in each line, from its own folder.

  Unless this is `for_testing`, there has to be a `test_rooms.txt` beside it, and the rooms
  in that are refused: the policy is judged in them, so it must never have seen them.
  """
  if not path.is_file():
    raise ValueError(
      f"there is no {path}: choose `backgrounds` that this machine has, or get this one"
    )
  rooms = path.read_text().split()
  kept = path.with_name("test_rooms.txt")
  if not for_testing:
    if not kept.is_file():
      raise ValueError(
        f"{kept} is missing, so nobody knows which rooms are kept for testing. If there "
        "are none, make an empty file"
      )
    unseen = {Path(room).parts[0] for room in kept.read_text().split()}
    wrong = [room for room in rooms if unseen.intersection(Path(room).parts)]
    if wrong:
      raise ValueError(
        f"{path} would train in rooms that are kept for testing: {wrong}"
      )
  return tuple(str(path.parent / room) for room in rooms)
