"""The station's measurements. Metres and degrees.

They are kept in measurements.yaml, with sources and uncertainties. `bake` writes the
bare values to assets/measurements.json, so that nothing but the standard library reads
them here.
"""

import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

FILE = Path(__file__).resolve().parent.parent / "assets/measurements.json"


@lru_cache
def measures() -> SimpleNamespace:
  """Every value by its place in the file, such as `measures().counter.height`."""
  groups = json.loads(FILE.read_text())
  return SimpleNamespace(
    **{name: SimpleNamespace(**values) for name, values in groups.items()}
  )
