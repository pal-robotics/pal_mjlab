"""The library of scenarios, for any task. See README.md."""

from pal_mjlab.tasks.manipulation.scenarios.scenario import Scenario
from pal_mjlab.tasks.manipulation.scenarios.table import Table

LIBRARY: tuple[Scenario, ...] = (Table(),)
