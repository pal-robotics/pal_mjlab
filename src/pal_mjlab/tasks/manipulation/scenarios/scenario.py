"""What a scenario is: things around a robot that it can touch, and how they vary.

Three layers are kept apart. A *background* is what is only seen, and its light. A *scenario* is
what can be touched: where it stands, how it moves, how much it varies. A *task* is what is
done: actions, observations, rewards and endings. A scenario knows neither what is behind it nor
what is done in it. `README.md` shows how the three go together and how to write another.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import torch

if TYPE_CHECKING:
  from mjlab.entity import EntityCfg
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg

Values = dict[str, torch.Tensor]
"""Tensors by name, with a row for each robot."""

Addresses = tuple[torch.Tensor, torch.Tensor]
"""Where MuJoCo keeps the pose and the speed of something that moves freely, (n, 7) and (n, 6),
or (1, ...) if it is the same for every robot."""

Landmark = tuple[torch.Tensor, torch.Tensor]
"""Where something stands, (n, 3) from the robot's origin, and how far it is turned about the
vertical, (n,) radians to the left."""

FACTS = {
  "box_half": "(n, 3) half of the length, width and height of the small box to be taken",
  "box_mass": "(n,) its weight",
  "crate": "(n,) the number of the open crate at the robot, among the scenario's `crates`",
  "crate_stands_at": "(n,) how high the place is that this crate stands on",
}
"""What a scenario can tell of its scenes, in metres and kilograms, heights over the ground that
the robot stands on. A task asks for what it needs of these. Others can be added."""

SCENE_FIELDS = (
  "geom_pos",
  "geom_size",
  "geom_friction",
  "geom_solref",
  "geom_solimp",
  "body_gravcomp",
  "body_invweight0",
  "dof_invweight0",
)
"""What a scenario may write of the simulation's model at a reset, besides `body_mass` and
`body_inertia`, which `share_out` gives every robot its own of."""


class Scenario(ABC):
  """A place with things that a robot can work with. The robot stands at its origin and looks
  along +x.

  The simulation gets its `entities`. At every reset it is told to draw new scenes and to
  `put_up` them, and asked for the `facts`.
  """

  name: ClassVar[str]
  """In logs, on the command line, and for its folder."""
  title: ClassVar[str]
  """In the names of tasks."""
  offers: ClassVar[tuple[str, ...]] = ()
  """Which of `FACTS` it tells."""
  crates: Mapping[str, float] = {}
  """Entities that are crates, each with the height of its rim over its underside. Their body
  is called "eurobox" and moves freely."""
  furniture: ClassVar[Mapping[str, str]] = {}
  """Entities that arms can knock against, each with the name of the body to watch."""
  surfaces: ClassVar[Mapping[str, tuple[str, ...]]] = {}
  """Entities on which things can slide, each with the names of the geoms. Crates have a
  friction of their own and are not among them."""
  materials: ClassVar[Mapping[str, str]] = {}
  """What `randomize_look` may change, besides the robot and the crates."""
  ranges: Any
  """How much its scenes vary: a dataclass, whose fields the command line can change."""

  @abstractmethod
  def entities(self) -> dict[str, EntityCfg]:
    """All its things. Where robots of several scenarios are trained together, those of the
    others have these too: they have to start where they disturb nobody. Scenarios can share
    an entity, if both describe it alike under the same name."""

  @abstractmethod
  def draw_layout(self, env: ManagerBasedRlEnv, number: int, ranges: Any) -> Values:
    """This many random scenes, as numbers: all that `put_up` and `facts` need to make the
    same scene again, wherever the things in it are by then."""

  @abstractmethod
  def draw_poses(self, env: ManagerBasedRlEnv, layout: Values, ranges: Any) -> Values:
    """Where things start in these scenes: the poses, (number, 7) from the robot's origin, of
    all `movers`."""

  def draw(
    self, env: ManagerBasedRlEnv, number: int, ranges: Any
  ) -> tuple[Values, Values]:
    layout = self.draw_layout(env, number, ranges)
    return layout, self.draw_poses(env, layout, ranges)

  @abstractmethod
  def put_up(
    self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, layout: Values, poses: Values
  ) -> None:
    """Give these robots these scenes, at rest. `build` calls it, and brings the constants of
    the model that depend on `SCENE_FIELDS` up to date afterwards."""

  @abstractmethod
  def facts(self, layout: Values) -> Values:
    """What it `offers`, for these scenes."""

  @abstractmethod
  def movers(self, env: ManagerBasedRlEnv, layout: Values) -> dict[str, Addresses]:
    """What can move freely in these scenes, by the names of its poses."""

  def complete(self, layout: Values) -> Values:
    """The layouts of a stored library, with what they lack if they are from before the
    scenario had it."""
    return layout

  def landmarks(self, layout: Values) -> dict[str, Landmark]:
    """Things that exist once in the world, by name. A background that belongs to one of them
    is put where it belongs."""
    return {}

  def events(self) -> dict[str, EventTermCfg]:
    """Events of its own, such as for what goes on while an episode runs. They have to leave
    the robots of other scenarios alone, see `Places.in_scenario`."""
    return {}

  def look_events(self, sensor_name: str) -> dict[str, EventTermCfg]:
    """The same for what only a photoreal camera of this name sees."""
    return {}
