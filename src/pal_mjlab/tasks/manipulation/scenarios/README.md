# Scenarios

Three layers are kept apart, so that any of one goes with any of the others:

| Layer | What it is | Where it lives | Knows nothing of |
|---|---|---|---|
| **Background** | what is only seen, and its light | [`photoreal/backgrounds.py`](../../../photoreal/backgrounds.py): `rooms`, `showroom` | scenarios and tasks |
| **Scenario** | the things that can be touched, where they start, how they vary | here: [`table`](table/README.md), [`picking_station`](picking_station/README.md) | what is behind it, and what is done in it |
| **Task** | what is done: actions, observations, rewards, endings, network | [`packing`](../packing) | scenarios and backgrounds by name |

All robots of a training have the same task. Each stays in one scenario. In every episode it draws a
background by its share, and then one of its places: `rooms:3,showroom:1` while a policy learns,
`rooms` alone where it is judged, unless one asks for others.

- **A task says what it needs of a scenario**: `NEEDS` in [`packing/scene.py`](../packing/scene.py).
  A scenario says what it `offers`. If that is enough, the task can be done there.
- **A background says what it belongs to**, if there is such a thing: the showroom's conveyors
  belong to the picking station (`belongs_to` in its `scene.json`). A scenario says which such
  things it has and where (`landmarks`). Where both meet, the room is put where it belongs.
  Everywhere else, as behind the table, it is a room to stand in.

## Adding one

**A background**: bake its scene packs (`python -m pal_mjlab.photoreal.bake_scene`), list their
folders in a file, and give that file a name in `BACKGROUNDS` and a share in `FOR_TRAINING`.

**A scenario**: a folder here with a class that is a [`Scenario`](scenario.py), a README and small
assets, and its place in `LIBRARY` in [`__init__.py`](__init__.py). Its tasks are then named after
its `title`. It needs:

1. `entities`: all its things. If robots of several scenarios are trained together, those of the
   others have these too, so they start parked, far away from the robot.
2. `crates`, `furniture`, `surfaces`, `materials`: names, for contacts, frictions and looks.
3. `ranges`: a dataclass of all that varies. The command line can change it, as in
   `--env.events.scene.params.ranges.table-height "(0.75,0.80)"`.
4. `draw_layout` and `draw_poses`: random scenes, as tensors with a row for each robot.
5. `put_up`: writes such scenes into the simulation. It runs at almost every step of a training, for a
   few robots at a time, so it has to be quick.
6. `facts`: what it offers to tasks, such as the size of the box and which crate is open.
7. `movers`: what moves freely, so that stored starts know where it was.

**A task**: a package beside `packing`, which puts its own observations and rewards on top of
`scene_cfg` and `scene_events` from [`scene.py`](scene.py).

Large data, such as scene packs and libraries of starts, stays outside the repository, in the
folder PAL_PHOTOREAL_DATA.

## Choosing on the command line

| | |
|---|---|
| The table in the showroom | `Mjlab-Packing-Camera-Pal-Kangaroo --env.scene.sensors.0.backgrounds showroom` |
| The station in scanned rooms | `Mjlab-Packing-PickingStation-Camera-Pal-Kangaroo --env.scene.sensors.0.backgrounds rooms` |
| Both backgrounds equally often | `Mjlab-Packing-Camera-Pal-Kangaroo --env.scene.sensors.0.backgrounds rooms,showroom` |
| All scenarios before all backgrounds | `Mjlab-Packing-Library-Camera-Pal-Kangaroo` |
| Twice as many robots at the table | `... --env.events.scenarios.params.shares.table 2` |

There are three ways to train, with the true state and with the camera alike:

- **Fine-tune** in one scenario from a checkpoint of another: that scenario's task with
  `--agent.resume True --agent.load-run <run> --agent.load-checkpoint model_<n>.pt`.
- **The library**: `Mjlab-Packing-Library-...`, in which every scenario gets a share of the robots.
  Terms that every scenario has one of end in its name there, such as
  `--env.events.starts_table.params.library`.
- **From scratch** in one scenario: its task.
