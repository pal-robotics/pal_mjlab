# Picking station

Mecalux's picking station for people, as in their showroom in Barcelona, with Kangaroo in the
operator's place: an open crate below the opening of the counter that it stands at, and a tilted
crate with a box in it on the ramp behind.

- **Where things are** is in `measurements.yaml`: metres, z up from the showroom's floor, below the
  middle of the counter's front edge, +x into the station, +y to the operator's left. Every number
  has its source, a published one, a photo or a guess, and its uncertainty.
- **What varies** is in `StationRanges`: how high the mat is that the robot stands on, how exactly it
  stands at the counter, how soft the mat's foam is, which of the two lanes of the ramp the tilted crate is on, and the box.
  Everything else is as measured.
- **It offers** the box, the crate below the robot's opening, and how high that crate stands.
- **Its landmark** is `mecalux_pick_station`: the background `showroom` belongs to it.

## What to know before training here

- By default the robot stands on the lowered platform, 25 to 31 cm from the counter. Closer, its thighs
  touch the padded panels; further away it does not reach the tilted crate.
- **Its camera does not see the box.** The front wall of the tilted crate hides it. With a crate of
  120 mm, `PickingStation(crate_height=0.12)`, it sees most of what it can reach.
- The platform is a foam mat: a foot sinks in by 2 to 6 mm, which is a guess.
- The light at the opening that the robot stands at is on, the others are off. In Mecalux's
  photographs all six are on.
- In 62 % of 48 random starts, a whole pick could be planned in which the robot touches nothing (75 %
  with the crate of 120 mm). A box that lies flat along the crate's lower wall cannot be gripped.
- The crates do not give way when an arm presses on them. Those of the conveyors are held.
- `PickingStation(more_boxes=5)` puts others beside the box in the tilted crate. The packing task
  knows of one.

## The height of the mat

The operator of the real station can adjust it. Here every robot can have a mat of its own height, one
for all or drawn from a range for each episode, from 0.19 to 0.54 m over the showroom's floor:

    uv run train Mjlab-Packing-PickingStation-Camera-Pal-Kangaroo \
      --env.events.scene.params.ranges.platform "(0.3,0.3)"     # or "(0.2,0.5)"

In `Mjlab-Packing-Library-...` the term is called `scene_picking_station`, in Python it is
`PickingStation(StationRanges(platform=(0.2, 0.5)))`. The default is the lowered one, 0.202 m. One
photograph shows it at 0.299. How high the real one goes is not known: at 0.54 its rear edge would meet
the panel behind it. What lifts it is a guess, a dark box.

The robot stands as near to the counter as its thighs allow at that height (`nearest` in `scene.py`),
and up to 4 cm further away, which is `ranges.ahead`. **Higher up it sees more of the tilted crate and
reaches less of it:**

| Mat | Counter ahead, at least | Places in the tilted crate that a hand can grip at | Boxes the camera sees, front three fifths / all |
|---|---|---|---|
| 0.20 m | 0.25 m | 57 % | 0 / 0 % |
| 0.30 m | 0.32 m | 23 % | 0 / 24 % |
| 0.40 m | 0.37 m | 0 % (11 % if its hips never go below 0.85 m) | 0 / 41 % |
| 0.50 m | 0.40 m | 0 % | 20 / 53 % |

At all four the hand gets 23 cm into the crate below the opening. Calculated for a robot that stands
upright, 2 cm further from the panels than it has to, with the crate of 240 mm.

## Moving the crates

`conveyor.py` has two conveyors for each robot: `ramp` carries the tilted crate up to the rollers
behind it, `orders` all crates below the openings to the operator's left. They stand still until
something asks them to go:

    send(env, env_ids, scenario, "ramp", to=0.45, speed=0.3)  # metres from the rest, m/s

Boxes inside are taken along by friction, as on a real one.

## Making it again

- The station itself is made by the code in [`station/`](station/README.md) from `measurements.yaml`.
- There is no library of starts for the packing task here yet.
