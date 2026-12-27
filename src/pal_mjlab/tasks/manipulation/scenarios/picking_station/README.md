# Picking station

Mecalux's picking station for people, as in their showroom in Barcelona, with Kangaroo in the
operator's place: an open crate below the opening of the counter that it stands at, and a tilted
crate with a box in it on the ramp behind.

- **Where things are** is in `measurements.yaml`: metres, z up from the showroom's floor, below the
  middle of the counter's front edge, +x into the station, +y to the operator's left. Every number
  has its source, a published one, a photo or a guess, and its uncertainty.
- **What varies** is in `StationRanges`: how exactly the robot stands at the counter, how soft the
  foam under its feet is, which of the two lanes of the ramp the tilted crate is on, and the box.
  Everything else is as measured.
- **It offers** the box, the crate below the robot's opening, and how high that crate stands.
- **Its landmark** is `mecalux_pick_station`: the background `showroom` belongs to it.

## What to know before training here

- The robot stands on the lowered platform, 25 to 29 cm from the counter. Closer, its thighs touch the
  padded panels; further away or on the raised platform it does not reach the tilted crate.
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

## Moving the crates

`conveyor.py` has two conveyors for each robot: `ramp` carries the tilted crate up to the rollers
behind it, `orders` all crates below the openings to the operator's left. They stand still until
something asks them to go:

    send(env, env_ids, scenario, "ramp", to=0.45, speed=0.3)  # metres from the rest, m/s

Boxes inside are taken along by friction, as on a real one.

## Making it again

- The station itself is made by the code in [`station/`](station/README.md) from `measurements.yaml`.
- There is no library of starts for the packing task here yet.
