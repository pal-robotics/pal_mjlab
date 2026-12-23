# Photoreal camera images for Kangaroo manipulation: design

Status: approved 2026-12-22, and changed the same day: quality now comes before speed (goals
3 and 4). Steps 1 to 3 of the order of work are built and measured on real scans. The tables
under "Approaches considered" come from a throwaway spike and made-up rooms.

## Why

We want to train manipulation policies from pixels directly in mjlab, and have them work
**anywhere**, not in one scanned room. That needs training images that look like what the
robot's camera sees in real rooms, in hundreds of environments at once, on one GPU that
also runs the physics and the learning.

The policies will probably not learn from scratch: a trained supermimic policy keeps the
balance and moves the body, and the new policy commands it. Each policy learns one task, the
first being to pick up a box, in about 512 environments. That leaves more GPU time for each
image than thousands of environments would.

The two published humanoid results closest to ours both point at visual variety as what
decides transfer. In DoorMan's simulation-only ablation (arXiv 2512.01061), randomising
textures and dome lighting raised success from 5–20% to 81–86%. VIRAL (arXiv 2511.15200)
used the same kind of camera as ours, at 108×192.

## Goals

1. **Real rooms.** Every environment stands in a scanned scene, changed on reset.
2. **One light for everything.** Robot, table and objects are lit by the room they are in,
   with physically based materials, and cast shadows.
3. **The camera, not a perfect picture.** Images go through a model of the D435i's colour
   camera: exposure, white balance, blur, noise. At least 4 rays per pixel, because the real
   camera has no jagged edges.
4. **Images that transfer, then speed.** Where the two conflict, realism wins: shadows,
   reflections and materials are not cut to reach a number of images per second. Speed is
   measured on kirby at 512 environments after each step. At most 6 GB of GPU memory on
   the laptop and about 8 GB on kirby (Oscar, 2026-12-23).
5. **Scenes are data.** Moving from public scans to our own changes a folder, not code.
6. **No forks.** Unmodified mjlab and mujoco_warp 4.2, from `pal_mjlab`.

## Not now

- Feeding a world model, or anything specific to supermimic.
- The lower torso camera, the ZED and the wrist cameras. The design takes a list of
  cameras, but only the upper torso D435i is set up and tuned.
- Depth images as a policy input.
- Glass and water, for a later pouring task. They bend the room behind them, so the coverage
  mask will not be enough: rays that leave the glass must look up the room themselves.
- The task, rewards and training recipe. They get their own design once images are good.
- Rooms that move or that the robot can touch. The scan is only seen; what the robot
  touches is simulated.

## What would make this a failure

- A compromise: images quick enough for thousands of environments, but not real enough for
  the policy to work on the robot.
- A policy that learns our artefacts: a halo around the arm, a foreground that never matches
  its room, a table that is always lit from the same side.
- A pipeline tied to one dataset, one resolution or one machine.
- Judging realism by eye only.

## Constraints

- MuJoCo and mujoco_warp 4.2.0, warp-lang 1.20.1. The code lives in `pal_mjlab` and runs in
  supermimic's environment, which has them. `pal_mjlab`'s own lock stays on MuJoCo 3.11, so
  the existing tasks never import the rendering code.
- Control runs at 50 Hz. The policy gets a new image every second step, 25 Hz, which the
  real camera can deliver; the rate is a setting.
- Training on kirby (one shared RTX 5090, 32 GB), only through its queue. Development on a
  laptop RTX 5060, 8 GB.
- The camera is where the URDF puts it: 0.42 m above the waist, 30° down. The torso shell in
  the model now has the matching recess.
- Only scans that a company may use. InteriorGS is out unless PAL agrees to its terms:
  non-commercial use only, no redistribution, and they bind the employer of whoever accepts
  (terms 1, 2 and 7). The work uses public scans under CC BY 4.0, which asks for credit, a
  link to the licence and a note of what was changed. Each pack carries its source and
  licence. Oscar's own scans come later.

## Approaches considered

| | How | For | Against |
|---|---|---|---|
| **Baked splats + PBR (chosen)** | Render each scan once into panoramas with depth, look them up per pixel, and light the foreground from the same panorama | Real rooms, over 100 times faster than native splats of real scans; lighting comes with the room | Small errors when the camera moves away from where the panorama was baked |
| Native splats every frame | mujoco_warp 4.2 draws the splats itself | Exact parallax, no baking | Measured 12 to 39 times slower than baked at 512 environments; splats do not light the foreground |
| Classic randomisation | Textured walls, random lights, image skyboxes | Simplest | No real rooms; skyboxes have no parallax up close |

Native splats stay in the project as the reference that the baked images are measured
against.

Measured on the laptop, at 192×108 with shadows, one camera:

| Background | 512 envs, frames/s | 1024 envs, frames/s |
|---|---|---|
| none | 24,827 | 26,177 |
| baked | 18,587 | 22,817 |
| native, bare room | 1,556 | not measured |
| native, furnished room | 475 | not measured |

So in the spike the baked room added 34% to the frame time at 512 environments. The lookup that
real rooms turned out to need takes most of the frame: see "Measured on real scans".

Baked against native, on the background pixels: 34.1 dB with the base within ±5 cm of the
bake point, 32.7 dB within ±15 cm, 30.0 dB within ±30 cm. The visible error is a ghost edge
beside nearby furniture. These rooms were synthetic; for real scans see "Measured on real
scans".

Measured again while planning, over the whole supported range at 212×120: 28.3 dB with one
panorama, 32.2 dB with four and the two-panorama lookup described below. Eight panoramas, or
sharper ones, give no more. The lookup costs 12 µs per image on the laptop.

## Design

```
 offline, once per scan                      every reset              every frame
 ┌───────────────────────────────┐   ┌──────────────────────┐   ┌──────────────────────┐
 │ scan → pick standing spots    │   │ each env draws a     │   │ foreground: robot,   │
 │      → bake panoramas + depth ├──▶│ spot, a heading, a   ├──▶│ table, objects (PBR) │
 │      → derive the lighting    │   │ light level, looks   │   │  + room behind it    │
 │      = a scene pack           │   │ and a camera         │   │  → camera model      │
 └───────────────────────────────┘   └──────────────────────┘   └──────────────────────┘
```

### 1. Scene packs

A scene pack is a folder made from one scan. It is all that training reads.

- `scene.json`: source, licence, scale, up axis, floor height, format version.
- **Spots**: places where the robot can stand with at least 1 m of clear space in front, as
  a pose on the floor. Found from the scan's own geometry, so no labels are needed.
- **Probes**: for each spot, several panoramas around the expected head position. Each is a
  cube map of colour and distance.
- **Lighting**: for each spot, the diffuse light and the blurred reflections computed from
  the panorama, and the direction, colour and strength of its main light.

Baking renders at high resolution with mujoco_warp's native splats, and shrinks to 480 pixels
per cube face with proper filtering. That matches the camera's own detail at training size
(about 2.7 pixels per degree in the centre of its image, 4 in the panorama's). A probe is then
about 8.3 MB, so 128 spots with 4 probes take about 4.2 GB on the GPU.
When there are more scans than fit, `PhotorealCamera.swap` replaces the whole pool between
training iterations, after which every environment is reset. It takes 13 s for 128 places:
raywarp 0.4.0 cannot change a light map while it runs, so its renderer is built again.

**Lights are brighter than the scan says.** Scans store ordinary clipped images, in which a
lamp is as bright as white paper. Used as they are they give flat light and no shadows. The
clipped areas are found when a room is loaded and made 12 times brighter, whole areas at a
time and only if they are mostly above the height of a table, so white worktops stay as they
are. Training randomises the strength of the main light instead of that factor, which would
not show in the drawn windows: they are white either way.

A reader turns scan files into splats. It reads the standard PLY that splat trainers export,
which is what our own scans will be, and the compressed PLY of InteriorGS.

Scans come at any size and angle. `level_scan` stands them upright with the floor at zero and
brings them to metres, from the up direction and the size of something known, such as a door.
It can also cut one room out of a large scan.

### 2. The room behind the robot

For each pixel where no simulated object was hit, a Warp kernel finds where the ray meets the
room, using the stored distances, and returns that colour. It walks from the camera outwards
to the first surface, in each of the spot's four probes: a search that jumps to any surface
that agrees settles on the wall behind a table leg. Where one probe is blocked by furniture,
another usually sees past it, and a point that two of them see through is not a surface but
a flaw of the scan. The walk is done once per pixel; four rays per pixel start from what it
and its neighbours found.

Robot, table and objects take light from the scanned surfaces and from each other. Five rays
per pixel find out how much, one towards the main light and four into the open, through
mujoco_warp's scene tree and the robot's collision shapes, which is 7 times faster than its
meshes. The surface is darkened by the share of the light that no longer arrives.

First supported range: the camera within ±30 cm of its spot sideways and ±15 cm in height, to
cover squatting and leaning, at any heading. Turning costs nothing, only moving does. Walking
further needs more spots, not another method.

Parts that a scan lacks, often the ceiling, light the robot like the rest of the room.

### 3. The foreground

Robot, table and objects need real materials (metalness, roughness, normal maps), light from
the room, soft shadows, and output in linear light so that the camera model can expose it.
mujoco_warp's own renderer does none of the first two.

- **First choice: `raywarp`**, an open-source Warp ray tracer for MuJoCo scenes with PBR, one
  sky per world, linear output and a coverage mask. It is young, has one author, and is
  tested by its author on mujoco_warp 4.0.1, not 4.2.
- **Fallback: our own shading kernel** on top of mujoco_warp's scene tree, limited to one
  light, room lighting and one shadow ray.

A short trial decides, as the first piece of work. `raywarp` is used only if, unmodified,
it runs on mujoco_warp 4.2, gives each environment its own lighting, runs inside a captured
GPU graph, and leaves the total within goal 4. Either way the rest of the code sees the same
small interface: linear colour, coverage and distance per pixel.

Edges are blended with the coverage mask, not cut, so the arm has no jagged outline or halo.

Materials: the robot gets a small hand-made set (painted shell, anodised metal, rubber pads,
printed plastic), all matt black as in PAL's photographs. Its STL meshes get texture
coordinates, each triangle from the side that it faces most. Tables and objects take the look
of any material of a folder of CC0 textures, a different one in every environment.

### 4. The camera

Applied on the GPU to the finished linear image, per environment, in the order the real
camera has them: lens blur and motion blur, exposure and white balance with a slow automatic
loop, sensor noise, tone curve, 8 bits. Motion blur follows from the velocities of MuJoCo's
bodies, so nothing smears across a reset. Also small errors in the mounting pose and field of
view. The colour camera is 69.4° × 42.5°.

Training size: **212×120**, a clean half of the camera's 424×240 mode, so that the robot runs
the same shrink as training. Close to VIRAL's 192×108.

### 5. In mjlab

- The camera is a new mjlab sensor of our own, added to a scene's configuration like any other.
  It owns its renderer and its images, and tasks read it as a camera
  observation. No environment subclass and no launcher of our own are needed.
- It does not go through mjlab's `SensorContext`: the draw call there belongs to
  `Simulation`, so a subclass would pay for mjlab's picture as well as ours.
- It records no GPU graph, which would save 2 ms per batch. A recorded graph keeps the model's
  old arrays, so a field of view randomised later would be ignored without any error.
- A reset event chooses spot and heading. The room is then placed by where the camera really is
  at the first image, so it doesn't matter how the task turned or moved the robot.
- The simple Kangaroo model has no camera frame, so the sensor adds the D435i's from the URDF.
- One reset event draws spot, heading, light, materials and camera for the environments being
  reset.
- The robot is `get_kangaroo_moving_grippers_robot_cfg`. The robots of the existing policies
  do not change.

### 6. What is randomised

Scene, spot and heading; brightness and colour of the light, direction of the main light;
materials of the table and objects, and slightly of the robot; table height, size and shape;
clutter; exposure, white balance, noise, blur; camera pose and field of view. Each has one
range in one config, and each can be switched off, so that we can measure what it is worth.

`randomize_look` draws the look of any task from `PhotorealRanges`. Sizes and places of table,
box and clutter belong to a task: the demo environment has its own event for them. Every
environment draws from its own dice, so what it gets does not depend on how many there are.

## How we know it is good

| Question | Test | Pass |
|---|---|---|
| Is the baked room right? | Against native splats, on real scans, over the supported range | At least 32 dB on background pixels; no ghost edge wider than 2 pixels in the contact sheet |
| Is the foreground right? | A grey ball and a chrome ball in each scene against a slow, many-ray reference | Mean brightness within 10% |
| Is it fast? | Frames/s with and without background, laptop and kirby (queued) | No pass mark: reported after each step at 512 environments |
| Does it look like our camera? | A small classifier on features of a frozen vision model tells real frames from simulated ones | Reported after each step of the work. If a step does not lower it, we find out why before the next |
| Does it break? | 30 minutes of random resets and scene swaps | No growing memory, no invalid pixels; gaps of the scans are counted |

Automatic tests use a small splat room generated in code, so they need no download.

### Measured on real scans

2026-12-22, 32 views per room over the whole supported range, against native splats:

| Room | Splats | PSNR | Worst view | Pixels off by more than 40 of 255 |
|---|---|---|---|---|
| Google's Mip-NeRF 360 room | 1.6 M | 33.1 dB | 28.7 dB | 0.5% |
| SuperSplat living room with kitchen (computer-made) | 3.8 M | 31.3 dB | 29.0 dB | 0.4% |
| SuperSplat house, living room | 7.7 M | 35.5 dB | 26.7 dB | 0.2% |
| SuperSplat house, kitchen | 7.9 M | 37.5 dB | 29.2 dB | 0.1% |

Three rooms pass the 32 dB mark; the computer-made one misses it by 0.7 dB. For comparison, a
camera exactly on a panorama of Google's room got 34.7 dB in an earlier version. What is left is a rough rim, one pixel
wide, around thin things such as leaves and chair legs. With the first lookup, eight
panoramas per spot gained 0.5 dB and panoramas farther apart nothing.

Whole images at 512 environments, 4 rays per pixel, 128 places:

| | Images/s | GPU memory |
|---|---|---|
| Laptop, first lookup | 11,669 | 2.8 GB |
| kirby, first lookup, 1 ray per pixel into the room | 100,195 | 3.3 GB |
| Laptop, present lookup | 2,079 | 5.1 GB |

The room alone went from 90,452 to 2,399 images/s on the laptop, 38 times slower, because it
walks along the rays, and is now 87% of the frame. That is the price of whole table legs. It
has not been timed on kirby, which has to happen before a training run is planned. Robot,
table and objects alone take 15,607 images/s on the laptop.

### Measured with light, materials and camera

2026-12-23, part 2 on the laptop, whole images at 512 environments, 4 rays per pixel, 128
places, 27 materials, physics not included:

| After | Images/s | GPU memory, MiB |
|---|---|---|
| Part 1 | 2,079 | 5,058 |
| Main light, shadows on robot and objects | 1,412 | 5,058 |
| Shade on the room and on objects | 1,129 | 5,580 |
| Materials | 1,133 | 5,638 |
| Camera | 1,089 | 5,766 |
| Four shade rays instead of two, lamps marked by area | 858 | 5,768 |

kirby: part 1 15,735 images/s, 5,532 MiB; part 2 6,257 images/s, 8,088 MiB. Of the
2.3 GB more than on the laptop, 2.0 are
raywarp's scratch memory: it draws in chunks, sized to the GPU's cache where that holds enough
rays for all cores, and otherwise to 2 GiB. On the laptop that is 1 robot at a time, on kirby
105. Forced to 105, the laptop takes 2.0 GB more as well. 20 at a time would save 1.6 GB on
kirby, at 1% of the foreground's speed on the laptop, but only through raywarp's internal
`tuning`. The driver takes the other 0.3 GB.

A matt grey and a chrome ball in each of the 32 places are as bright as the sum of all light
that reaches them, within 1% on average. 25 places have a main light; the others are in the
house scan, which has no ceiling.

30 minutes at 512 environments, physics included: 23,590 resets, at most 13 in one step, and
five swaps of all rooms, 13 s each. Memory in use stayed at 6,039 MiB, no light was invalid,
and 0.4% of the pixels showed gaps of the scans: 0.005% while a robot is upright, more once it
falls.

## Order of work

1. The foreground trial: `raywarp` or our own kernel.
2. Scene pack, baker and scan reader.
3. The room behind the robot, as an mjlab sensor, measured against native splats, with a
   contact sheet of real scans.
4. Materials and room lighting.
5. The camera model and randomisation.
6. A demo environment: Kangaroo at a table with an object, many rooms, speed measured
   on kirby.

Each step ends with images to look at and numbers. The first pixel policy is the next design.

## Needed from Oscar

- **Frames from the real torso D435i**, for the camera model and the real-or-simulated test: a
  few hundred, colour, from at least five different rooms, with the arms in view, and the
  streaming mode noted. Without them the camera model uses published values and that test
  cannot run. Steps 1 to 4 do not wait for them.
- **Scans of our own rooms**, three or more, when he is in the office. Until then the work runs
  on public scans under CC BY 4.0 and on generated rooms.
- A yes to `raywarp==0.4.0` as an optional extra of supermimic.
- A look at the robot's black: does it match ours, above all the grippers?

## Decided by Oscar

Policies must work anywhere; MuJoCo 4.2 only; baked splats + PBR; upper torso D435i first;
open scans for testing, then an internal dataset; current torso shell; real moving grippers
with their impedance control; a supermimic policy as the likely whole-body controller, and
images that transfer before images per second; about 512 environments, one policy per task,
picking up a box first.

## Decided in this document

Training size 212×120 at 25 Hz; at least 4 rays per pixel; 6 GB; 480-pixel cube faces, 4
probes per spot; the ±30 cm and ±15 cm range; `raywarp` first with a fallback; the pass marks
above; `pal_mjlab`'s own lock stays where it is; packs are kept out of git.

## Left to the builder

Pack file layout and compression, how spots are searched, the exact blend between probes, the
order of kernels, module names, and the ranges of each randomisation (starting from
DoorMan's and VIRAL's where published).

## Risks

- **Scans are worse than synthetic rooms** (floaters, holes, blurry corners). Spots are scored
  by how clean they look from the camera, and bad ones are dropped.
- **`raywarp` does not fit or is abandoned.** The trial comes early, the version is pinned, and
  the fallback uses the same interface.
- **Scans end where the photographer stopped.** Spots whose view contains holes are dropped.
- **GPU memory next to learning.** The pool size is a setting; the scene swap keeps variety
  when the pool is small.
