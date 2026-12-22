# Photoreal camera images for Kangaroo manipulation: design

Status: approved 2026-12-22, and changed the same day: quality now comes before speed (goals
3 and 4). The numbers marked "measured" come from a throwaway spike.

## Why

We want to train manipulation policies from pixels directly in mjlab, and have them work
**anywhere**, not in one scanned room. That needs training images that look like what the
robot's camera sees in real rooms, in hundreds of environments at once, on one GPU that
also runs the physics and the learning.

The policies will probably not learn from scratch: a trained supermimic policy keeps the
balance and moves the body, and the new policy commands it. Each policy learns one task,
such as picking up a box or pouring water into a glass, in about 512 environments. That
leaves more GPU time for each image than thousands of environments would.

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
   measured on kirby at 512 environments after each step. At most 6 GB of GPU memory.
5. **Scenes are data.** Moving from InteriorGS to our internal scans changes a folder, not
   code.
6. **No forks.** Unmodified mjlab and mujoco_warp 4.2, from `pal_mjlab`.

## Not now

- Feeding a world model, or anything specific to supermimic.
- The lower torso camera, the ZED and the wrist cameras. The design takes a list of
  cameras, but only the upper torso D435i is set up and tuned.
- Depth images as a policy input.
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
- InteriorGS allows only non-commercial research and education, forbids redistribution, and
  binds the employer of whoever accepts, who states that they may sign for it (terms 1, 2 and
  7). Oscar allowed it on 2026-12-22 while the project is non-commercial. His own scans
  replace it later; policies trained on it stay in research.

## Approaches considered

| | How | For | Against |
|---|---|---|---|
| **Baked splats + PBR (chosen)** | Render each scan once into panoramas with depth, look them up per pixel, and light the foreground from the same panorama | Real rooms at nearly the cost of no background; lighting comes with the room | Small errors when the camera moves away from where the panorama was baked |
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

So the baked room adds 34% to the frame time at 512 environments and 15% at 1024.

Baked against native, on the background pixels: 34.1 dB with the base within ±5 cm of the
bake point, 32.7 dB within ±15 cm, 30.0 dB within ±30 cm. The visible error is a ghost edge
beside nearby furniture. These rooms were synthetic; real scans are still to be measured.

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

Baking renders at high resolution with mujoco_warp's native splats, and shrinks to 320 pixels
per cube face with proper filtering. That matches the camera's own detail at training size
(about 2.7 pixels per degree in the centre of either). A probe is then about 3.7 MB, so 128
spots with 4 probes take about 1.9 GB on the GPU.
When there are more scans than fit, a background thread swaps part of the pool between
training iterations.

**Lights are brighter than the scan says.** Scans store ordinary clipped images, in which a
lamp is as bright as white paper. Used as they are they give flat light and no shadows. The
baker finds the clipped areas and restores their brightness to a range typical of windows
and lamps; training randomises that factor.

A reader turns scan files into splats. It reads the standard PLY that splat trainers export,
which is what our own scans will be, and the compressed PLY of InteriorGS.

### 2. The room behind the robot

For each pixel where no simulated object was hit, a Warp kernel finds where the ray meets the
room, using the stored distances, and returns that colour. It checks the two nearest probes
and prefers the one whose distance agrees with the ray; where one is blocked by furniture, the
other usually sees past it. This is what should remove most of the ghost edges.

The robot's own shadow on the scanned floor is added by darkening the floor where the main
light is blocked.

First supported range: the camera within ±30 cm of its spot sideways and ±15 cm in height, to
cover squatting and leaning, at any heading. Turning costs nothing, only moving does. If real
scans miss the quality mark, we clean the panoramas where an edge mixes two objects, then place
the probes farther apart; the range and the mark stay. More probes on the same spot do not
help. Walking further needs more spots, not another method.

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
black plastic), projected from three sides because its STL meshes have no texture
coordinates. Tables and objects draw from CC0 material libraries.

Glass and water bend and reflect what is behind them, the scanned room included. The room is
added after the foreground, so the coverage mask alone is not enough for them: the bent rays
that leave the glass must look up the room themselves. How water moves is not part of this
design; it belongs to the pouring task.

### 4. The camera

Applied on the GPU to the finished linear image, per environment, in the order the real
camera has them: lens blur and motion blur, exposure and white balance with a slow automatic
loop, sensor noise, tone curve, 8 bits. Also small errors in the mounting pose and field of
view. The colour camera is 69.4° × 42.5°.

Training size: **212×120**, a clean half of the camera's 424×240 mode, so that the robot runs
the same shrink as training. Close to VIRAL's 192×108.

### 5. In mjlab

- The camera is a new mjlab sensor of our own, added to a scene's configuration like any other.
  It owns its renderer, its GPU graph and its images, and tasks read it as a camera
  observation. No environment subclass and no launcher of our own are needed.
- It does not go through mjlab's `SensorContext`: the draw call there belongs to
  `Simulation`, so a subclass would pay for mjlab's picture as well as ours.
- It records its GPU graph the first time it draws, after mjlab has expanded the model for
  randomisation, and again if the model is expanded later. Otherwise a randomised field of
  view would be ignored without any error.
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

## How we know it is good

| Question | Test | Pass |
|---|---|---|
| Is the baked room right? | Against native splats, on real scans, over the supported range | At least 32 dB on background pixels; no ghost edge wider than 2 pixels in the contact sheet |
| Is the foreground right? | A grey ball and a chrome ball in each scene against a slow, many-ray reference | Mean brightness within 10% |
| Is it fast? | Frames/s with and without background, laptop and kirby (queued) | No pass mark: reported after each step at 512 environments |
| Does it look like our camera? | A small classifier on features of a frozen vision model tells real frames from simulated ones | Reported after each step of the work. If a step does not lower it, we find out why before the next |
| Does it break? | 30 minutes of random resets and scene swaps | No growing memory, no empty or invalid pixels |

Automatic tests use a small splat room generated in code, so they need no download.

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
  on InteriorGS and generated rooms.
- A yes to installing `raywarp` in a separate throwaway environment, for step 1.

## Decided by Oscar

Policies must work anywhere; MuJoCo 4.2 only; baked splats + PBR; upper torso D435i first;
InteriorGS for testing, then an internal dataset; current torso shell; real moving grippers
with their impedance control; a supermimic policy as the likely whole-body controller, and
images that transfer before images per second; about 512 environments, one policy per task,
glass and water among the things it must handle.

## Decided in this document

Training size 212×120 at 25 Hz; at least 4 rays per pixel; 6 GB; 320-pixel cube faces, 4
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
