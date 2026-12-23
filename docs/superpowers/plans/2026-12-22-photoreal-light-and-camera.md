# Photoreal Light and Camera Implementation Plan (part 2 of 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** The robot, its table and its boxes look as if they had been filmed in the scanned room by the real D435i, and every environment looks different.

**Architecture:** The light map of each spot is split into one main light and the rest, so that raywarp can cast real shadows and light its materials from both. A Warp kernel casts shadow rays from the scanned surfaces to the simulated scene, which darkens the room under the robot. Foreground and room are joined in linear light, and a camera model of our own turns that into the 8-bit image. One reset event draws everything that varies.

**Tech Stack:** As in part 1. `raywarp` 0.4.0 supplies materials, projected textures, a light per environment and occlusion. No new packages.

**Spec:** `docs/superpowers/specs/2026-12-22-photoreal-rendering-design.md`, sections 1 (lighting), 2 (shadow), 3, 4 and 6.

## Why these choices

- **raywarp's own camera effects are not used.** They act on raywarp's image, which has no room in it. Blur, exposure and noise must act on the finished one.
- **Shadows on the room are our own rays**, through `mujoco_warp.rays` and its scene tree, the query that mjlab's ray sensor uses. raywarp has no surface that only catches shadows, and a drawn floor could only darken the floor, not the scanned sofa under the arm.
- **The main light leaves the map.** Kept in both places, it would light the robot twice.

## Global Constraints

All of part 1's, and:

- Run at 512 environments, 212×120, 4 rays per pixel. Measure images/s and GPU memory after every task with `bench.py` on the laptop, and once on kirby at the end. At most 6 GB; part 1 ends at 5.1 GB and 2,079 images/s on the laptop with 128 places. The 900 MB left are shared out as: linear image 160 MB (Task 3), shadows 300 MB (Task 3), camera 200 MB (Task 5). If a task needs more, hold 96 places instead of 128, which frees 1 GB, and say so. Speed is reported, never a reason to drop an effect.
- Every random range lives in one dataclass, `PhotorealRanges`. A range of zero width switches its effect off, and with all of them at zero the images equal the unrandomised ones exactly.
- Textures are CC0 only, kept out of git in a folder of their own with their source. **Downloading them needs Oscar's yes with names and sizes.** Until then Task 4 uses textures generated in code.
- Values about the real camera marked *published* are replaced by measured ones when Oscar's D435i frames arrive.

## Review Focus

1. **A spot without any bright area** (evening, a closed corridor). No main light: no shadow from nowhere, no division by zero, the map unchanged. (Task 1)
2. **Resetting some environments.** Light, materials, exposure and noise change only there; the automatic exposure of the others keeps its state. (Tasks 2, 5, 6)
3. **A very dark or very bright view after a reset.** The first image is already exposed; it is not black or white for the first second. (Task 5)
4. **The table or a box at the same height as the scanned floor or touching it.** No speckled shadow from rays that hit the surface they start on. (Task 3)
5. **The same seed.** Two runs give the same images, noise included, and environment 3 looks the same whether 4 or 512 are drawn. (Tasks 5, 6)

## Files

| File in `src/pal_mjlab/photoreal/` | Responsibility |
|---|---|
| `light.py` (new) | Brightness of clipped areas; the main light and the map without it |
| `foreground.py` | Takes the main lights; materials; ambient occlusion |
| `shadows.py` (new) | How much light the simulated scene takes from the scanned surfaces |
| `materials.py` (new) | What each part of the robot, table and boxes is made of |
| `room.py` | Writes linear light instead of the final image; applies the shadows |
| `camera_model.py` (new) | Linear image → what the D435i would have stored |
| `randomize.py` (new) | `PhotorealRanges` and the reset event, which moves here from `sensor.py` |
| `sensor.py` | Runs them in order |

---

### Task 1: The light of a room

**Files:** Create `light.py`; modify `room.py`; test `tests/test_photoreal_light.py`.

**Interfaces:**
- Consumes: `RoomPool.equirect(spot) -> (128, 256, 3) float32`, linear, row 0 up, centre column +x.
- Produces:
  - `MainLight(direction: np.ndarray, colour: np.ndarray, angle: float)`: unit vector towards the light in the room; linear irradiance on a surface that faces it; angular diameter in degrees.
  - `restore_highlights(linear: np.ndarray, white: float, peak: float = 12.0) -> np.ndarray`, and `highlight(linear: wp.vec3, white: wp.float32, peak: wp.float32) -> wp.vec3` for kernels: a colour is multiplied by `1 + (peak - 1) * smoothstep(0.85, 1.0, m / white)`, where `m` is its smallest channel. `white` belongs to a scan: the 99.9th percentile of `m` over its panoramas.
  - `split_light(light_map: np.ndarray) -> tuple[np.ndarray, MainLight | None]`.
  - `RoomPool.lights: list[tuple[np.ndarray, MainLight | None]]`, one per spot. Highlights are restored on the panorama's own pixels, **before** `_unroll` averages them away, and gaps are filled after that.

**What the scans look like** (32 places in the four rooms, measured): the brightest 1% of all directions are 2.3 to 4.8 times as bright as the map's mean, and cover 0.5–7% of it. Their absolute level depends on the scan: the peak is 0.79–0.92 in Google's room and 0.95–0.99 in the others. So a fixed threshold finds nothing in Google's room; contrast finds something nearly everywhere.

- [x] **Step 1: Failing tests.** A map of 0.3 with one 20°×20° area of 1.0 at azimuth 40°, elevation 25°:

```python
def test_main_light_points_at_the_window():
  _, light = split_light(restore_highlights(window_map(azimuth=40, elevation=25), white=1.0))
  assert angle_between(light.direction, towards(40, 25)) < 2.0

def test_splitting_keeps_the_light():
  whole = restore_highlights(window_map(azimuth=40, elevation=25), white=1.0)
  rest, light = split_light(whole)
  for normal in (UP, towards(40, 25), towards(-90, 0)):
    split = irradiance(rest, normal) + light.colour * max(0, light.direction @ normal)
    assert split == pytest.approx(irradiance(whole, normal), rel=0.05)

def test_dim_room_has_no_main_light():
  rest, light = split_light(np.full((128, 256, 3), 0.3, np.float32))
  assert light is None and (rest == 0.3).all()

def test_only_what_is_near_white_is_restored():
  assert restore_highlights(np.full((1, 1, 3), 0.6), white=1.0) == pytest.approx(0.6)
  assert restore_highlights(np.full((1, 1, 3), 0.8), white=0.8) == pytest.approx(9.6)
```

- [x] **Step 2:** `TEST test_photoreal_light.py`. Expected: FAIL, no module `light`.
- [x] **Step 3: Implement.** The main light is the connected area with the most light among the pixels brighter than 3 times the map's mean, if it gives at least 15% of the irradiance on a surface facing it. A uniform map has no such pixels. Its pixels are replaced by the median of the ring around them. Direction and size come from its solid-angle-weighted centre and area.
- [x] **Step 4:** Run again. Expected: 4 passed. Then a numpy-against-kernel test of `highlight` on 1,000 random colours, equal within 1e-5.
- [x] **Step 5:** Print direction, share and size of the main light for every spot of the four baked rooms, and draw it into the light maps. Expected: on a window, a lamp or a sunlit wall in at least 25 of the 32 spots. Otherwise correct the factor 3 and the 15% before going on.
- [x] **Step 6: Commit** "Find the main light of a room".

### Task 2: Main light and shadows on the foreground

**Files:** Modify `foreground.py`, `sensor.py`; test `tests/test_photoreal_foreground.py`.

**Interfaces:**
- Consumes: `RoomPool.lights`.
- Produces: `RaywarpForeground(mj_model, model, data, mount, lights: list[tuple[np.ndarray, MainLight | None]], samples=2)`; `Foreground.set_environment(env_ids, index, yaw, strength: torch.Tensor)`, where `strength` multiplies the main light only (1 = as found).

- [x] **Step 1: Failing tests**, with the grey ball of the existing tests on a drawn grey plate: the side facing the light is at least twice as bright as the other; a shadow falls on the plate on the far side, and moves by 90° ± 5° when yaw turns by 90°; `strength=0` removes it; a spot whose light is `None` equals the present image; environment 1 does not change when environment 0 gets another light.
- [x] **Step 2:** Run. Expected: FAIL, unexpected keyword.
- [x] **Step 3: Implement** with one `rw.Light.sun(..., angle=...)` and `PerWorld(light=["dir", "color", "strength", "radius"])`; the radius is half the light's angle. Mind two signs: raywarp wants the direction in which the light travels, the opposite of `MainLight.direction`, and it turns with the room's yaw like the map does. Shadow rays per light: 4, so that a window gives a soft edge. Turn on raywarp's `contact_ao`, which `FAST` leaves off. It refuses the radial depth that `foreground.py` asks for: ask for planar depth, and multiply by each pixel's ray length to keep `Foreground.distance` along the ray.
- [x] **Step 4:** Run the foreground and sensor tests. Expected: all pass. Bench at 512 environments and write both numbers in the ledger.
- [x] **Step 5: Commit** "Light the foreground with the room's main light".

### Task 3: The robot's shadow on the room

**Files:** Create `shadows.py`; modify `room.py`, `sensor.py`; test `tests/test_photoreal_shadows.py`.

**Interfaces:**
- Consumes: `MainLight` per spot; the point on the scanned surface that `_look` finds for a pixel.
- Produces: `RoomShadows(mj_model, model, data)` with `darken(points: wp.array3d[wp.vec3], normals: wp.array3d[wp.vec3], lights, active, out: wp.array3d[wp.vec3])`: a factor per pixel and channel, 1 where nothing is blocked. `draw_room` gains `shade: wp.array3d[wp.vec3] | None` and writes `wp.vec3` linear light; the sRGB packing moves to the sensor until Task 5.

- [x] **Step 1: Measure first.** Shadows are computed at half size, 106×60, with all six rays of step 3, for 64 environments at a time: at full size and all at once `mujoco_warp.rays` alone would need about 3.3 GB. Record ms per 512 environments and the memory, for meshes as they are and for the robot's collision shapes. Take the meshes if they cost less than 100 ms; otherwise the collision shapes, and say so in the ledger.
- [x] **Step 2: Failing tests** in the synthetic room, which has a flat floor and a known window: under the table the floor is darker than 2 m away by at least 20%; the shadow is on the side away from the window; without a table every factor is exactly 1; a box standing on the floor gives no factor below 1 on pixels more than 1 m from it (no speckles); half the light blocked gives the same factor at 4 and at 512 environments.
- [x] **Step 3: Implement.** Per pixel: 2 rays inside the main light's disc and 4 over the hemisphere, cosine-weighted, from a point 5 mm off the surface, 1.5 m long. Factor = light that arrives ÷ light that would arrive, from the spot's irradiance split of Task 1. Normals come from neighbouring distances in the panorama. Bring the factor to full size with a 5×5 filter that only mixes pixels whose distances agree within 2%.
- [x] **Step 4:** Run; look at 16 environments before and after. Expected: tests pass; table and feet stand on the floor instead of floating.
- [x] **Step 5: Commit** "Let the robot and table shade the scanned room".

### Task 4: Materials

**Files:** Create `materials.py`; modify `demo_scene.py`, `foreground.py`; test `tests/test_photoreal_materials.py`.

**Interfaces:**
- Produces: `robot_material(mesh_name: str) -> SurfaceCfg`; `SurfaceCfg(colour, roughness, metallic, texture: str | None, metres: float)`; `dress(spec: mujoco.MjSpec) -> None`, which assigns them to the drawn geoms only.

- [x] **Step 1: Failing tests:** every drawn mesh of the robot (50 geoms) gets a material on purpose (an unknown name raises, naming it); no geom of another group changes; the compiled model has the same masses, inertias, contacts and frictions as before `dress`; a texture shows on an STL mesh, which has no texture coordinates (variance over the torso above 0 where it was 0); a checkerboard on the forearm moves with it when the elbow bends by 30° (the image of the part, turned back, is the same within 5%).
- [x] **Step 2: Implement.** Parts and materials: torso and leg covers, painted shell (roughness 0.45); arm and gripper bodies, dark anodised aluminium (metallic, 0.4); fingertips, rubber (0.9); fingers, bare aluminium (metallic, 0.35); screws and joints, as their part. Colours from photographs of the robot that Oscar has, otherwise the present greys. raywarp's own projection is fixed to the world, so a texture would slide over a moving arm. `dress` gives every mesh texture coordinates instead: each triangle is projected along the axis of the part that it faces most, with separate corners where the axis changes.
- [x] **Step 3: Check brightness** (design, "Is the foreground right?"): a grey and a chrome ball in each of the four rooms, against raywarp's `QUALITY` preset with 256 rays. Expected: mean brightness within 10%.
- [x] **Step 4: Commit** "Give the robot, table and boxes real materials".

### Task 5: The camera

**Files:** Create `camera_model.py`; modify `sensor.py`; test `tests/test_photoreal_camera_model.py`.

**Interfaces:**
- Consumes: `motion`, pixels moved during the exposure. Nothing makes it yet. For the room it follows from each pixel's distance and the camera's pose one control step earlier, which the sensor has to keep. For robot and objects it is raywarp's motion output (`outputs.motion`), which spans two images 40 ms apart. Both are scaled to the exposure time, and both are 0 on the first image after a reset.
- Produces: `CameraModel(num_envs, mount, device)` with `expose(linear: wp.array3d[wp.vec3], motion: wp.array3d[wp.vec2], active, out: wp.array3d[wp.uint32])`, `reset(env_ids)`, and per-environment tensors `exposure_bias`, `white_balance`, `noise`, `blur`, `tone`.

- [x] **Step 1: Failing tests:** with every effect at zero the output is today's image, bit for bit; a scene four times brighter converges to the same mean within 2% in 1.5 s, and is within 5% on the first image after `reset`; noise has the standard deviation `sqrt(level * gain + read²)` within 5% and differs between images, channels and environments; the same seed repeats it; a white line one pixel wide keeps its total light under blur; a camera that turns at a known speed smears a post in the room by the expected number of pixels, and by none on the first image after a reset; inactive environments keep image and exposure.
- [x] **Step 2: Implement** one kernel per stage, in the order lens blur, motion blur, exposure, white balance, noise, tone curve, 8 bits. *Published* starting values: 69.4° × 42.5°, exposure up to 33 ms, rolling shutter left out. Noise is seeded by environment and image number, not by the batch.
- [x] **Step 3: Commit** "Model the D435i's colour camera".

### Task 6: Everything varies

**Files:** Create `randomize.py` and `demo_env.py`; modify `sensor.py`, `demo_scene.py`, `look.py`; test `tests/test_photoreal_randomize.py`.

**Interfaces:**
- Produces: `PhotorealRanges` (frozen dataclass, one `(low, high)` per quantity in the design's section 6) and `randomize_look(env, env_ids, sensor_name, ranges)`, the only reset event a task needs. `randomize_room` stays and is called by it.

- [x] **Step 1: Failing tests:** all ranges at zero width give the same image as `randomize_room` alone; each range alone changes the image; only the environments being reset change; environment 3 is the same among 4 and among 512 for the same seed.
- [x] **Step 2: Implement.** Starting ranges: main light ×0.4–2.5; its direction ±15°; exposure ±0.7 stops; white balance 3,500–7,500 K against the scan; mounting pose ±1 cm and ±2°; field of view ±2%; box 5–30 cm per side; table 0.6–1.0 m high; 0–4 pieces of clutter. Fields per environment that mjlab must expand first are listed in the event, and a missing one raises.
- [x] **Step 3: The demo environment.** `demo_env_cfg(num_envs, packs) -> ManagerBasedRlEnvCfg`: Kangaroo at its table with the camera as an observation and `randomize_look` as a reset event, holding its pose with the gripper robot's own gains. `look.py` draws from it. It has no rewards; the box task gets its own design. Test: 100 steps at 16 environments with resets in between, no invalid value, robot still standing.
- [x] **Step 4: Commit** "Vary light, materials and camera at every reset".

### Task 7: Does it hold up?

**Files:** Modify `room.py` (swapping), `bench.py`; create `endure.py`; tests in the files of the parts they check.

- [x] **Step 1:** `RoomPool.swap(slots, pack, spots)`: replaces places that no environment stands in, tested by an image of a swapped place equal to that of a fresh pool. A background thread reads files; the copy to the GPU happens between training iterations.
- [ ] **Step 2: One pool for several cameras** (put off until there is a second camera)**.** Today every sensor loads its own 4.2 GB. Sensors of one scene with the same packs and `num_spots` share one `RoomPool`, found through the scene, and one choice of spot and yaw per environment. Test: a second camera adds less than 100 MB at 16 environments, and both see the same wall in the same place.
- [x] **Step 3:** `endure.py --minutes 30`: random resets, swaps and robot poses at 512 environments. Pass: GPU memory constant within 50 MB after the first minute; no invalid value; no pixel without room or robot.
- [ ] **Step 4:** Settle `raywarp==0.4.0` as an optional extra named `photoreal` in supermimic, **after Oscar's yes**, so that `PYTHONPATH` is no longer needed.
- [ ] **Step 5:** Queue `bench.py` on kirby at 512 environments, **after Oscar's yes to push**. Report images/s and memory next to part 1's.
- [x] **Step 6: Commit** "Run the photoreal camera for half an hour".

### Task 8: Real or simulated?

**Blocked on Oscar:** a few hundred colour frames from the robot's torso D435i, at least five rooms, arms in view, streaming mode noted.

- [ ] **Step 1:** Fit noise, tone curve and white balance to the frames; replace the *published* values.
- [ ] **Step 2:** A linear classifier on features of a frozen vision model, trained on four rooms and tested on the fifth, real against simulated. Report its accuracy for part 1's images and after each task of this part (50% = cannot tell). If a task did not lower it, find out why.
- [ ] **Step 3: Commit** "Fit the camera model to the robot's own frames".

---

After this plan the next design is the first pixel policy: Kangaroo picks up a box, a supermimic policy as its whole-body controller, 512 environments.
