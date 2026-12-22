# Photoreal Rooms Implementation Plan (part 1 of 2)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Kangaroo at a table, drawn with physically based materials inside real scanned rooms, a different room per environment, as a camera sensor any mjlab task can add.

**Architecture:** Scans are baked offline into *scene packs*: panoramas of colour and distance around places where the robot can stand. At run time a foreground renderer draws robot and objects (linear colour, coverage, distance), and a Warp kernel fills the rest of each image from the two nearest panoramas. An mjlab sensor owns both and hands out `uint8` images.

**Tech Stack:** Python 3.13, MuJoCo and mujoco_warp 4.2.0, warp-lang 1.20.1, mjlab (pinned ee7df0329), torch, numpy, Pillow, tyro; `raywarp` 0.4.0 if Task 1 accepts it.

**Spec:** `docs/superpowers/specs/2026-12-22-photoreal-rendering-design.md`

## Why two parts

Task 1 decides who shades the foreground. Materials, room lighting and shadows are built on that answer, so their tasks would be guesses today. This part covers steps 1–3 of the design's order of work and ends with rooms behind the robot, measured. Part 2 is written right after Task 1 and covers the rest:

| Part 2 | Design section |
|---|---|
| Lamp brightness, main light, blurred reflections per spot; materials of the robot, the table and boxes; CC0 textures; the robot's shadow on the scanned floor; grey and chrome ball test | 1 (lighting), 2, 3 |
| D435i model: blur, exposure, white balance, noise, tone curve; pose and field-of-view errors | 4 |
| Randomisation, demo environment, one set of panoramas shared by several cameras, swapping packs when there are more scans than fit, 30-minute endurance test, real-or-simulated classifier | 5, 6, tests |

## Measured while planning

Laptop, 212×120, 48 views with the camera anywhere within ±30 cm sideways and ±15 cm in height of the spot, synthetic furnished room, against native splats:

| Panoramas | Lookup | PSNR | Cost per image |
|---|---|---|---|
| 1 | nearest | 28.3 dB | |
| 4 | nearest | 31.3 dB | |
| **4** | **both of the two nearest, 4 steps, blended where they agree** | **32.2 dB** | **12 µs** |
| 4 | second only if the first misses | 30.9 dB | 8 µs |
| 8 | both of the two nearest | 32.2 dB | |

Blending was measured with 6 steps; without blending, 4 and 6 steps give the same 31.9 dB. 448-pixel faces are no better than 320 (32.3 dB). Marching along the ray is no better and three times slower. What is left is thin lines at furniture edges.

## Global Constraints

- Work on `pal_mjlab`, branch `feat/photoreal`. Run from the repository root with supermimic's environment: `PY=../supermimic/.venv/bin/python`. Never `uv sync` or change `pal_mjlab`'s own lock (MuJoCo 3.11).
- All new code is in `src/pal_mjlab/photoreal/`. Nothing outside that folder imports it, and the registered tasks and their robots do not change.
- No forks and no patches of mjlab, mujoco_warp or raywarp.
- Colour is linear in every GPU interface and 8-bit sRGB in files and final images. Distances are metres along the ray. Rooms are z-up, in metres.
- Images are 212×120, field of view 42.5° vertical. A new image every 0.04 s (25 Hz) at 50 Hz control. Panorama faces are 480 pixels (320 until Task 7). 128 spots of 4 panoramas on the GPU.
- Realism before speed (Oscar, 2026-12-22): at least 4 rays per pixel. Speed on kirby is measured at 512 environments, the number Oscar expects to train with, and reported; it is not a pass mark; at most 6 GB of GPU memory.
- kirby only through `tsp`, with plain commands. Pushing the branch, and installing or downloading anything, needs Oscar's yes each time.
- Scans are public ones under CC BY 4.0 (Oscar, 2026-12-22), credited in each pack; InteriorGS only if PAL agrees to its terms. Scenes stay easy to swap: his own scans replace them later.
- Two-space indent, `ruff format` and `ruff check` clean. Test modules start with `pytest.importorskip("mujoco_warp", minversion="4.2")`.
- Test command, referred to as `TEST <file>`: `timeout 58 $PY -m pytest -q -p no:cacheprovider tests/<file>`. Warp's first compile of a kernel can take longer; run it once without the limit.
- One commit per task, short imperative subject, 1–3 line body, trailer `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`.

## Review Focus

1. **Field of view randomised after the first image.** mjlab replaces the model's arrays, and a recorded GPU graph keeps the old ones: the image must change, not stay silently the same. (Task 6)
2. **Some environments reset, others do not.** Only the reset ones may get a new room and an early image; the others keep theirs untouched. (Task 6)
3. **Environments far from the world's origin.** Environment 900 must see the same picture as environment 0 in the same room. (Task 5)
4. **Scans with holes, or a spot that faces one.** The spot is dropped; a scan with no usable spot is an error that names it, never a black background. (Task 4)
5. **Splat files from different tools.** With or without colour bounds or extra harmonics, a truncated download, or not splats at all: correct colours, or an error that names the file. (Task 2)

## Files

| File in `src/pal_mjlab/photoreal/` | Responsibility |
|---|---|
| `__init__.py` | One-line docstring, no imports |
| `camera_mount.py` | Where a camera sits on the robot; the torso D435i |
| `foreground.py` | The foreground interface and its raywarp implementation |
| `demo_scene.py` | Kangaroo at a table with three objects |
| `splats.py` | Reading splat files |
| `cubemap.py` | Directions ↔ panorama pixels, in numpy and Warp |
| `bake.py` | Splats → panoramas; native splat images for reference |
| `scene_pack.py` | Standing spots, and the pack on disk |
| `room.py` | Panoramas on the GPU and the per-pixel lookup |
| `sensor.py` | The mjlab camera sensor and its reset event |
| `bake_scene.py`, `report.py`, `bench.py` | Command lines: make a pack; contact sheet and PSNR; speed and memory |

`tests/photoreal_rooms.py` holds the synthetic room shared by the tests.

---

### Task 1: The foreground, and whether raywarp draws it

**Files:**
- Create: `src/pal_mjlab/photoreal/{__init__,camera_mount,foreground,demo_scene,bench}.py`
- Test: `tests/test_photoreal_foreground.py`

**Interfaces:**
- Produces:

```python
@dataclass(frozen=True)
class CameraMount:
  name: str
  body: str                                  # full name in the scene, "robot/..."
  pos: tuple[float, float, float]
  quat: tuple[float, float, float, float]    # w, x, y, z; MuJoCo camera axes
  fovy: float
  width: int = 212
  height: int = 120
  def add_to(self, spec: mujoco.MjSpec) -> None: ...

TORSO_D435I = CameraMount(
  "torso_front_up", "robot/pelvis_2_link",
  (0.12103, 0.0325, 0.4193), (0.61237, 0.35355, -0.35355, -0.61237), 42.5)

class Foreground(Protocol):
  linear: wp.array      # vec3 (num_envs, height, width), already multiplied by coverage
  coverage: wp.array    # float32 (num_envs, height, width), 0 to 1
  distance: wp.array    # float32 (num_envs, height, width), inf where nothing was hit
  def set_environment(self, env_ids: torch.Tensor, index: torch.Tensor, yaw: torch.Tensor) -> None: ...
  def draw(self, active: wp.array) -> None: ...   # int32 (num_envs,), 0 leaves an image as it is

class RaywarpForeground:   # implements Foreground
  def __init__(self, mj_model, model, data, mount: CameraMount,
               environments: list[np.ndarray]): ...   # each (h, 2h, 3) float32, linear, z up

def manipulation_scene_cfg(num_envs: int, sensors: tuple[SensorCfg, ...] = ()) -> SceneCfg: ...
```

- [ ] **Step 1: Ask Oscar** for a yes to install `raywarp==0.4.0` (PyPI, Apache-2.0, 83 MB wheel, alpha) outside every project environment. With it: `uv pip install --no-deps --target <scratchpad>/raywarp raywarp==0.4.0`, and put that folder on `PYTHONPATH` for this task. No project file changes yet.

- [ ] **Step 2: Write the failing tests.** Those that draw use `pytest.importorskip("raywarp")`.

```python
def test_mount_is_where_the_full_model_has_the_camera():
  # pose of torso_front_up_rgbd_camera_color_optical_frame in pelvis_2_link, kangaroo_full.xml
  assert np.allclose(TORSO_D435I.pos, position, atol=1e-4)
  assert angle_between(TORSO_D435I.quat, optical_frame_as_mujoco_camera) < 0.01  # degrees

def test_draws_the_robot():                       # manipulation_scene_cfg(2)
  hit = coverage > 0.5
  assert 0.05 < hit.mean() < 0.95
  assert np.isfinite(distance[hit]).all() and np.isinf(distance[coverage == 0]).all()

def test_white_ball_in_a_white_room_disappears(): # albedo 1, matt, environment radiance 1
  assert np.allclose(linear[coverage > 0.99], 1.0, atol=0.1)
  edge = (coverage > 0.05) & (coverage < 0.95)
  assert edge.any() and np.allclose(linear[edge].mean(-1), coverage[edge], atol=0.1)

def test_each_environment_has_its_own_light():    # environments [red, blue], envs 0 and 1
  assert red_over_blue(linear[0]) > 3 and red_over_blue(linear[1]) < 1 / 3

def test_light_turns_with_yaw():                  # one bright side at +x, ball seen from above
  assert brightest_side(yaw=0) == "+x" and brightest_side(yaw=np.pi / 2) == "+y"

def test_moving_the_robot_changes_the_replayed_image():
  # draw, move the base 10 cm, forward, draw: equals a fresh renderer's image of the new pose
  assert np.abs(replayed - fresh).max() < 1e-3 and np.abs(replayed - before).max() > 0.05

def test_inactive_environments_keep_their_image():  # active = [1, 0]
  assert (linear[1] == before[1]).all() and (linear[0] != before[0]).any()
```

- [ ] **Step 3: Run `TEST test_photoreal_foreground.py`.** Expected: import error, no `pal_mjlab.photoreal`.

- [ ] **Step 4: Implement `CameraMount` and `manipulation_scene_cfg`.** Robot: `get_kangaroo_moving_grippers_robot_cfg()`, base at its default pose, arms forward: `arm_left_1_joint` 0.24, `arm_right_1_joint` −0.24, `arm_.*_2_joint` 1.32, `arm_left_3_joint` 1.57, `arm_right_3_joint` −1.57, `arm_.*_4_joint` 1.75. Table: top 0.6 × 1.2 × 0.04 m centred at (0.72, 0, 0.78), four 4 cm legs. Free bodies on it: 6 cm cube, cylinder of radius 33 mm and height 110 mm, ball of radius 35 mm. Everything drawn is in geom groups 0–2; the ground plane is not drawn (group 4).

- [ ] **Step 5: Implement `RaywarpForeground`.** These names come from raywarp's documentation and have not been run; where one differs, follow the installed package. Scene from `raywarp.integrations.mujoco.scene(mj_model, model, data, adapter=Options(geom_groups=(0, 1, 2), use_skybox=False), lighting=rw.Lighting(envmap=environments))`; `rw.Renderer(..., per_world=rw.PerWorld(env=["id", "yaw"], camera=["fovy"]))`; settings `rw.FAST` with outputs `hdr`, radial `depth` with miss `inf`, and `rgb` with `alpha=True` for coverage; environment as light but not as background; graph from `Renderer.capture`, recorded at the first `draw` and again on `rw.StaleBinding`.

- [ ] **Step 6: Run the tests.** Expected: 7 passed. A failure that needs a change inside raywarp counts against it; write down which.

- [ ] **Step 7: Implement `bench.py`:** `$PY -m pal_mjlab.photoreal.bench --num-envs 1024 [--packs DIR ...]`. Draws `manipulation_scene_cfg` for 5 s after 2 s of warm-up, with the base jittered ±30 cm and `wp.synchronize()` around each frame. Prints one JSON line: `num_envs, foreground_images_per_s, room_images_per_s, total_images_per_s, gpu_mib`. The room columns stay `null` until Task 6. Run it on the laptop at 512 and 1024.

- [ ] **Step 8: Measure on kirby.** Ask Oscar for a yes to push the branch and install raywarp there, then queue the bench once with `tsp`.

- [ ] **Step 9: Decide, with Oscar.** raywarp is in if all the tests pass with raywarp unmodified, it stays within **4 GB** (6 GB less 1.9 GB of panoramas), and it can give what part 2 needs for realism: shadows, blurred reflections, 4 or more rays per pixel. Its speed on kirby is reported, not the choice. If in, ask Oscar to let supermimic declare `raywarp==0.4.0` as an optional `photoreal` extra: its lock already has MuJoCo 4.2, while an extra in `pal_mjlab` would drag that lock off MuJoCo 3.11. If out, stop: the task for our own shading kernel, behind the same `Foreground`, is written before continuing. Show Oscar the images either way.

- [ ] **Step 10: Commit** "Draw Kangaroo at a table with physically based light".

### Task 2: Reading splat files

**Files:** Create `src/pal_mjlab/photoreal/splats.py`; test `tests/test_photoreal_splats.py`.

**Interfaces:**
- Produces:

```python
@dataclass(frozen=True)
class Splats:
  position: np.ndarray   # float32 (n, 3), metres, z up
  rotation: np.ndarray   # float32 (n, 4), w x y z, unit
  scale: np.ndarray      # float32 (n, 3), standard deviations, metres
  rgba: np.ndarray       # float32 (n, 4), sRGB colour and opacity, 0 to 1

def load_splats(path: Path) -> Splats: ...
def flat_on_floor(splats: Splats, floor_z: float) -> float: ...
```

`load_splats` reads the two PLY kinds: the standard one every splat trainer exports (what our own scans will be) and PlayCanvas' compressed one (InteriorGS). Only the constant colour is used, because mujoco_warp's splats have no view-dependent colour.

- [ ] **Step 1: Write the failing tests.** The test module writes both kinds of file itself.

```python
def test_standard_file():
  # f_dc 0 and opacity 0 in the file are colour 0.5 and opacity 0.5; scale is exp()
  assert np.allclose(s.rgba[0], 0.5) and np.allclose(s.scale[0], np.exp(raw_scale[0]))
  assert np.allclose(s.rotation, expected_wxyz, atol=1e-6)

@pytest.mark.parametrize("colour_bounds", [False, True])   # 12 or 18 chunk properties
@pytest.mark.parametrize("harmonics", [False, True])       # optional third element "sh"
def test_compressed_file(colour_bounds, harmonics):        # 600 splats: 3 chunks, last one short
  assert np.abs(s.position - original.position).max() < 2e-3
  assert np.abs(s.rgba - original.rgba).max() < 1 / 128
  assert (np.abs((s.rotation * original.rotation).sum(1)) > 0.9999).all()

@pytest.mark.parametrize("content", ["truncated", "a mesh ply", "empty"])
def test_bad_file_is_named(content):
  with pytest.raises(ValueError, match="scan.ply"): load_splats(path)

def test_flat_on_floor():      # floor splats, thin axis up, then turned on their side
  assert flat_on_floor(upright, 0.0) > 0.95 and flat_on_floor(turned, 0.0) < 0.05
```

- [ ] **Step 2: Run `TEST test_photoreal_splats.py`.** Expected: import error.

- [ ] **Step 3: Implement.** Compressed layout, 256 splats per chunk, all fields little-endian `uint32`:
  - position and scale: x = bits 31–21, y = 20–11, z = 10–0, each `value / (2^bits − 1)`, interpolated between the chunk's `min_*` and `max_*`; scale is a logarithm.
  - rotation: bits 31–30 are the index of the component left out; the other three, in order, are bits 29–20, 19–10, 9–0, each `(value / 1023 − 0.5) · √2`; the one left out is the positive root. The four are the file's `rot_0..rot_3`, which is w, x, y, z.
  - colour: r, g, b, opacity from the high byte down, `/ 255`; with colour bounds, r, g and b are interpolated between `min_r…` and `max_r…`. Opacity is already an opacity.
  - Colour in a standard file is `0.5 + 0.28209479177387814 · f_dc`, clipped to 0–1; opacity is a logit.

  `flat_on_floor`: of the splats within 5 cm of the floor, the fraction whose thinnest axis is within 20° of vertical. It catches a wrong rotation order on a real scan, which nothing else would show.

- [ ] **Step 4: Run the tests.** Expected: all pass.
- [ ] **Step 5: Commit** "Read Gaussian splat scans".

### Task 3: Panoramas

**Files:** Create `src/pal_mjlab/photoreal/{cubemap,bake}.py`, `tests/photoreal_rooms.py`; test `tests/test_photoreal_bake.py`.

**Interfaces:**
- Consumes: `Splats`.
- Produces:

```python
# cubemap.py
FACE_PIXELS = 320
FACE_AXES: np.ndarray            # (6, 3, 3): right, up, back of the faces +x -x +y -y +z -z
def face_directions(n: int = FACE_PIXELS) -> np.ndarray: ...     # unit, (6, n, n, 3)
@wp.func
def face_pixel(direction: wp.vec3, n: int) -> wp.vec3: ...       # face, column, row (floats)
def srgb_to_linear(x): ...                                       # numpy; the exact curve
def linear_to_srgb(x): ...

# bake.py
@dataclass(frozen=True)
class Probes:
  position: np.ndarray   # float32 (k, 3)
  rgb: np.ndarray        # uint8 sRGB (k, 6, n, n, 3)
  distance: np.ndarray   # float16 (k, 6, n, n), 0 where the scan has a hole
def draw_splats(splats, positions, rotations, fovy, width, height, samples=3) -> tuple[np.ndarray, np.ndarray]: ...
                         # uint8 sRGB (k, h, w, 3) and float32 distance (k, h, w), 0 = hole
def bake_probes(splats: Splats, positions: np.ndarray) -> Probes: ...

# tests/photoreal_rooms.py
def make_room(seed: int = 3, furniture: bool = True) -> Splats: ...
```

- [ ] **Step 1: Write `make_room`.** 7 × 6 × 3 m, centred on x = y = 0, floor at z = 0, 400,000 flat splats on a jittered grid over the six walls (standard deviation 0.75 × spacing in the plane, 0.12 × that across), colours from smooth sine patterns with 10–40 cm features plus one bright window on the +x wall. Furniture: eight checkered boxes 1.5–2.7 m from the centre, half-sizes 0.12–0.4 m and up to 1 m half-height, 9,000 splats each.

- [ ] **Step 2: Write the failing tests.**

```python
def test_directions_and_pixels_agree():
  # face_pixel(face_directions()[f, r, c]) is (f, c, r) to 1e-3, except in the shared border
def test_no_seam_between_faces():
  # a smooth function of direction stored on the faces, looked up along a circle across all
  # edges with bilinear weights, is within 1e-3 of the function
def test_distances_are_the_walls():              # make_room(furniture=False), probe at (0, 0, 1.3)
  assert np.percentile(np.abs(distance - analytic), 99) < 0.02
def test_holes_are_marked():                     # the same room without its ceiling
  assert (distance[0, 4] == 0).mean() > 0.95 and (distance[0, 5] > 0).all()   # up, down
def test_shrinking_averages_light_not_bytes():   # black and white stripes finer than a pixel
  assert abs(int(rgb.mean()) - 188) < 4          # 188 is half the light; averaging bytes gives 128
```

- [ ] **Step 3: Run `TEST test_photoreal_bake.py`.** Expected: import error.

- [ ] **Step 4: Implement.** Each face spans slightly more than 90°, tangent `n / (n − 2)`, so that neighbours share a one-pixel border and bilinear lookups have no seam. Splats go through `mujoco_warp.create_render_context(splat_*=...)` on a model that is one camera on a mocap body, at most 12 views at a time. Faces are drawn at 3× and shrunk by averaging linear colour; the distance is the lower median of the nine samples, because an average would invent surfaces between two objects. A sample with no depth recorded is a hole; a pixel is a hole if five or more samples are.

- [ ] **Step 5: Run the tests.** Expected: 5 passed.
- [ ] **Step 6: Commit** "Bake splat scans into panoramas with distance".

### Task 4: Standing spots and scene packs

**Files:** Create `src/pal_mjlab/photoreal/{scene_pack,bake_scene}.py`; test `tests/test_photoreal_scene_pack.py`.

**Interfaces:**
- Consumes: `Splats`, `load_splats`, `flat_on_floor`, `bake_probes`, `Probes`.
- Produces:

```python
FORMAT_VERSION = 1
HEADINGS = 24                          # one every 15°, 0 along +x, counter-clockwise
PROBE_OFFSETS = ((.15, .15, .075), (-.15, -.15, .075), (.15, -.15, -.075), (-.15, .15, -.075))

@dataclass(frozen=True)
class ScenePack:
  name: str; source: str; licence: str
  floor_z: float; camera_height: float
  spot_xy: np.ndarray                  # float32 (s, 2): the camera's place on the floor plan
  clear_headings: np.ndarray           # bool (s, HEADINGS)
  probes: Probes                       # (s * 4), spot by spot, in the order of PROBE_OFFSETS
  def save(self, folder: Path) -> None: ...
  @staticmethod
  def load(folder: Path) -> "ScenePack": ...

def find_floor(splats: Splats) -> float: ...
def find_spots(splats, floor_z, camera_height, count) -> tuple[np.ndarray, np.ndarray]: ...  # xy, clear_headings
def make_pack(splats, name, source, licence, camera_height=1.385, spots=8) -> ScenePack: ...
```

The camera is 1.385 m above the floor in the robot's default pose.

- [ ] **Step 1: Write the failing tests** on `make_room()`.

```python
def test_floor():
  assert abs(find_floor(make_room()) - 0.0) < 0.02
def test_spots_have_room_to_stand_and_work():
  # for every spot and clear heading: no box within 0.35 m, none in the 1 m × 1 m ahead
def test_no_heading_faces_a_wall_closer_than_a_metre(): ...
def test_spot_that_faces_a_hole_is_dropped():       # the +x wall removed
  assert not clear_headings[:, headings_within_45_degrees_of_plus_x].any()
def test_scan_without_a_usable_spot_is_an_error():  # only the ceiling left
  with pytest.raises(ValueError, match="attic"): make_pack(ceiling, name="attic", ...)
def test_pack_survives_the_disk():
  # every field equal after save and load; scene.json has source, licence, scale 1.0 and up "z"
def test_pack_of_another_version_is_refused():      # scene.json with format 0
  with pytest.raises(ValueError, match="format 0"): ScenePack.load(folder)
```

- [ ] **Step 2: Run `TEST test_photoreal_scene_pack.py`.** Expected: import error.

- [ ] **Step 3: Implement.** Floor: the lowest 5 cm layer holding at least 20% as much flat splat area as the fullest one. Occupancy: a 5 cm grid of splats between 0.1 m and 1.9 m above the floor, opacity-weighted; a cell counts as free only if the scan has floor there. Candidates every 25 cm; a heading is clear when the metre ahead, 1 m wide, is free. Bake the candidates' panoramas, then drop every heading where more than 1% of what the camera can see (±45° around the heading, from level to 65° down) is a hole, and every spot with fewer than 3 clear headings. Keep `count` spots, each time the one farthest from those kept. On disk: `scene.json`, and `rgb.npy` and `distance.npy` so that they can be memory-mapped.

- [ ] **Step 4: Run the tests.** Expected: 7 passed.

- [ ] **Step 5: Implement the command line** `$PY -m pal_mjlab.photoreal.bake_scene SCAN.ply --out FOLDER --name N --source S --licence L [--spots 8]`. It prints the number of splats, floor height, spots kept and dropped, and `flat_on_floor`, with a warning below 0.5: "splats on the floor are not flat: wrong rotation order or up axis?". Run it on `make_room()` saved as a standard file. Expected: a folder of about 12 MB per spot.

- [ ] **Step 6: Commit** "Find standing spots and store scans as scene packs".

### Task 5: The room behind the robot

**Files:** Create `src/pal_mjlab/photoreal/{room,report}.py`; test `tests/test_photoreal_room.py`.

**Interfaces:**
- Consumes: `ScenePack`, `face_pixel`, `draw_splats`, the arrays of `Foreground`.
- Produces:

```python
class RoomPool:
  def __init__(self, packs: Sequence[Path], num_spots: int = 128, device: str = "cuda:0"): ...
  num_spots: int                       # at most what the packs hold
  clear_headings: torch.Tensor         # bool (num_spots, HEADINGS)
  def equirect(self, spot: int, height: int = 128) -> np.ndarray: ...   # linear, for Foreground

class EnvRooms:                        # which room each environment stands in
  def __init__(self, num_envs: int, device: str): ...
  spot: wp.array                       # int32 (num_envs,), -1 until one is drawn
  yaw: wp.array                        # float32 (num_envs,): turns the simulation into the room
  origin: wp.array                     # vec3 (num_envs,): world point on the floor under the
                                       # nominal camera; it lands on the spot

def draw_room(pool, rooms, cam_pos, cam_mat, fovy, foreground, active, out) -> None: ...
                                       # out: uint32 RGBA8 sRGB (num_envs, height, width)
```

- [ ] **Step 1: Write the failing tests.** Room: a pack of `make_room()`; reference: `draw_splats` at the same pose; foreground arrays empty unless said.

```python
def test_close_to_the_real_splats():   # 48 poses, ±30 cm, ±15 cm, any clear heading, 30° ± 11° down
  assert psnr(images, reference) > 31.5            # 32.2 while planning
def test_same_room_far_from_the_origin():
  # origins (0, 0, 0) and (180, -240, 0), same spot, yaw and offset
  assert np.abs(near.astype(int) - far.astype(int)).max() <= 2
def test_covered_pixels_are_the_foreground():
  # coverage 1 with linear 0.2: exactly sRGB(0.2); coverage 0.5: linear light 0.1 + half the room
def test_inactive_environments_keep_their_image(): ...
def test_equirect_matches_the_panorama():          # the bright window is at +x, azimuth 0
```

- [ ] **Step 2: Run `TEST test_photoreal_room.py`.** Expected: import error.

- [ ] **Step 3: Implement.** On the GPU: `uint32` RGBA8 and `float16` distance, 6 bytes per pixel, 1.9 GB for 128 spots. Skip the lookup where coverage is 1. The lookup, for a camera at `c` and a ray `d` in room coordinates:

```python
# distance_at(p, v): stored distance of probe p in direction v, nearest pixel; a hole is 20 m
# colour_at(p, v):   linear colour of probe p in direction v, bilinear
for p in two_nearest_probes(c):
  o = c - position[p]
  t = distance_at(p, d)
  repeat 4 times:
    q = o + d * t
    t = max(0.05, t + distance_at(p, q) - length(q))
  q = o + d * t
  miss[p] = abs(distance_at(p, q) - length(q)) / length(q)

if both misses < 0.01:                     # both panoramas see a surface on this ray
  if the two t differ by less than 3%:     blend the two colours, each weighted by the
                                           camera's distance to the other probe
  else:                                    the nearer surface
else:                                      the probe with the smaller miss
out = srgb8(foreground.linear + (1 - coverage) * colour)
```

- [ ] **Step 4: Run the tests.** Expected: 5 passed.

- [ ] **Step 5: Implement `report.py`:** `$PY -m pal_mjlab.photoreal.report SCAN.ply PACK --out sheet.png`. For each spot, 4 random poses in range: splats, baked, and difference × 3 side by side; prints PSNR over all, of the worst view, and the share of pixels wrong by more than 40/255. Run it on the synthetic pack and look at the sheet.

- [ ] **Step 6: Commit** "Put baked rooms behind the foreground".

### Task 6: The mjlab camera

**Files:** Create `src/pal_mjlab/photoreal/sensor.py`; modify `bench.py`; test `tests/test_photoreal_sensor.py`.

**Interfaces:**
- Consumes: everything above.
- Produces:

```python
@dataclass
class PhotorealCameraCfg(SensorCfg):
  mount: CameraMount = TORSO_D435I
  packs: tuple[str, ...] = ()
  num_spots: int = 128
  period: float = 0.04                 # seconds between images; 0 draws at every step
  foreground: Callable[..., Foreground] = RaywarpForeground
  def build(self) -> "PhotorealCamera": ...

@dataclass
class PhotorealImages:
  rgb: torch.Tensor                    # uint8 (num_envs, height, width, 3)

class PhotorealCamera(Sensor[PhotorealImages]): ...

def randomize_room(env, env_ids: torch.Tensor | None, sensor_name: str) -> None: ...  # reset event
```

`rgb` has the shape of mjlab's own camera, so `mjlab.tasks.manipulation.mdp.observations.camera_rgb` reads it unchanged.

- [ ] **Step 1: Write the failing tests.** `foreground` is a small stub that draws nothing where the test is not about light, so these run without raywarp.

```python
def test_camera_rgb_reads_it():                    # ManagerBasedRlEnv, 4 envs, two resets
  assert obs["camera"].shape == (4, 3, 120, 212) and 0.05 < obs["camera"].mean() < 0.95
def test_image_before_a_room_is_drawn_is_an_error():
  with pytest.raises(RuntimeError, match="randomize_room"): scene["camera"].data
def test_new_image_every_second_step():            # moving base, 50 Hz control
  assert changed_at_steps == [0, 2, 4, 6]
def test_reset_changes_only_that_environment():    # reset env 1 of 3 on an off step
  assert image_changed.tolist() == [False, True, False]
def test_reading_twice_gives_the_same_image(): ...
def test_field_of_view_changed_after_the_first_image():
  # sim.expand_model_fields(("cam_fovy",)), env 1 to 30°, next image
  assert images_differ(env=1) and not images_differ(env=0)
def test_headings_are_clear():                     # 1000 draws
  assert pool.clear_headings[spot, heading_bin(yaw)].all()
def test_light_and_room_turn_together():           # raywarp; matt ball, yaw 0 and 90°
  assert side_of_window_in_image == side_of_ball_that_is_bright
```

- [ ] **Step 2: Run `TEST test_photoreal_sensor.py`.** Expected: import error.

- [ ] **Step 3: Implement.**
  - `edit_spec` adds the mount's camera. `requires_sensor_context` stays `False`: mjlab's own renderer is not involved.
  - `reset(env_ids)` and `update(dt)` only move a clock per environment. An environment is due when its clock reaches `period` (within half a physics step), and always after a reset. The clock of the environments that were drawn restarts at the next `update`, not when the image is read, so that reading twice, or after a second `forward()`, draws the same ones again.
  - `_compute_data` draws the due environments: foreground, then room.
  - The GPU graph is recorded at the first image, and again when the address of `cam_xpos`, `cam_xmat` or `cam_fovy` has changed.
  - `randomize_room` picks a spot, one of its clear headings plus up to ±7.5°, and sets `EnvRooms` (origin from `env.scene.env_origins` and the camera's place in the default pose) and the foreground's environment together. `EnvRooms.yaw` turns the simulation into the room, and `Foreground.set_environment` turns the room's light around the simulation, so the second gets **minus** the first.

- [ ] **Step 4: Run the tests.** Expected: 8 passed.
- [ ] **Step 5: Fill the room columns of `bench.py`** and run it on the laptop at 512 and 1024, on a pack of `make_room()`.
- [ ] **Step 6: Check the rest still stands:** `TEST test_kangaroo_moving_grippers.py`, and `git diff 4a1ab8c --stat -- src/pal_mjlab/robots src/pal_mjlab/tasks`. Expected: 6 passed, and an empty diff.
- [ ] **Step 7: Commit** "Add a photoreal camera sensor for mjlab scenes".

### Task 7: Real scans, and the numbers

**Files:** Modify the spec (measured tables), `src/pal_mjlab/photoreal/bake.py` only if a mark is missed.

- [x] **Step 1: Get at least three scans Oscar has cleared**: public ones under CC BY 4.0 for now, our own rooms exported as standard splat PLY once Oscar has scanned them. Stand them upright, in metres, with `level_scan`. Record source and licence in each pack.
- [x] **Step 2: Bake them and run `report.py` on each.** `flat_on_floor` must be above 0.5. Pass: at least 32 dB, and no ghost edge wider than 2 pixels in the sheet.
- [x] **Step 3: If it falls short**, first clean the panoramas' edges in `bake_probes`: a pixel whose nine samples differ in distance by more than 5% takes colour and distance from the farther group only. Then try probes farther apart (±0.2 m, ±0.1 m). Not more probes or more pixels: neither helped while planning. Report each attempt's numbers.
- [x] **Step 4: Measure on kirby** with one `tsp` job of `bench.py` at 512 environments (after Oscar's yes to push). Report whole images/s, and what the room adds. Pass: at most 6 GB.
- [x] **Step 5: Put the numbers in the spec**, replacing the synthetic ones, and send Oscar the contact sheets and a grid of 16 environments.
- [x] **Step 6: Commit** "Measure the baked rooms on real scans".

**What came out differently.** Real scans needed more than this task foresaw: `level_scan`, a floor finder that is not fooled by reflections, distances for dark surfaces, and above all another lookup. The one planned here ate table corners and chair legs, which no made-up room had shown. The results are in the design under "Measured on real scans". A fresh review of the branch then found, among smaller things, that a robot turned at reset could face an unscanned part of the room; the room is now placed by the camera's real pose. Kirby was measured with the first lookup only.
