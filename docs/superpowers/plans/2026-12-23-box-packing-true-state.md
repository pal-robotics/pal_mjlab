# Box Packing Implementation Plan (part 1 of 2): scene, starts, true state

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Status: approved by Oscar on 2026-12-23, 20:15, with the design.** What he added:

- DINOv3 without the CNN, the extra output, the limits (5 %, 90 %, 5 points, three nights) and all calls marked * in the design: yes.
- A small reward for keeping the box in view is allowed (Task 2).
- As many robots as is best, by measurement, up to 4,096, also beyond 13 GB (Task 4).
- All processed rooms are kept. The smeared views only leave a clean subset, which training uses; tests may use everything (Task 3).
- Each logical step is built in a session of its own. The supervising session checks every step, merges it into `feat/box-packing`, and passes the stops below in Oscar's place while he is away until 2026-12-24, 8:00. The films and numbers go into the morning report.

**Goal:** Kangaroo stands at a table and puts one small cardboard box into the eurobox, first with a policy that knows the true state. That proves the scene, the rewards and the starts before any night of images.

**Architecture:** A new package, `tasks/manipulation/packing/`, on top of what exists: `UpperBodyActionCfg` with `wbc_v2009`, the moving grippers, the crates of `BOXES`, the photoreal camera. Episodes begin at stored states of four kinds; a sampler prefers those that succeed about two times in three. The true-state policy is a plain MLP trained with mjlab's PPO.

**Tech stack:** mjlab 1.6.0, MuJoCo and mujoco_warp 4.2.0, rsl_rl, PyTorch. No new packages, no change of the lock file.

**Spec:** `~/exchange/agora/photorealism/2026-12-23_box-packing-design.pdf`

**Part 2** is `2026-12-23-box-packing-images.md`: the image policy, up to a training that is ready to launch. Design steps 4 and 5.

## You get a result, and we stop, after

| Task | Design step | What you see |
|---|---|---|
| 4 | 1 | The scene in the viewer; speed and memory on kirby with 512 to 4,096 robots |
| 6 | 2 | A film of grasps that hold |
| 8 | 3 | Success of the true-state policy from the real start. It passes at 90 % |

## Global constraints

- Each session works in its own worktree, on a branch from `feat/box-packing`. Only the supervising session merges. Nothing is pushed without Oscar's word.
- No reward for a certain hand, path or pose, or for scripted stages. The one for keeping the box in view stays small.
- Control at 50 Hz (`decimation=4`, `timestep=0.005`), `grasping_solver_cfg()`, images every 0.1 s, episodes of 10 s.
- Success is only ever reported from the real start.
- Every random range lives in one frozen dataclass, `PackingRanges`. A range of zero width fixes its value.
- GPU work on kirby goes through `tsp`, as the plain command.
- Nothing outside `photoreal/` imports raywarp. The true-state task runs without a camera.

## Review focus

1. **Resetting some robots only.** The others keep box, crate, targets and gripper force to the last bit. (Tasks 1, 5)
2. **A box that leans on the rim or stands on the crate's edge** is not inside. (Task 2)
3. **A hand that still touches the box inside the crate** is not done, however well the box lies. (Task 2)
4. **A restored grasp** holds as well as when it was stored, also when it goes to another robot. (Tasks 5, 6)
5. **All starts of one kind fail, or none exists yet** (own moments at the beginning). The sampler still gives valid starts and at least one in five is real. (Task 7)

## Files

| File in `src/pal_mjlab/tasks/manipulation/` | Responsibility |
|---|---|
| `packing/scene.py` (new) | Robot, table, small box, four crates; `PackingRanges`; the reset event |
| `packing/progress.py` (new) | Where the box is on its way; the three rewards; failures; success |
| `packing/starts.py` (new) | Storing and restoring whole states; the sampler |
| `packing/make_grasps.py` (new) | Command that fills a library of grasps and films them |
| `packing/env_cfg.py`, `packing/rl_cfg.py`, `packing/__init__.py` (new) | The task `Mjlab-Packing-State-Pal-Kangaroo` |
| `packing/evaluate.py` (new) | Success over many episodes from the real start |
| `mdp/actions.py` | `GripperActionCfg`; the upper-body action can store and restore its state |
| `../../robots/pal_kangaroo/pal_pro_gripper.py` | The actuator can store and restore its integral |
| `../../photoreal/scene_pack.py`, `bake_scene.py` | The height of a bake as an option |
| `../../photoreal/encoder.py` (new), `bench.py` | Frozen DINOv3; the speed test with it |

---

### Task 1: The scene

**Files:** Create `packing/scene.py`; test `tests/test_packing_scene.py`.

**Interfaces:**
- Consumes: `BOXES`, `eurobox_weight`, `table_parts`, `get_kangaroo_moving_grippers_robot_cfg`, the `can`-style parking of `demo_env.arrange_table`.
- Produces:
  - `PackingRanges`: table height 0.70–0.90 m, depth 0.65–0.85, width 1.3–1.7, near edge 0.25–0.35 ahead; box long side 0.08–0.15, other two 0.04–0.06, mass 0.05–0.5 kg; crate weight × 0.8–1.2, crate friction 0.2–0.5; `own_crate_share=0.5`; `highest_rim=1.10`.
  - `CRATES = ("eurobox_ribbed_120", "eurobox_ribbed_170", "eurobox_ribbed_240", "eurobox_ribbed_320")`, entities `crate_120` … `crate_320`.
  - `packing_scene_cfg(num_envs, sensors=()) -> SceneCfg`, entities `robot`, `table`, `box` and the crates.
  - `arrange(env, env_ids, ranges)`: reset event. Writes the layout to `env.extras["packing"]`: `crate` (n,) index in use, `table_height`, `box_half` (n, 3).
  - `crate_pose(env) -> (n, 7)` and `crate_height(env) -> (n,)`, of the crate in use.

All four crates are in every scene; the three not in use are parked 30 m behind the robot. So the height changes at every reset, and a stored state fits every robot. The alternative, mjlab's mesh variants, would fix the height per robot.

- [ ] **Step 1: Failing tests**
  - `test_what_is_drawn_stays_in_its_range`: 2,000 resets of 64 robots; every value within `PackingRanges`; rim ≤ 1.10 m; own crate in 45–55 %.
  - `test_box_starts_beside_the_crate`: distance of the box's outline to the crate ≥ 5 cm and to the table's edge ≥ 2 cm.
  - `test_box_can_be_grasped`: its place lies within 0.20–0.80 m ahead and ±0.60 m aside, within reach of one hand; and in the camera's view for some base height and waist turn the action allows.
  - `test_reset_leaves_the_others_alone`: reset robots 0 and 2 of 4; `qpos`, `geom_size` and masses of 1 and 3 are bit for bit equal.
  - `test_nothing_moves_by_itself`: 2 s without action; box and crate move less than 2 mm; the crate is in contact with neither gripper.
- [ ] **Step 2:** `pytest tests/test_packing_scene.py` fails with `ModuleNotFoundError`.
- [ ] **Step 3:** Implement. Placement is by rejection over 64 candidates; if none fits, the crate moves to the far side of the table first.
- [ ] **Step 4:** Tests pass. Measure physics at 512 robots against the scene with one crate (18,149 steps/s on the laptop on 2026-12-23) and report the difference.
- [ ] **Step 5:** Commit: `Add the scene of the packing task`.

### Task 2: Progress, rewards and success

**Files:** Create `packing/progress.py`; test `tests/test_packing_progress.py`.

**Interfaces:**
- Consumes: Task 1's `crate_pose`, `crate_height`; `INNER_LENGTH`, `INNER_WIDTH`, `FLOOR` of `eurobox/shape.py`.
- Produces, each `(env) -> (n,)`:
  - `inside`: the box's centre is within the inner walls, over the floor and at least a quarter of its height under the rim.
  - `way_in`: metres left on the shortest way over the rim. With `clear = rim + 0.08`: outside the opening `max(0, clear - z) + sideways + max(z, clear) - rim`; over the opening `max(0, z - rim)`; inside 0.
  - `hand_distance`: from the box's centre to the nearer `gripper_(left|right)_grasping_link`, which lies 1.4 cm from the middle between the fingertips.
  - `touched`: any gripper geom in contact with the box, from a `ContactSensorCfg` named `box_in_hand`.
  - Rewards: `reach = where(inside, 1, 1 - tanh(hand_distance / 0.2))`; `bring = 1 - tanh(way_in / 0.5)`; `packing_reward = reach * (1 + bring) + 2 * done`, with `done = inside & ~touched`.
  - `in_view`: 1 if the box's centre is within the upper torso camera's picture, by geometry alone (what covers it does not count), or if the box is inside; else 0. Weight 0.1, in both the true-state and the image task, so that a true-state teacher would also learn to look.
  - Terminations: `fallen` (tilt over 60° or base under 0.5 m), `box_lost` (box more than 10 cm under the table top), `packed` (`done` for 1 s without a break, `time_out=True`).

`packed` ends the episode as a time-out, so that PPO still counts the reward to come. As a plain ending it would teach the policy not to finish. Both rewards fall as `1 - tanh`, not as mjlab's bell: 60 cm from the box, or with a tall crate in between, the bell is flat and the policy would feel nothing.

- [ ] **Step 1: Failing tests**, with hand-placed boxes and no simulation steps where possible
  - `test_inside`: centre of the crate yes; on the rim no; beside the crate at the same height no; the same for a crate turned by 37°.
  - `test_way_in_has_no_jumps`: along a path over the rim in 1 mm steps, no change larger than 1.5 mm per step, and it falls all the way once over the wall.
  - `test_lifting_pays`: 5 cm up from the table raises `bring` by at least 0.01 for every crate height, 10 to 40 cm beside the opening. (Worked out: 0.014 at the worst; mjlab's bell of 30 cm gives 0.000 there.)
  - `test_letting_go_pays`: box inside with contact < box inside without contact, wherever the hand is.
  - `test_later_stages_pay_more`: hand at the box < held over the opening < inside < done.
  - `test_in_view`: box in front of the upright robot at 60 cm yes; at 30 cm no, and yes after a crouch; behind it no; inside the crate always yes.
  - `test_looking_never_beats_moving_on`: 0.1 is less than what each later stage adds.
  - `test_packed_needs_a_whole_second`: 49 steps no, 50 yes; one touch starts the count again.
- [ ] **Step 2:** They fail. **Step 3:** Implement. **Step 4:** They pass.
- [ ] **Step 5:** Commit: `Reward a box on its way into the crate`.

### Task 3: The crouch versions of the rooms

**Files:** Modify `photoreal/scene_pack.py`, `photoreal/bake_scene.py`, `photoreal/report.py`; test `tests/test_photoreal_scene_pack.py`.

**Interfaces:**
- Produces: `bake_scene --camera-height FLOAT --height-spread FLOAT` (defaults 1.385 and 0.075, today's), passed on to `make_pack`; `report --heights LOW HIGH`, which compares views over that range of camera heights.
- The bakes themselves were made by the scans session, as `pack_low/` beside `pack/`. The standing versions stay.
- A clean subset of the three rooms with smears: `pack_low_clean/` beside `pack_low/` in `google_room`, `house_kitchen` and `house_living`, from a copy with `scans/keep_places.py`. Nothing is taken out of the others. `scans/training_rooms.txt` and `scans/test_rooms.txt` list the packs of the training and of the final test (`parking_garage`, `leimen_hall`).
- `watch` finds the crouch versions, and `bake_scene` shares one search tree between its render contexts, as `scans/lightly.py` does.

**The setting: 1.26 m, spread 0.17 m**, four panoramas a place as before. Measured on 2026-12-23 with 24 views per height; match to the scan in dB:

| Room | Bake | 1.09 m | 1.17 m | 1.26 m | 1.35 m | 1.43 m |
|---|---|---|---|---|---|---|
| `google_room` | standing | 30.4 | 31.6 | 32.8 | 33.5 | 33.2 |
| | 1.26 ± 0.075 | 32.3 | 33.4 | 33.6 | 32.8 | 31.3 |
| | **1.26 ± 0.17** | 32.6 | 32.6 | 32.6 | 32.6 | 32.3 |
| | two layers, 8 panoramas | 33.2 | 33.8 | 33.7 | 33.6 | 32.5 |
| `mainz_lab` | standing | 28.9 | 30.1 | 31.0 | 31.5 | 31.4 |
| | 1.26 ± 0.075 | 30.8 | 31.6 | 31.5 | 30.8 | 29.4 |
| | **1.26 ± 0.17** | 31.0 | 31.0 | 30.7 | 30.7 | 30.3 |
| | two layers, 8 panoramas | 31.6 | 32.1 | 31.9 | 31.6 | 30.8 |

Eight panoramas gain 0.2 to 1.2 dB, hardly visible, for twice the memory. With `wbc_v2009` the camera looks 29 to 30° down at every height and moves 3 to 6 cm ahead, so the views only change in height.

- [ ] **Step 1: Failing tests**: `test_a_pack_remembers_its_height`; `test_the_default_is_unchanged` (same probe positions as before, to the bit).
- [ ] **Step 2–4:** Fail, implement, pass; the whole photoreal suite still passes.
- [ ] **Step 5:** Commit: `Bake rooms for other camera heights`.

### Task 4: DINOv3 and the number of robots

**Files:** Create `photoreal/encoder.py`; modify `photoreal/bench.py`; test `tests/test_photoreal_encoder.py`.

**Interfaces:**
- Produces: `PatchEncoder(folder: Path, size=(256, 448), device)`, callable on uint8 `(n, 120, 212, 3)` → float16 `(n, 448, 384)`; no gradients. Reads `model.safetensors` itself, because no reader for it is installed. `bench --encoder FOLDER --physics` reports images/s of rendering, encoding, five control steps of the packing scene, and peak memory with 1.6 s of features stored.

- [ ] **Step 1: Failing tests** (skipped without the weights): `test_shape_and_type`; `test_same_as_the_test_that_chose_it` (features of 4 stored pictures equal those of the comparison within 1e-2); `test_nothing_to_train`.
- [ ] **Step 2–4:** Fail, implement, pass.
- [ ] **Step 5:** Commit: `Encode camera images with a frozen DINOv3`.
- [ ] **Step 6:** Show Oscar the scene: `watch` with the packing scene, rooms and the arms moving.
- [ ] **Step 7:** Update kirby's checkouts, then queue the bench there with 512, 1,024, 2,048 and 4,096 robots as plain `tsp` jobs, with the card to itself. The supervising session chooses the number from images/s, memory and learning steps per night.

### Task 5: Commands and whole states

**Files:** Modify `mdp/actions.py`, `pal_pro_gripper.py`; create `packing/starts.py`; test `tests/test_packing_starts.py`.

**Interfaces:**
- Produces:
  - `GripperActionCfg(speed=0.14)`: two numbers in −1 to 1 that move the opening's target, 0 to 0.07 m, by at most `speed * step_dt`; starts open.
  - `target` of both actions as observations, so that the policy knows where it told the robot to go.
  - `state(env_ids) -> dict[str, Tensor]` and `restore(env_ids, state)` on the upper-body action (targets, facing, pose at reset, last raw action, ramp reference), the gripper action (targets) and `GripperActuator` (integral).
  - `StartStates`: one row per state, with robot `qpos`/`qvel`, box and crate poses relative to the robot's origin, sizes, masses, frictions, crate in use, the action states, and `kind`. `capture(env, env_ids)`, `apply(env, env_ids, rows)`, `save(path)`, `load(path)`.

mjlab resets the actions after the reset events. So `restore` only leaves the state with the action, and the action's own `reset` takes it from there instead of starting afresh.

- [ ] **Step 1: Failing tests**
  - `test_gripper_moves_at_its_speed_and_stops_at_its_ends`.
  - `test_a_state_goes_on_as_if_nothing_happened`: hold a box, capture, go on for 50 steps; restore into **another** robot and go on with the same actions; box position differs by less than 2 mm, joints by less than 0.02 rad.
  - `test_without_targets_the_box_slips`: the same without the action states differs by more. This shows that the test can fail.
  - `test_restoring_some_leaves_the_others_alone`.
  - `test_a_normal_reset_is_unchanged`: `tests/test_upper_body_action.py` passes untouched.
- [ ] **Step 2–4:** Fail, implement, pass.
- [ ] **Step 5:** Two commits: `Command the grippers by speed` and `Store and restore whole states`.

### Task 6: Grasps that hold

**Files:** Create `packing/make_grasps.py`; test `tests/test_packing_grasps.py`.

**Interfaces:**
- Produces: `python -m pal_mjlab.tasks.manipulation.packing.make_grasps --out FILE --count 20000 --film FILE.mp4`; a `StartStates` with the kinds `in_hand`, `over_crate` and `inside`.

How a grasp is made: the robot stands upright and its arms go to a random reachable posture; the box appears between the open fingers in a random turn; the gripper closes; the arm shakes for 1 s. It is kept if the box moved less than 1 cm in the hand, nothing else was touched and the robot stands. For `over_crate` the scene is put under the hand, not the hand over the scene. For `inside` the hand opens over the crate, and the state is taken once the box lies.

- [ ] **Step 1: Failing tests** with `--count 64`: every kept grasp, restored, still holds after 2 s without action; both hands occur, each in at least 30 %; no box starts inside a finger, the table or the crate; `over_crate` has `way_in` < 0.15 m.
- [ ] **Step 2–4:** Fail, implement, pass. Report the share of tries that is kept.
- [ ] **Step 5:** Commit: `Make a library of grasps that hold`.
- [ ] **Step 6: Stop.** The film goes to the supervising session: 32 random grasps, shaken.

### Task 7: Which start is used

**Files:** Modify `packing/starts.py`; test `tests/test_packing_sampler.py`.

**Interfaces:**
- Produces: `StartSampler(library, own=4096)`, a reset event that runs after `arrange`.
  - Groups: `real`, `in_hand`, `over_crate`, `inside`, and the policy's own moments split into `own_loose`, `own_held`, `own_over`.
  - Success of a group: running mean over its last 500 episodes, 0.5 before the first.
  - Share of the real start: `max(0.2, success of real)`. The rest is shared by the weight `exp(-((success - 2/3) / 0.2)**2) + 0.05`; empty groups get none.
  - Own moments: each episode stores one state at a random step; the newest 4,096 are kept.
  - Logs success and share of every group.

- [ ] **Step 1: Failing tests**: `test_real_starts_never_go_under_a_fifth` (also with every group at 0 and at 1); `test_all_real_when_it_is_mastered`; `test_prefers_two_in_three`; `test_works_before_there_are_own_moments`; `test_failed_states_are_not_kept` (fallen robot or lost box).
- [ ] **Step 2–4:** Fail, implement, pass.
- [ ] **Step 5:** Commit: `Start episodes where the policy learns most`.

### Task 8: The true-state policy

**Files:** Create `packing/env_cfg.py`, `packing/rl_cfg.py`, `packing/__init__.py`, `packing/evaluate.py`; test `tests/test_packing_task.py`.

**Interfaces:**
- Produces: task `Mjlab-Packing-State-Pal-Kangaroo`; `python -m pal_mjlab.tasks.manipulation.packing.evaluate CHECKPOINT --episodes 1000`.
- Observations of actor and critic: own joints and speeds, gripper openings, tilt, turning speed, targets, last action; box pose, speed, sizes and mass; crate pose and height; table height; `way_in`, `touched`. All positions are in the robot's heading frame.
- 18 actions: 16 upper body, 2 grippers. PPO as mjlab's cube task (MLP 512, 256, 128), 4,096 robots, `gamma` 0.99.
- Penalties to begin with: action rate −0.01, joint limits −10, forces over 100 N between gripper or arm and table or crate −0.01 per step.

- [ ] **Step 1: Failing tests**: the task is registered and resets; the observation has no NaN after 200 random steps; its order is written down in the test; `evaluate` uses real starts only.
- [ ] **Step 2–4:** Fail, implement, pass. Then the whole suite once.
- [ ] **Step 5:** Commit: `Add the packing task with the true state`.
- [ ] **Step 6:** Laptop, 10 minutes, 1,024 robots: rewards rise, no NaN, no reset storms. Look at the policy in the viewer.
- [ ] **Step 7:** Queue it on kirby as a plain `tsp` command with `timeout 4h`.
- [ ] **Step 8: Stop.** Report to the supervising session success over 1,000 real starts with its uncertainty, by crate height, box size and distance, and a film of successes and failures. Under 90 %: say which stage fails, and what would change it.

## Not in this part

Images as observation, several boxes, other objects on the table, lifting the crate, the real robot.
