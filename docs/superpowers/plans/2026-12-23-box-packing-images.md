# Box Packing Implementation Plan (part 2 of 2): the policy that sees

> **For agentic workers:** each step is built by a session of its own, test first; checkboxes track progress. Part 1 is `2026-12-23-box-packing-true-state.md`.

**Status:** written on 2026-12-23 after Oscar approved the design and asked for the camera training to be ready to launch on 2026-12-24, 8:00.

**Goal:** `Mjlab-Packing-Camera-Pal-Kangaroo` trains on kirby from the images of the upper torso camera, with the scene, rewards and starts of part 1. Tonight it only has to be proven ready: it runs, learns what can be learned in minutes, survives a stop, and its speed and memory are known.

**Architecture:** The camera draws at 10 Hz, a frozen DINOv3 turns each image into 448 patches, and those are kept once per image. A learned attention layer reads each image once. An LSTM runs at the control rate, 50 Hz, on the newest reading and the robot's own state. The critic knows the true state and needs no memory. PPO is rsl_rl's, with one more term: the network has to say where box and crate are.

**Spec:** `~/exchange/agora/photorealism/2026-12-23_box-packing-design.pdf`, sections 2, 4, 5, 7.

## Global constraints

Those of part 1, and:

- No CNN, no teacher, no pretraining stage. The extra output is not a reward.
- The actor never gets the pose of box or crate, nor the base's height or speed. It gets joints, joint speeds, gripper openings, tilt, turning speed, the actions' targets and the last action, with noise.
- `src/pal_mjlab/tasks/manipulation/rl/` knows nothing about boxes: the next skill uses it as it is.
- rsl_rl is subclassed, not copied where a call to `super()` does it.
- Rooms for training: `scans/training_rooms.txt`. `scans/test_rooms.txt` is never trained on.

## Files

| File in `src/pal_mjlab/tasks/manipulation/` | Responsibility | Step |
|---|---|---|
| `rl/reader.py` (new) | Attention that reads one image's patches | 5 |
| `rl/image_model.py` (new) | The actor: reading, memory, commands, extra output | 5 |
| `rl/image_pool.py` (new) | Rollout storage that keeps every image once | 5 |
| `rl/image_ppo.py` (new) | PPO with the extra output's loss; the runner; its config | 5 |
| `packing/camera.py` (new) | Patches as an observation; the look of the packing scene | 6 |
| `packing/env_cfg.py`, `rl_cfg.py`, `__init__.py`, `evaluate.py` | The camera task beside the true-state one | 6 |

## The interface between environment and learner

One observation dictionary, all tensors with `num_envs` first:

| Group | Shape | What |
|---|---|---|
| `own` | (n, d) | What the robot feels, with noise |
| `critic` | (n, c) | The true-state policy's observation of part 1, without noise |
| `where` | (n, 8) | What the extra output has to say: box x, y, z; crate x, y, z, 0.1 cos 2ψ, 0.1 sin 2ψ. In the robot's heading frame, metres |
| `patches` | (n, 448, 384) float16 | Of the newest image. The same tensor every time, overwritten in place |
| `fresh` | (n, 1) bool | Whether the newest image was drawn at this very step |

Robots start episodes at different steps, and a new episode begins with a new image, so images do not come in step for all robots.

---

### Task 9: The network (step 5)

**Files:** Create `rl/reader.py`, `rl/image_model.py`; test `tests/test_image_model.py`.

**Interfaces:**
- `PatchReader(grid=(16, 28), patch_dim=384, own_dim, questions=8, heads=4, width=128, out=256)`: `(patches (m, 448, 384), own (m, d)) -> (m, 256)`. As the test that chose it: learned position per patch, questions that depend on the robot's own state, each answer also says where in the image it looked.
- `ImageModel(rsl_rl.models.MLPModel)`: `own` is normalised; the reading of an image uses `own` of the step at which it was drawn; the LSTM (256, one layer) gets `[reading, own]` at every control step; an MLP (256, 128) gives the 18 commands; one linear layer on the LSTM's output gives `where`. `reset`, `get_hidden_state`, `is_recurrent` as `RNNModel` has them. The current reading is part of the hidden state.
- `as_onnx()`: patches, own, fresh, hidden state in; commands, `where`, hidden state out.

- [ ] **Step 1: Failing tests**
  - `test_step_by_step_equals_whole_sequences`: 40 steps with images and resets at random moments; rollout and learning passes agree within 1e-4.
  - `test_an_old_image_is_not_read_again`: the reader runs once per image, counted.
  - `test_it_remembers`: a target shown in the first image only is still named after 1 s (trained on made-up patches in under a minute).
  - `test_a_new_episode_forgets`.
  - `test_as_good_as_the_test_that_chose_it` (skipped without the pictures in the scratch folder): trained through `where` alone on 8,000 stored pictures, the box is within 5.5 cm (median) in the rooms it never saw.
  - `test_onnx_says_the_same`: within 1e-4 over 20 steps.
- [ ] **Step 2–4:** Fail, implement, pass. **Step 5:** Commit: `Read image patches with attention and memory`.

### Task 10: Learning from images kept once (step 5)

**Files:** Create `rl/image_pool.py`, `rl/image_ppo.py`; test `tests/test_image_ppo.py`.

**Interfaces:**
- `ImageRolloutStorage(RolloutStorage)`: patches go into one flat float16 pool with room for `num_envs * (num_steps / 5 + 2)` images, grown if resets need more; every step only keeps the number of its image. The newest image of each robot moves on to the next rollout. Minibatches are groups of robots and whole sequences.
- `ImagePPO(PPO)`: rsl_rl's update plus `where_loss_coef * smooth_l1(where, target)`, both divided by the target's running spread; logs the median error of box and crate in cm. Mixed precision (bfloat16) for the reader.
- `ImageRunner`: mjlab's runner for manipulation, with these classes; saves everything needed to go on after a stop.
- `ImagePolicyCfg` with defaults: 40 steps per robot and update, 4 minibatches, 5 epochs, learning rate 3e-4 adaptive to a KL of 0.01, `gamma` and `lam` as the true-state task ended up with.

- [ ] **Step 1: Failing tests**
  - `test_every_image_is_kept_once`: counted, with random resets.
  - `test_the_pool_gives_back_what_was_seen`: for every step and robot, bit for bit.
  - `test_same_update_as_rsl_rl`: with made-up patches that never change and the extra term at 0, losses equal those of rsl_rl's PPO with its RNN model on the same data within 1e-4.
  - `test_it_learns_to_look`: a toy task, reward for commanding the place of a marked patch; solved in under 2 minutes on the laptop, and not solved with the patches blanked.
  - `test_going_on_after_a_stop`: the same weights, optimiser, normaliser and iteration.
  - `test_memory_stays_flat` over 20 updates.
- [ ] **Step 2–4:** Fail, implement, pass. Report the time of one update for 512 robots, and memory per 1,000 robots.
- [ ] **Step 5:** Commit: `Train image policies with every image kept once`.

### Task 11: The camera task (step 6)

**Files:** Create `packing/camera.py`; modify `packing/env_cfg.py`, `rl_cfg.py`, `__init__.py`, `evaluate.py`; test `tests/test_packing_camera.py`.

**Interfaces:**
- `packing_camera_env_cfg(rooms, textures, backbone, num_envs)`: part 1's scene, rewards, starts and penalties without a change, plus `PhotorealCameraCfg(period=0.1)`, `randomize_look` with tables, crate blues and label, and cardboard in many shades for the box.
- `Patches`: observation term that encodes only the images that are new, in batches of fixed size, and tells `fresh`.
- Folders come from the command line or from `PAL_PHOTOREAL_DATA`, never from the code.
- `evaluate --rooms FILE` for known and unseen rooms, by crate height, box size and distance, with a film that shows the camera's picture beside the scene.

- [ ] **Step 1: Failing tests**: the groups and shapes above; the actor's observation holds no true state (moving the box while the image stays the same changes nothing); image and state belong to the same moment, also right after a reset to a stored start; test rooms are refused in training; the box in the picture lies where `where` says, projected, within 3 pixels.
- [ ] **Step 2–4:** Fail, implement, pass. Look at 24 pictures from each kind of start.
- [ ] **Step 5:** Commit: `Add the packing task from camera images`.

### Task 12: Is it ready? (step 6, with the supervising session on kirby)

- [ ] **Step 1:** Laptop, 128 robots, 10 minutes: the error of `where` falls under 8 cm, rewards rise from the easy starts, memory is flat, nothing is NaN.
- [ ] **Step 2:** Kirby, plain `tsp` jobs with the card to itself: 512, 1,024, 2,048 and 4,096 robots, 3 minutes each: images/s, seconds per update, memory. The supervising session chooses.
- [ ] **Step 3:** Kirby, the chosen number, 30 minutes, stopped and continued once: the curves go on where they stopped; success from the easy starts rises; the time split between physics, drawing, encoding and learning is known.
- [ ] **Step 4:** The exact launch command, how to continue it, what to look at after 1, 3 and 12 hours, and the pass mark (lifted in at least 5 % of the real starts), in the morning report. Nothing long is started before Oscar says so.

## After Oscar launches it

One night, then design step 4's decision: go on, or make the true-state policy the teacher. The final judgement is design step 5: 1,000 real starts, known and unseen rooms.
