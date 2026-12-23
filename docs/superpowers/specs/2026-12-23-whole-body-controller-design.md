# A supermimic controller under the manipulation policies: design

Status: approved 2026-12-23.

## Why

The manipulation policies will not learn to balance: a trained supermimic controller keeps
Kangaroo up, and the new policy commands it. Until now nothing balanced the robot, so the
demo held it by the pelvis. Playing and training must both run the controller, and changing
it must be one setting. The first one is `wbc_v2009`.

## What the controller is

`wbc_v2009` is an **upper-body head**. It is told the waist and the arms (16 joints: position
and speed, six frames 20 ms apart), the base's orientation, velocity and height. It finds the
legs on its own. It learned from `paradito_lejitos`, where the feet never move: it stands,
reaches and squats, and it does not walk. Its velocity command stays at zero.

The seven upper-body heads stored for the 7-DoF arms (v2000, 2001, 2002, 2005, 2007, 2009
and 2011) have the same joints, gains, timing and inputs, so each can take its place. The motion
heads (v2004, 2006, 2008, 2010) cannot: they must be told the legs too.

## Approaches considered

| Way | For | Against |
|---|---|---|
| **The ONNX file, rebuilt in PyTorch (chosen)** | The file that runs on the robot, on the GPU, nothing to install, it describes itself | Only reads supermimic's network, so each load is checked against the file |
| `actor.pt` | The original weights | Needs supermimic's code, and supermimic needs `pal_mjlab` |
| onnxruntime | Reads any network | Not installed; copies every step to the CPU and back |

## What we build

In `pal_mjlab/tasks/manipulation/mdp/`:

1. **`controller.py`**: `WholeBodyController("wbc_v2009")` reads the ONNX file, what it says of
   itself, and from the `env.yaml` beside it whether the targets ramp. It takes a name in
   `pal_kangaroo_policies` or a folder, since kirby has no `good_rl_ws`.
2. **`actions.py`**: `UpperBodyActionCfg(controller="wbc_v2009")`, an mjlab action for playing
   and training alike. The policy's 16 numbers move the targets of the waist's yaw, the arms and
   the base's height, from -1 to 1 of their greatest speed: 2 rad/s and 0.15 m/s, the fastest in
   the controller's motions. Zero is to stand still.
3. **`motions.py`**: `MotionPlayer` plays a motion library through that same action. The viewer
   plays `paradito_lejitos_benchmark` with it.

The policy moves the targets, instead of placing them, because the controller has to know
their speed: told only where they are, it follows the arms with 0.063 rad of error while they
move; told their speed too, with 0.027 rad, as with its own training inputs.

The waist's roll stays still. It is zero in all of the controller's motions, and random actions
on it made every robot fall within seconds. With random actions on all the rest, none of 64
fell in 20 s.

It stops with an error if the robot's joints, gains or control step are not the controller's,
if the head is not an upper-body one, or if the network does not answer as the file does.

The demo and the viewer then use it, and the held pelvis goes.

## Known limits

- It cannot feel where it stands: it drifts about 13 cm in 3 minutes.
- It fell when it was started in a deep crouch, so episodes start standing.
- Arms driven at full speed to the ends of their range make it fall: about half of the robots
  within 20 s.

## Left for the box task

What the policy observes of its own targets, how the fingers are commanded, and whether the
waist and the height are free or fixed.
