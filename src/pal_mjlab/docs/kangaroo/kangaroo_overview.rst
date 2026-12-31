.. _Kangaroo overview:

PAL Kangaroo
============

Kangaroo is PAL Robotics' humanoid research platform designed for whole-body
locomotion and manipulation. The simulator supports multiple hardware
configurations, ranging from a lower-body-only model to full-body models with
different arm configurations.

The environments are implemented on top of mjlab and provide standardized
training tasks for reinforcement learning.

With 14 actuated DoF in the lower body (12 leg + 2 pelvis) and several arm
configurations, Kangaroo can perform a wide range of human-inspired tasks.
The available model variants are:

- **Lower body**: legs and pelvis only, no arms
- **Simple**: 4 DoF per arm with a fixed forearm
- **Hands**: 5 DoF per arm with a Seed Robotics hand
- **Grippers**: 7 DoF per arm with a gripper

The tasks explored here focus mainly on:

- Locomotion (velocity tracking)

- Motion imitation (reference motion tracking)

- Reaching (end-effector pose tracking while walking)


Each registered task pairs an objective (Velocity, Tracking, Reaching), a terrain
type (Flat, Rough, Stairs) and a model variant:

.. list-table::
   :header-rows: 1
   :widths: 55 15 10 20

   * - Task ID
     - Objective
     - Terrain
     - Model
   * - ``Mjlab-Velocity-Flat-Pal-Kangaroo``
     - Velocity
     - Flat
     - Simple
   * - ``Mjlab-Velocity-Flat-Pal-Kangaroo-Lower-Body``
     - Velocity
     - Flat
     - Lower body
   * - ``Mjlab-Velocity-Flat-Pal-Kangaroo-Hands``
     - Velocity
     - Flat
     - Hands
   * - ``Mjlab-Velocity-Flat-Pal-Kangaroo-Grippers``
     - Velocity
     - Flat
     - Grippers
   * - ``Mjlab-Velocity-Flat-Pal-Kangaroo-Leg-Pelvis-Payload-Actuated``
     - Velocity
     - Flat
     - Simple + payload
   * - ``Mjlab-Velocity-Flat-Pal-Kangaroo-Leg-Pelvis-Payload-Height-Actuated``
     - Velocity
     - Flat
     - Simple + payload
   * - ``Mjlab-Velocity-Rough-Pal-Kangaroo``
     - Velocity
     - Rough
     - Simple
   * - ``Mjlab-Velocity-Rough-Pal-Kangaroo-Leg-Pelvis-Payload-Actuated``
     - Velocity
     - Rough
     - Simple + payload
   * - ``Mjlab-Velocity-Rough-Pal-Kangaroo-Leg-Pelvis-Payload-Height-Actuated``
     - Velocity
     - Rough
     - Simple + payload
   * - ``Mjlab-Velocity-Rough-Pal-Kangaroo-Lower-Body``
     - Velocity
     - Rough
     - Lower body
   * - ``Mjlab-Velocity-Stairs-Pal-Kangaroo``
     - Velocity
     - Stairs
     - Simple
   * - ``Mjlab-Tracking-Flat-Pal-Kangaroo``
     - Tracking
     - Flat
     - Simple
   * - ``Mjlab-Tracking-Flat-Pal-Kangaroo-Hands``
     - Tracking
     - Flat
     - Hands
   * - ``Mjlab-Tracking-Flat-Pal-Kangaroo-Lower-Body``
     - Tracking
     - Flat
     - Lower body
   * - ``Mjlab-Reaching-Flat-Pal-Kangaroo``
     - Reaching
     - Flat
     - Simple
   * - ``Mjlab-Reaching-Flat-Pal-Kangaroo-Hands``
     - Reaching
     - Flat
     - Hands
   * - ``Mjlab-Reaching-Flat-Pal-Kangaroo-Grippers``
     - Reaching
     - Flat
     - Grippers

The tracking tasks do not need a base state estimator on the real robot: the
actor does not observe ``motion_anchor_pos_b``, ``motion_anchor_ori_b`` or
``base_lin_vel`` (the critic still does).

The full list of tasks can be checked anytime with:

.. code-block:: bash

   uv run list-envs --keyword Kangaroo

To train a task on Kangaroo, use:

.. code-block:: bash

   uv run train {task_id} {other parameters}

The full list of parameters can be seen using:

.. code-block:: bash

   uv run train {task_id} --help

To run inference to evaluate results:

.. code-block:: bash

   uv run play {task_id} {other parameters}

|

Robot-specific parameters: actuator stiffness, damping, effort limits, initial
pose and collision setup: are defined in ``kangaroo_constants.py`` and can be
adjusted there for all model variants.

See also
--------

Models:

- :ref:`Kangaroo model_simple`
- :ref:`Kangaroo model_lower_body`
- :ref:`Kangaroo model_hands`
- :ref:`Kangaroo model_grippers`

Tasks:

- :ref:`Kangaroo task_velocity`
- :ref:`Kangaroo task_motion_imitation`
- :ref:`Kangaroo task_reaching`

Payload task
------------

``Mjlab-Velocity-Flat-Pal-Kangaroo-Leg-Pelvis-Payload-Actuated`` trains the
leg + pelvis policy to walk without a box, stand to pick a box up from table
height, walk with it and stand to put it down. Its rough terrain variant
``Mjlab-Velocity-Rough-Pal-Kangaroo-Leg-Pelvis-Payload-Actuated`` uses the same
box, arm and mass handling. The arms are not driven by the
policy (on the robot a separate arm controller moves them).

- The box is modelled by two collision-free point masses
  (``payload_left``/``payload_right``) at the ``ee_weight_left``/``ee_weight_right``
  sites, which mirror each other at the default arm pose.
- Every episode the box mass is 0 kg (no box) 40% of the time and otherwise
  0-5 kg (the real box is 3 kg), split equally between the hands. Each hand's
  mass position is shifted by up to 5 cm to cover box size and grip.
- While the velocity command is "stand", a pick-up / put-down happens every
  2-5 s: the box mass is re-sampled and the arms move at 1 rad/s to a new pose.
- The arm poses cover the scripted ``box_open``, ``box_pick`` and ``box_release``
  motions of the robot, with some variation on all four joints of each arm. With
  a box the arms are in the carry pose; without one they are in the default
  (60%), open (20%) or carry (20%) pose. Episodes also start in these poses, so
  walking is trained in all of them. Any other arm motion on the robot has to be
  added to ``arm_ranges`` and trained first.
- Arm motions are only trained at an exactly zero velocity command, so stop the
  robot before playing one.
- The total mass is an actor observation (``payload_mass``, with +/-0.5 kg
  noise) and an exact critic observation. On the robot, feed ``0`` when no box
  is held and the approximate box mass otherwise, and update it when the box is
  picked up or put down.

Payload task at different heights
---------------------------------

``Mjlab-Velocity-Flat-Pal-Kangaroo-Leg-Pelvis-Payload-Height-Actuated`` and its
rough terrain variant
``Mjlab-Velocity-Rough-Pal-Kangaroo-Leg-Pelvis-Payload-Height-Actuated`` extend the
payload task with a base height command, to pick and place the box at lower
heights. The scripted arm motions stay the same; the legs move them down.

- The actor observes ``base_height_command``: the base height offset in metres from
  the nominal standing height, from ``0`` to ``-0.25``. The hands move down by the
  same amount.
- The offset is only trained at an exactly zero velocity command and changes at
  0.2 m/s. On the robot, stop first, ramp the offset at that speed, move the arms,
  and ramp back to ``0`` before walking.
- Box changes and arm motions happen at any of these heights.
- The box has no collision geometry, so the policy does not know about contact
  between the box and the knees or the table. Check the clearance on the robot
  before using low heights.
- Heights above the nominal one need new arm motions in ``arm_ranges`` instead: the
  legs are almost fully extended when standing.
- The observations differ from the payload task, so its checkpoints cannot be
  loaded; train the policy from scratch.
