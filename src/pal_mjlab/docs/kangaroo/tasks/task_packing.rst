.. _Kangaroo task_packing:

PAL Kangaroo - Packing Task
===========================

Kangaroo puts one small cardboard box into a blue euro box, with either hand. A whole-body
controller keeps its balance; the policy commands the waist, the arms, the height of the body
and the opening of the grippers, 50 times per second.

It can be done in several *scenarios*, and before any *background*: :ref:`manipulation_layers` says
how the three go together. Each scenario has two tasks here, and so has the library, where all
scenarios share the robots of one training:

+------------------------------------------------------+-------------------------------------+
| Name                                                 | Where                               |
+======================================================+=====================================+
| ``Mjlab-Packing-State-Pal-Kangaroo``                 | At a table, with the box and one    |
| ``Mjlab-Packing-Camera-Pal-Kangaroo``                | of four crates on it                |
+------------------------------------------------------+-------------------------------------+
| ``Mjlab-Packing-PickingStation-State-Pal-Kangaroo``  | At Mecalux's picking station for    |
| ``Mjlab-Packing-PickingStation-Camera-Pal-Kangaroo`` | people, from one crate into another |
+------------------------------------------------------+-------------------------------------+
| ``Mjlab-Packing-Library-State-Pal-Kangaroo``         | In all scenarios                    |
| ``Mjlab-Packing-Library-Camera-Pal-Kangaroo``        |                                     |
+------------------------------------------------------+-------------------------------------+

With ``State`` the policy gets the true state of box and crate, with ``Camera`` images of the
upper torso camera, 10 times per second. Everything else is the same. Episodes begin without
anything in the hands or, with a library of starts, also at later stages.

From one scenario to the next
-----------------------------

Actions, observations, rewards, endings and network are the same everywhere, so a policy that was
trained in one scenario can go on in any other, or in all of them. All runs of one view are in the
same folder of logs, so that this only takes the name of the run:

.. code-block:: bash

   # Go on in another scenario from a checkpoint
   train Mjlab-Packing-PickingStation-Camera-Pal-Kangaroo --env.scene.num-envs 2048 \
     --agent.resume True --agent.load-run 2026-12-27_10-00-00 --agent.load-checkpoint model_1000.pt

   # Train in all scenarios at once, twice as many robots at the table
   train Mjlab-Packing-Library-Camera-Pal-Kangaroo --env.scene.num-envs 2048 \
     --env.events.scenarios.params.shares.table 2

   # Train in one scenario from scratch
   train Mjlab-Packing-PickingStation-State-Pal-Kangaroo --env.scene.num-envs 4096

Training from images
--------------------

It needs a GPU, ``raywarp``, scanned rooms and the weights of DINOv3. Name the folder that holds
``scans`` and ``backbones`` once:

.. code-block:: bash

   export PAL_PHOTOREAL_DATA=/path/to/data
   train Mjlab-Packing-Camera-Pal-Kangaroo --env.scene.num-envs 2048 \
     --env.events.starts.params.library /path/to/starts.pt

2,048 robots take 24 GB. The library of starts is made once, with

.. code-block:: bash

   python -m pal_mjlab.tasks.manipulation.packing.make_grasps --out /path/to/starts.pt

A training that was stopped goes on with the same command and ``--agent.resume True``. Where the
whole-body controller is not in ``good_rl_ws``, name its folder with
``--env.actions.upper-body.controller``.

``--env.scene.sensors.0.backgrounds`` chooses the backgrounds by name, such as ``showroom``, see
:ref:`manipulation_layers`. A machine without the showroom needs ``rooms`` there. Instead of the
variable, each path can be given on its own: ``--env.scene.sensors.0.rooms`` (a list of rooms),
``--env.scene.sensors.0.textures`` and
``--env.observations.patches.terms.patches.params.backbone``.

Rooms in ``test_rooms.txt`` are refused in training. ``Loss/box_cm`` and ``Loss/crate_cm`` say how
far off the network places box and crate, ``Stages/real_*`` how far episodes from the real start
get, and ``Starts/success_*`` how often each kind of start succeeds.

Judging a policy
----------------

.. code-block:: bash

   python -m pal_mjlab.tasks.manipulation.packing.evaluate model.pt \
     --task Mjlab-Packing-Camera-Pal-Kangaroo --rooms /path/to/data/scans/test_rooms.txt

prints the success from the real start, by crate, box and distance, and films 8 successes and 8
failures. Without ``--rooms`` it judges in the scanned rooms of the training, and never in the
showroom unless ``--backgrounds showroom`` asks for it.
