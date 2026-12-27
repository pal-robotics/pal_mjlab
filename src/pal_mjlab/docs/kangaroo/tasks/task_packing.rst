.. _Kangaroo task_packing:

PAL Kangaroo - Packing Task
===========================

Kangaroo stands at a table and puts one small cardboard box into a blue euro box, with either
hand. A whole-body controller keeps its balance; the policy commands the waist, the arms, the
height of the body and the opening of the grippers, 50 times per second. The task exists twice:

+---------------------------------------+-------------------------------------------------------+
| Name                                  | What the policy gets, beside what the robot feels     |
+=======================================+=======================================================+
| ``Mjlab-Packing-State-Pal-Kangaroo``  | The true state of box, crate and table                |
+---------------------------------------+-------------------------------------------------------+
| ``Mjlab-Packing-Camera-Pal-Kangaroo`` | Images of the upper torso camera, 10 times per second |
+---------------------------------------+-------------------------------------------------------+

``Mjlab-Packing-Library-State-Pal-Kangaroo`` and ``Mjlab-Packing-Library-Camera-Pal-Kangaroo`` are the same
in all scenarios of the library, which share the robots.

Scene, rewards, starts and endings are the same. Episodes begin at a table without anything in
the hands or, with a library of starts made by ``packing.make_grasps``, also at later stages.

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

Instead of the variable, each path can be given on its own: ``--env.scene.sensors.0.rooms`` (a list of rooms),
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
failures.
