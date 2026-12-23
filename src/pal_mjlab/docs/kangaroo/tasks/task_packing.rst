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

Scene, rewards, starts and endings are the same. Episodes begin at a table without anything in
the hands or, with a library of starts made by ``packing.make_grasps``, also at later stages.

Training from images
--------------------

It needs a GPU, ``raywarp``, scanned rooms and the weights of DINOv3. Name the folder that holds
``scans`` and ``backbones`` once:

.. code-block:: bash

   export PAL_PHOTOREAL_DATA=/path/to/data
   train Mjlab-Packing-Camera-Pal-Kangaroo --env.scene.num-envs 1024 \
     --env.events.starts.params.library /path/to/starts.pt

or give each path on its own: ``--env.scene.sensors.6.rooms`` (a list of rooms),
``--env.scene.sensors.6.textures`` and
``--env.observations.patches.terms.patches.params.backbone``.

Rooms in ``test_rooms.txt`` are refused in training. ``Loss/box_cm`` and ``Loss/crate_cm`` say how
far off the network places box and crate, and ``Stages/real_*`` how far episodes get.

Judging a policy
----------------

.. code-block:: bash

   python -m pal_mjlab.tasks.manipulation.packing.evaluate model.pt \
     --task Mjlab-Packing-Camera-Pal-Kangaroo --rooms /path/to/data/scans/test_rooms.txt

prints the success from the real start, by crate, box and distance, and films 8 successes and 8
failures.
