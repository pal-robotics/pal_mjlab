.. _manipulation_layers:

Backgrounds, Scenarios and Tasks
================================

Manipulation in ``pal_mjlab`` is made of three layers. Any of one goes with any of the others.

**Background**
   What is only seen, and the light that comes from it. Nothing in it can be touched.
   *Example:* ``rooms``, scans of real rooms, or ``showroom``, Mecalux's showroom in Barcelona.
   They are listed by name in ``pal_mjlab/photoreal/backgrounds.py``.

**Scenario**
   The things that a robot can work with: where they start, how they move, how much they vary. It
   knows neither what is behind it nor what is done in it.
   *Example:* ``table``, a table with a box and a crate, or ``picking_station``, Mecalux's picking
   station for people. Each has a folder in ``pal_mjlab/tasks/manipulation/scenarios``.

**Task**
   What is done: actions, observations, rewards, endings and network. It says what it needs of a
   scenario, not which one.
   *Example:* ``packing``, one small box into a crate (:ref:`Kangaroo task_packing`). It needs a box and
   an open crate.

How they meet
-------------

.. list-table::
   :header-rows: 1

   * - Between
     - What is said
     - Example
   * - Task and scenario
     - The task lists the facts that it ``NEEDS``, the scenario those that it ``offers``.
     - Packing needs ``box_half``, ``box_mass``, ``crate`` and ``crate_stands_at``.
   * - Scenario and background
     - A room can say that it ``belongs_to`` something that exists once in the world, and a scenario
       that it has this thing among its ``landmarks``.
     - The showroom belongs to ``mecalux_pick_station``. Behind the station it stands where it does in
       Barcelona. Behind the table it is a room like any other.

In every episode a robot draws a background by its share, and then one of its places. While a
policy learns it is ``rooms:3,showroom:1``: scanned rooms in three of four episodes, the showroom in
one. The showroom is a background for training. A policy is judged in ``rooms`` alone, unless one
asks for others, so that results can be compared. Rooms in ``test_rooms.txt`` are refused in training,
whatever list they are in.

.. warning::

   A place takes 33 MB of GPU memory. Up to 128 are held, 4.2 GB, and the training says at its start
   how many of how many that is. If there are more, each background keeps as many as its share
   allows. ``--env.scene.sensors.0.num-spots`` changes the limit.

Every combination can be chosen on the command line:

.. code-block:: bash

   # The table in the showroom
   train Mjlab-Packing-Camera-Pal-Kangaroo --env.scene.sensors.0.backgrounds showroom

   # The picking station in scanned rooms
   train Mjlab-Packing-PickingStation-Camera-Pal-Kangaroo --env.scene.sensors.0.backgrounds rooms

   # All scenarios before all backgrounds, both backgrounds equally often
   train Mjlab-Packing-Library-Camera-Pal-Kangaroo --env.scene.sensors.0.backgrounds rooms,showroom

``pal_mjlab/tasks/manipulation/scenarios/README.md`` says how to add a background, a scenario or a
task. None of them takes a change in the other two layers.
