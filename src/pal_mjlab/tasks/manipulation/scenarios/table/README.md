# Table

A table with one small box and one blue crate on it, right in front of the robot.

- **What varies** is in `TableRanges`: height, size, place and turn of the table, size, weight,
  place and turn of the box, and which of four crates (120, 170, 240, 320 mm high) stands where.
  Half of the time it is the 240 mm one, which PAL has.
- **It offers** the box, the crate, and how high the crate stands: the height of the table.
- **Starts for the packing task**, at every stage of it, are made once:

      python -m pal_mjlab.tasks.manipulation.packing.make_grasps --out box_packing.pt
