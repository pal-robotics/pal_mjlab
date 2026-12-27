# The station's model

Made from `../measurements.yaml` by code alone: `shape.py` has the meshes, `surface.py` the
textures, and `bake.py` writes both to `../assets/`, which `spec.py` loads. After a change:

    python -m pal_mjlab.tasks.manipulation.scenarios.picking_station.station.bake

It takes 45 s on the processor and also needs scipy and yaml.

- `spec.station_spec(...)` builds it for MuJoCo, `spec.crate_places()` tells where crates stand.
  Geoms of group 2 are seen and touch nothing, those of group 3 are touched.
- Its materials can be tinted, but not swapped for others: their textures lie on one sheet that is
  made for these meshes. Each of the six lights has a material of its own, which can be made like
  `station_light_on` or `station_light_off`.
- What glows lights nothing, and the windows are painted.
- Friction is guessed. Nobody measured it.
- The wood starts from the texture WoodFloor051 of ambientCG (https://ambientcg.com/a/WoodFloor051,
  CC0 1.0), in `../assets/wood`. All others are painted by `surface.py`.
- Mecalux's name and logo belong to Mecalux. The logo is drawn anew by `logo.py`, for a model of
  their own product, for use inside PAL. Their photographs were used to measure and to compare, and
  are not in here.
