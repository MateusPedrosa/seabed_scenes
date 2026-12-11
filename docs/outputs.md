# Everything a scene contains

A scene is made in steps, each with its own folder in `scenes/s<seed>/`:

```
terrain/  ──►  layers/<name>/             ──►  master_<strength>/            ──►  trajectory/
rock shape     habitat map and objects         Blender scene, depth maps          optional
```

`<strength>` is `strong`, `weak` or `none`, and `<name>` is `<template>_s<seed>_<strength>`.

**Conventions.** Metres; x east, y north, z up; origin at the scene centre; water surface at z = 0. The first row of
every map is the northern edge.

## `terrain/`

| File | Content |
|---|---|
| `terrain.blend` | rock mesh from Infinigen (about 5 cm resolution, 25 million triangles) |
| `dem.npy` | height of the bare rock, 0.1 m grid |
| `dem.yaml` | settings and statistics |

## `layers/<name>/`

| File | Content |
|---|---|
| `quicklook.png` | the scene on one page |
| `habitat.tif` | habitat number per cell; the names are in `scene_resolved.yaml` under `summary: classes` |
| `p_habitat.tif` | probability of each habitat given the bare-rock terrain, one band per habitat, 0.5 m grid |
| `instances.geojson` | objects and shell-bed patches: id, type, role, position, size, habitat |
| `instance_id.tif` | which object is in each cell (0 = none) |
| `density_<type>.tif` | how many plants, urchins, shells... per m² |
| `dem_natural.tif`, `covariates.tif` | the bare rock, and its depth, slope, relative height (BPI) and ruggedness |
| `scene_resolved.yaml` | everything that was drawn at random, plus warnings |

## `master_<strength>/`

| File | Content |
|---|---|
| `master.blend` | the complete scene in one file (about 4 GB) |
| `habitat_*.jpg`, `target_*.jpg`, ... | test images: fixed exposure, as a survey camera would record them |
| `*_ae.jpg` | the same images with automatic exposure, easier to look at |
| `overview.jpg` | overview without water |
| `dem_final.tif` | seabed height: rock and sediment, 0.1 m grid |
| `dem_objects.tif` | the same plus boulders, corals and out-of-place objects |
| `dem_full.tif` | the same plus kelp, urchins, shells and everything else |
| `dem_full_0p5m.tif` | `dem_full` averaged to 0.5 m, like a multibeam map |
| `covariates_final.tif` | slope etc. computed on `dem_final` |
| `build_report.yaml`, `bathymetry.yaml` | what was placed, which textures were used, statistics |

The habitat map and `p_habitat` follow the **bare-rock** terrain. A survey would measure `dem_final` or `dem_full`,
which is smoother where sediment covers the rock. So `p_habitat` is the true probability behind the habitat map, but not
exactly the best prediction that can be made from the measured depth.

## `master_<strength>/trajectory/` (with `--trajectory`)

A survey path in two passes: a down-looking camera lawnmower over the survey area, then a wider one at right angles for
a forward-looking sonar.

| File | Content |
|---|---|
| `trajectory.csv` | one position per camera frame, with x/y/z-up and north/east/down coordinates |
| `trajectory.yaml` | settings and statistics |
| `trajectory.png` | the path on the habitat map, what the sensors cover, and the depth profile |

- **Height.** The vehicle flies 2 m above the seabed, and higher where it must clear rocks and kelp. It stays level and
  never climbs or dives steeper than 45°.
- **Line spacing.** Pass 1 gives 20 % overlap between neighbouring images. Pass 2 uses the widest spacing at which the
  sonar still sees the whole survey area.

To change speed, height, spacing or the sensors, run `tools/make_trajectory.py` yourself (`--help` lists the options).
