# seabed_scenes

Generate random, realistic seabed scenes: rocky terrain, kelp forests, sand, mud, gravel, boulders, corals, shells and
the odd out-of-place object. Each scene is a Blender file plus maps that say exactly what is where (depth, habitat,
objects), so it can be used as ground truth.

<p>
  <img src="docs/images/overview.jpg" alt="A generated scene" width="49%">
  <img src="docs/images/overview_2.jpg" alt="Another generated scene" width="49%">
</p>

One number, the **seed**, decides everything random in a scene. The same seed always gives the same scene; a new seed
gives a new scene drawn from the same rules and the same assets.

**Contents:** [What you need](#what-you-need) · [Install](#install) · [Get the assets](#get-the-assets) ·
[Make scenes](#make-scenes) · [What you get](#what-you-get) · [Change the rules](#change-the-rules) ·
[Troubleshooting](#troubleshooting) · [Credits](#credits-and-licences)

---

## What you need

| | |
|---|---|
| **Computer** | Linux (tested on Ubuntu 24.04 with 64 GB of RAM) |
| **Graphics card** | Tested on NVIDIA RTX PRO 3000 laptop GPU with 12 GB of memory |
| **Free disk space** | about 20 GB for the programs and assets, plus about 10 GB per scene |
| **Time** | About 30 minutes per scene |

You do **not** need to install Blender to generate scenes. To open them yourself, use Blender 4.2 or newer.

## Install

**1. System packages**

```bash
sudo apt-get install git wget cmake g++ make zlib1g-dev libgles2-mesa-dev libglew-dev libglfw3-dev libglm-dev
```

**2. [uv](https://docs.astral.sh/uv/getting-started/installation/)** (installs the right Python versions)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**3. This project**

```bash
git clone <URL of this repository> seabed_scenes
cd seabed_scenes
tools/install.sh
```

`tools/install.sh` sets up this project's Python and installs [Infinigen](https://github.com/princeton-vl/infinigen)
(the procedural generator behind the terrain and most assets), in the exact version the scenes were designed with.
Infinigen goes to `~/infinigen`; to put it elsewhere, use `tools/install.sh <folder>`.

<details>
<summary>Optional: faster terrain with CUDA</summary>

If the [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) is in `/usr/local/cuda` before you run
`tools/install.sh`, terrain shapes are computed on the graphics card. This saves a minute or two per scene, so it is
fine to skip it.
</details>

## Get the assets

```bash
.venv/bin/python tools/setup_assets.py
```

This gets every asset the scenes use:

- **Photo textures and scanned objects** (sand, mud, gravel, tyre, wheel rim, vase) are downloaded from
  [Poly Haven](https://polyhaven.com).
- **Kelp, urchins, corals, shells, crabs, rocks...** are generated on your computer with Infinigen, from fixed seeds.
- **Seaweed and leather coral** come with this repository.

It should end with `All assets are ready.` You can stop it at any time and run it again: it continues where it left
off. `--check` only checks what you have.

## Make scenes

```bash
.venv/bin/python tools/make_scene.py              # one random scene
.venv/bin/python tools/make_scene.py --count 5    # five random scenes
.venv/bin/python tools/make_scene.py --seed 7     # scene number 7
```

Each scene is written to `scenes/s<seed>/`. If a run is interrupted, start it again with the same `--seed`:
finished steps are skipped.

| Option | What it does |
|---|---|
| `--seed 7 8 9` | make these scenes (left out: random seeds) |
| `--count 5` | how many random scenes to make |
| `--strength strong\|weak\|none` | how strongly habitats follow the terrain (default `strong`). The same seed with another strength keeps the same terrain |
| `--trajectory` | also plan a survey path for an underwater vehicle |
| `--no_render` | skip the test images |
| `--force` | redo finished steps |
| `--help` | all options |

## What you get

Everything is in `scenes/s<seed>/`. The main files:

| File | What it is |
|---|---|
| `master_strong/master.blend` | **the scene**: one self-contained Blender file, textures included |
| `master_strong/*.jpg` | test images from a down-looking underwater camera, and an overview (`overview.jpg`) |
| `master_strong/dem_final.tif` | depth map of the seabed (also versions with objects and with kelp) |
| `layers/<name>/quicklook.png` | **a map of the scene on one page**: a good first look |
| `layers/<name>/habitat.tif` | habitat map: which habitat is where |
| `layers/<name>/instances.geojson` | every target, boulder and out-of-place object: position, size, type |

The full list is in [docs/outputs.md](docs/outputs.md).

A scene is 120 m × 120 m, with a 60 m × 60 m survey area in the middle (the dashed square on the maps). Coordinates
are in metres: x east, y north, z up, with the origin at the scene centre and the water surface at z = 0.

![Map of a scene](docs/images/scene_map.jpg)

![Map of another scene](docs/images/scene_map_2.jpg)

Down-looking camera images:

![Camera views: kelp, gravel, rock, sand](docs/images/camera_views.jpg)

![Camera views of another scene: kelp, gravel, rock, mud](docs/images/camera_views_2.jpg)

## Change the rules

All the rules are in one file, [`templates/e1_ig.yaml`](templates/e1_ig.yaml): how common each
habitat is, where it tends to be, how much grows there, which objects appear and how often. For example:

- **more kelp forest:** raise `habitat: classes: kelp_forest: prevalence`
- **more out-of-place objects:** raise `mean_count` under `anomalies`
- **denser shell beds:** raise `shell_bed` under `dressing: shell`

To try something, copy the file, edit the copy and pass it with `--template my_rules.yaml --out my_scenes`.
[docs/scene_rules.md](docs/scene_rules.md) explains every part.

## Troubleshooting

| Problem | What to do |
|---|---|
| `failed with exit code 137` | The step needed more memory than allowed. Close other programs, or raise the limit with `--mem 40G` |
| `Missing assets: ...` | Run `tools/setup_assets.py` again; it lists what is wrong at the end |
| `Infinigen not found in ...` | Run `tools/install.sh`, or set the `INFINIGEN_DIR` environment variable to its folder |
| Any other failure | The message names a log file; the cause is usually in its last lines |

## Credits and licences

- [Infinigen](https://github.com/princeton-vl/infinigen) (Princeton Vision & Learning Lab), BSD-3-Clause. Its seaweed
  generator is GPL-3.0.
- [infinigenBenthic](https://github.com/hdoi5324/infinigenBenthic) (Doig et al.), BSD-3-Clause: plastic bag, underwater
  lights and kelp settings. Adapted code is in `seabed_scenes/ib_assets/` (with its licence) and `seabed_scenes/materials.py`.
- [Poly Haven](https://polyhaven.com) textures and models, CC0. Authors are listed in `assets/polyhaven.lock.yaml`.
