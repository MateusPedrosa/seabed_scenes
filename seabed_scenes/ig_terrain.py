"""Layer A from Infinigen: build only the terrain of an Infinigen underwater scene and extract a DEM.

Runs Infinigen's coarse terrain (SDF elements: ground, land tiles with erosion, warped / Voronoi rocks;
caves off) with the kelp_forest scene type, meshed with Infinigen's UniformMesher over the whole scene
(no camera-dependent meshing), then ray-casts the mesh from above onto a regular grid.

Run by tools/make_scene.py. By hand: with Infinigen's Python, from Infinigen's folder, where its gin config folders
are resolved (P = this project's folder):
    cd ~/infinigen && .venv/bin/python $P/seabed_scenes/ig_terrain.py --seed 1 --out <scene>/terrain \
        [--size_m 120 --res_m 0.1 --subdiv 768]
Writes: terrain.blend (terrain mesh with Infinigen's terrain materials), dem.npy (float32, row 0 = north,
elevation in m, z up, water surface at 0), dem.yaml (grid, params), assets/ (Infinigen's terrain cache).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import bpy  # noqa: I001
import numpy as np
import yaml
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def build(seed, out: Path, size_m, ground_m, mountain_m, subdiv, device, extra):
    import infinigen_examples.generate_nature  # noqa: F401  (registers the configurables its gin files bind)
    from infinigen.core import init
    from infinigen.terrain import Terrain

    half = size_m / 2
    seed = init.apply_scene_seed(str(seed))           # Infinigen parses the seed as hex text
    folder = [Path("infinigen_examples/configs_nature/scene_types")]
    overrides = [
        "scene.caves_chance=0",
        f"Terrain.populated_bounds=({-half},{half},{-half},{half},{ground_m - 25},{0})",
        f"Terrain.device='{device}'",
        f"UniformMesher.subdivisions=({subdiv},-1,-1)",
        f"Ground.height={ground_m}",
        f"LandTiles.tile_heights=[{ground_m}]",
        f"multi_mountains_params.height=('uniform', {mountain_m[0]}, {mountain_m[1]})",
        *extra,
    ]
    init.apply_gin_configs(configs=["base_nature.gin", "kelp_forest.gin"], overrides=overrides,
                           config_folders="infinigen_examples/configs_nature",
                           mandatory_folders=folder, mutually_exclusive_folders=folder, skip_unknown=True)
    init.configure_blender()
    t0 = time.time()
    terrain = Terrain(seed, task="coarse", on_the_fly_asset_folder=out / "assets")
    mesh = terrain.coarse_terrain()
    return terrain, mesh, overrides, time.time() - t0


def raycast_dem(obj, size_m, res_m, ztop=50.0):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = ev.to_mesh()
    M = obj.matrix_world
    verts = [M @ v.co for v in me.vertices]
    polys = [tuple(p.vertices) for p in me.polygons]
    tree = BVHTree.FromPolygons(verts, polys)
    ev.to_mesh_clear()
    n = int(round(size_m / res_m))
    half = size_m / 2
    xs = -half + res_m * (np.arange(n) + 0.5)
    ys = half - res_m * (np.arange(n) + 0.5)           # row 0 = north (y max), GeoTIFF order
    dem = np.full((n, n), np.nan, np.float32)
    down = Vector((0, 0, -1))
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            hit = tree.ray_cast(Vector((x, y, ztop)), down)
            if hit[0] is not None:
                dem[i, j] = hit[0].z
    return dem


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size_m", type=float, default=120.0)
    ap.add_argument("--res_m", type=float, default=0.1)
    ap.add_argument("--ground_m", type=float, default=-25.0, help="Infinigen ground height (water surface at 0)")
    ap.add_argument("--mountain_m", type=float, nargs=2, default=(1.0, 4.0),
                    help="mountain relief height range, m (multi_mountains_params.height = uniform(lo, hi))")
    ap.add_argument("--subdiv", type=int, default=768,
                    help="UniformMesher coarse cells along x (x3 upscale); 768 = ~5 cm mesh, about 25 M triangles at 120 m")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                    help="auto: cuda if Infinigen's CUDA terrain code is compiled, else cpu")
    ap.add_argument("--override", nargs="*", default=[], help="extra gin overrides")
    a = ap.parse_args()
    if a.device == "auto":
        import infinigen.terrain
        has_cuda = (Path(infinigen.terrain.__file__).parent / "lib/cuda/elements/ground.so").exists()
        a.device = "cuda" if has_cuda else "cpu"
    if a.device == "auto":
        import infinigen.terrain
        has_cuda = (Path(infinigen.terrain.__file__).parent / "lib/cuda/elements/ground.so").exists()
        a.device = "cuda" if has_cuda else "cpu"
    a.out.mkdir(parents=True, exist_ok=True)
    terrain, mesh, overrides, t_terrain = build(a.seed, a.out.resolve(), a.size_m, a.ground_m, a.mountain_m,
                                                a.subdiv, a.device, a.override)
    bpy.ops.wm.save_as_mainfile(filepath=str((a.out / "terrain.blend").resolve()))
    t1 = time.time()
    dem = raycast_dem(mesh, a.size_m, a.res_m)
    np.save(a.out / "dem.npy", dem)
    info = dict(seed=a.seed, size_m=a.size_m, res_m=a.res_m, frame="local ENU, metres, origin at scene centre, z up, "
                "water surface at z = 0; dem.npy row 0 = north", gin_overrides=overrides,
                elements=sorted(terrain.elements.keys()), tris=len(mesh.data.polygons),
                elevation_m=dict(min=float(np.nanmin(dem)), max=float(np.nanmax(dem)),
                                 p1=float(np.nanpercentile(dem, 1)), p99=float(np.nanpercentile(dem, 99))),
                missing_cells=int(np.isnan(dem).sum()),
                seconds=dict(terrain=round(t_terrain, 1), dem=round(time.time() - t1, 1)))
    (a.out / "dem.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
    print(yaml.safe_dump(info, sort_keys=False), flush=True)


if __name__ == "__main__":
    main()
