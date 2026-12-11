"""Built-seabed bathymetry for a scene build (run by ig_scene.py with the project venv; needs rasterio).

Reads <build>/dem_final.npy (rock + sediment, from the build) and dem_objects.npy / dem_full.npy (top-down depth
renders, ig_scene.render_heightmaps) and writes GeoTIFFs on the scene grid (same frame as the layers):
  dem_final.tif, dem_objects.tif, dem_full.tif (0.1 m), dem_full_0p5m.tif (block mean, multibeam-like),
  covariates_final.tif: the habitat covariates (template `covariates:`) recomputed on dem_final.
The habitat map and p_habitat were generated from the bare-rock terrain (terrain/dem.npy), the "geology" under the
sediment; these files are what a survey would measure.

    .venv/bin/python -m seabed_scenes.export_bathymetry --build <scene>/master_strong --template templates/e1_ig.yaml
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from .fields import Grid, block_mean
from .generate import write_tif
from .habitat import compute_covariates


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True)
    a = ap.parse_args()
    spec = yaml.safe_load(a.template.read_text())
    grid = Grid(spec["grid"]["size_m"], spec["grid"]["res_m"])
    stats = {}
    for name in ("dem_final", "dem_objects", "dem_full"):
        f = a.build / f"{name}.npy"
        if not f.exists():
            print(f"skip {name} (no {f.name})")
            continue
        z = np.load(f).astype(np.float32)
        assert z.shape == grid.shape, (name, z.shape, grid.shape)
        write_tif(a.build / f"{name}.tif", z, grid, names=["elevation_m"])
        stats[name] = dict(nan_pct=round(float(np.isnan(z).mean() * 100), 3), min=float(np.nanmin(z)), max=float(np.nanmax(z)))
        if name == "dem_full":
            f5 = int(round(0.5 / grid.res_m))
            zf = np.where(np.isnan(z), np.load(a.build / "dem_final.npy"), z).astype(np.float32)
            write_tif(a.build / "dem_full_0p5m.tif", block_mean(zf, f5).astype(np.float32), grid, res_m=0.5,
                      names=["elevation_m"])
        if name == "dem_final":
            raw, _, cstats = compute_covariates(z, grid, spec["covariates"])
            names = list(raw)
            write_tif(a.build / "covariates_final.tif", np.stack([raw[k] for k in names]).astype(np.float32), grid,
                      names=names)
    (a.build / "bathymetry.yaml").write_text(yaml.safe_dump(dict(
        files=stats, grid=dict(size_m=grid.size_m, res_m=grid.res_m),
        frame="local ENU, metres, origin at scene centre, z up (elevation, water surface at 0); row 0 = north",
        note="habitat map and p_habitat were generated from the bare-rock terrain (terrain/dem.npy); "
             "dem_final = rock + sediment; dem_objects = + discrete instances; dem_full = + all dressing incl. kelp"),
        sort_keys=False))
    print(f"bathymetry written to {a.build}: {', '.join(stats)}")


if __name__ == "__main__":
    main()
