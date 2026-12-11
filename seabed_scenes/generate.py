"""Generate one scene's layers from a template + seed + rule strength.

Usage:
    .venv/bin/python -m seabed_scenes.generate templates/e1_ig.yaml --seed 1 --strength strong \
        --dem <scene>/terrain/dem.npy --out <scene>/layers
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import rasterio
import yaml
from rasterio import features
from shapely.geometry import shape

from .fields import Grid
from .habitat import build_habitat, compute_covariates
from .objects import dressing_densities, instance_geometry, place_objects, place_structures, to_feature
from .terrain import build_terrain


def write_tif(path: Path, bands: np.ndarray, grid: Grid, res_m: float | None = None, names=None):
    bands = bands[None] if bands.ndim == 2 else bands
    res = res_m or grid.res_m
    from rasterio.transform import from_origin

    prof = dict(driver="GTiff", height=bands.shape[1], width=bands.shape[2], count=bands.shape[0],
                dtype=bands.dtype, transform=from_origin(-grid.half, grid.half, res, res),
                compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(path, "w", **prof) as ds:
        ds.write(bands)
        ds.update_tags(AREA_OR_POINT="Area", frame="local ENU, metres, origin at scene centre, z up")
        for i, n in enumerate(names or []):
            ds.set_band_description(i + 1, n)


def load_external_dem(dem_path: Path, grid: Grid, survey_half: float):
    """Layer A from an external DEM (Infinigen: seabed_scenes/ig_terrain.py): dem.npy + dem.yaml."""
    from scipy import ndimage

    from .fields import slope_deg

    z = np.load(dem_path).astype(np.float32)
    if z.shape != grid.shape:
        raise ValueError(f"DEM shape {z.shape} != template grid {grid.shape}")
    holes = np.isnan(z)
    if holes.any():                                   # fill ray-cast misses with the nearest valid cell
        idx = ndimage.distance_transform_edt(holes, return_distances=False, return_indices=True)
        z = z[tuple(idx)]
    X, Y = grid.centers()
    inside = (np.abs(X) <= survey_half) & (np.abs(Y) <= survey_half)
    meta_path = Path(dem_path).with_name("dem.yaml")
    meta = yaml.safe_load(meta_path.read_text()) if meta_path.exists() else {}
    params = dict(source="external_dem", dem=str(dem_path), filled_cells=int(holes.sum()), dem_meta=meta,
                  survey_slope_p99_deg=float(np.percentile(slope_deg(z, grid.res_m, 1.0)[inside], 99)))
    return z, params


def generate(template_path: Path, seed: int, strength: str, out_root: Path, dem_path: Path | None = None) -> Path:
    t0 = time.time()
    spec = yaml.safe_load(Path(template_path).read_text())
    g = spec["grid"]
    grid = Grid(g["size_m"], g["res_m"])
    survey_half = g["survey_size_m"] / 2
    name = f"{spec['template']}_s{seed:03d}_{strength}"
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    X, Y = grid.centers()

    if dem_path is not None:
        z, terrain_params = load_external_dem(dem_path, grid, survey_half)
    elif spec["terrain"].get("source") == "infinigen":
        raise SystemExit("template uses Infinigen terrain: pass --dem <dem.npy> from seabed_scenes/ig_terrain.py")
    else:
        z, terrain_params = build_terrain(spec, grid, seed, survey_half)
    raw, cstd, cstats = compute_covariates(z, grid, spec["covariates"])
    in_sv = (np.abs(X) <= survey_half) & (np.abs(Y) <= survey_half)
    from scipy import ndimage

    def query_short(names, hab):
        """Query classes with fewer patches (centroid in the survey) than min_patches_in_survey."""
        bad = []
        for c in spec["habitat"]["classes"]:
            need = c.get("min_patches_in_survey")
            if c.get("role") != "query" or not need:
                continue
            cc, n = ndimage.label(hab == names.index(c["name"]))
            if n == 0:
                bad.append(c["name"])
                continue
            idx = np.arange(1, n + 1)
            cx = ndimage.mean(X, cc, idx)
            cy = ndimage.mean(Y, cc, idx)
            if int(((np.abs(cx) <= survey_half) & (np.abs(cy) <= survey_half)).sum()) < need:
                bad.append(c["name"])
        return bad

    for retry in range(8):            # redraw only the query classes' noise until they have enough patches
        names, hab, p_oracle, rule = build_habitat(spec, grid, seed, strength, cstd, in_sv, query_retry=retry)
        if not query_short(names, hab):
            break
    structures, excl = place_structures(spec, grid, seed, X, Y, raw["slope"], survey_half)
    instances = place_objects(spec, grid, seed, X, Y, hab, names, cstd, excl, survey_half)
    dens = dressing_densities(spec, hab, names, excl)

    # Instance IDs: query-class habitat patches, then objects, then structures.
    from scipy import ndimage

    inst_r = np.zeros(grid.shape, np.uint32)
    feats, next_id = [], 1
    in_survey = lambda x, y: bool(abs(x) <= survey_half and abs(y) <= survey_half)  # noqa: E731
    for c in spec["habitat"]["classes"]:
        if c.get("role") != "query":
            continue
        cc, n = ndimage.label(hab == names.index(c["name"]))
        for k in range(1, n + 1):
            m = cc == k
            rows, cols = np.nonzero(m)
            cx, cy = float(X[rows, cols].mean()), float(Y[rows, cols].mean())
            geoms = [shape(gm) for gm, v in features.shapes(m.astype(np.uint8), mask=m, transform=grid.transform()) if v == 1]
            geom = max(geoms, key=lambda q: q.area)
            inst_r[m] = next_id
            feats.append(to_feature(geom, dict(id=next_id, cls=c["name"], role="query", kind="habitat_patch",
                                               x=cx, y=cy, area_m2=float(m.sum() * grid.res_m**2),
                                               in_survey=in_survey(cx, cy), anomalous=False)))
            next_id += 1
    obj_shapes = []
    for inst in instances:
        geom = instance_geometry(inst)
        obj_shapes.append((geom, next_id))
        feats.append(to_feature(geom, dict(id=next_id, kind="object", in_survey=in_survey(inst["x"], inst["y"]), **inst)))
        next_id += 1
    struct_feats = []
    for st in structures:
        poly = st.pop("polygon")
        obj_shapes.append((poly, next_id))
        struct_feats.append(to_feature(poly, dict(id=next_id, kind="structure", role="structure", **st)))
        next_id += 1
    if obj_shapes:
        r = features.rasterize(obj_shapes, out_shape=grid.shape, transform=grid.transform(), dtype="uint32")
        inst_r[r > 0] = r[r > 0]

    # ---- export
    write_tif(out / "dem_natural.tif", z.astype(np.float32), grid, names=["elevation_m"])
    cov_names = list(raw)
    write_tif(out / "covariates.tif", np.stack([raw[k] for k in cov_names]).astype(np.float32), grid, names=cov_names)
    write_tif(out / "habitat.tif", hab, grid, names=["habitat_id"])
    write_tif(out / "p_habitat.tif", p_oracle.astype(np.float32), grid, res_m=g["oracle_res_m"], names=names)
    write_tif(out / "instance_id.tif", inst_r, grid, names=["instance_id"])
    for asset, d in dens.items():
        write_tif(out / f"density_{asset}.tif", d, grid, names=[f"{asset}_per_m2"])
    (out / "instances.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    (out / "structures.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": struct_feats}))

    # ---- summary
    f_or = int(round(g["oracle_res_m"] / grid.res_m))
    in_sv_or = in_sv[::f_or, ::f_or]
    warnings = []
    for c in spec["habitat"]["classes"]:
        need = c.get("min_patches_in_survey")
        if need:
            got = sum(1 for f in feats if f["properties"]["cls"] == c["name"] and f["properties"]["in_survey"])
            if got < need:
                warnings.append(f"{c['name']}: {got} patches in survey < required {need}")
    frac_scene = np.bincount(hab.ravel(), minlength=len(names)) / hab.size
    frac_survey = np.bincount(hab[in_sv], minlength=len(names)) / in_sv.sum()
    roles: dict = {}
    for f in feats:
        p = f["properties"]
        if p["in_survey"]:
            key = f"{p['role']}:{p['cls']}"
            roles[key] = roles.get(key, 0) + 1
    summary = dict(
        scene=name, template=spec["template"], seed=seed, strength=strength,
        classes={i: n for i, n in enumerate(names)},
        depth_range_m=[float(-z.max()), float(-z.min())],
        survey_slope_p99_deg=terrain_params["survey_slope_p99_deg"],
        habitat_fraction_scene={n: round(float(v), 3) for n, v in zip(names, frac_scene)},
        habitat_fraction_survey={n: round(float(v), 3) for n, v in zip(names, frac_survey)},
        instances_in_survey_by_role=dict(sorted(roles.items())),
        oracle_mean_max_prob_survey=round(float(p_oracle.max(0)[in_sv_or].mean()), 3),
        warnings=warnings,
        runtime_s=round(time.time() - t0, 1),
    )
    resolved = dict(scene=name, template_file=str(template_path), seed=seed, strength=strength,
                    terrain=terrain_params, rule=rule, covariate_stats=cstats, structures=structures, summary=summary)
    (out / "scene_resolved.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(resolved)), sort_keys=False))
    (out / "template.yaml").write_text(Path(template_path).read_text())

    from .quicklook import quicklook

    quicklook(out, grid, survey_half, z, raw, hab, names, p_oracle, feats, struct_feats, rule)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("template", type=Path)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--strength", choices=["strong", "weak", "none"], default="strong")
    ap.add_argument("--out", type=Path, default=Path("scenes"))
    ap.add_argument("--dem", type=Path, default=None, help="external DEM (dem.npy, layer A), e.g. from ig_terrain.py")
    a = ap.parse_args()
    out = generate(a.template, a.seed, a.strength, a.out, a.dem)
    print(yaml.safe_dump(yaml.safe_load((out / "scene_resolved.yaml").read_text())["summary"], sort_keys=False))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
