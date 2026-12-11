"""Layer C: structures, discrete object instances, anomalies and dressing densities.

Object intensity:  lambda_o(x) = affinity[o, habitat(x)] * exp(sum_k gamma_ok * c_k(x)),
zero outside the object's region and inside structure exclusion zones.
"""
from __future__ import annotations

import numpy as np
from rasterio import features
from shapely import affinity as shp_aff
from shapely.geometry import Point, box, mapping

from .fields import Grid, stage_rng
from .terrain import _u, _ui


def _region_mask(grid: Grid, X, Y, region: str, survey_half: float, margin: float = 1.0):
    lim = survey_half - margin if region == "survey" else grid.half - margin
    return (np.abs(X) <= lim) & (np.abs(Y) <= lim)


def place_structures(spec, grid: Grid, seed, X, Y, slope_raw, survey_half):
    rng = stage_rng(seed, "structures")
    out, excl_geoms = [], []
    for st in spec.get("structures", []):
        for _ in range(_ui(rng, st["count"])):
            L, B, H = _u(rng, st["length_m"]), _u(rng, st["beam_m"]), _u(rng, st["height_m"])
            lim = (survey_half if st["region"] == "survey" else grid.half) - L / 2 - 1.0
            for _attempt in range(500):
                x, y, yaw = *rng.uniform(-lim, lim, 2), rng.uniform(0, 360)
                poly = shp_aff.rotate(box(x - L / 2, y - B / 2, x + L / 2, y + B / 2), yaw, origin=(x, y))
                if any(poly.buffer(2.0).intersects(g) for g in excl_geoms):
                    continue
                m = features.rasterize([(poly, 1)], out_shape=grid.shape, transform=grid.transform()).astype(bool)
                if slope_raw[m].mean() <= st["max_mean_slope_deg"]:
                    break
            else:
                raise RuntimeError(f"could not place {st['type']} on gentle enough terrain")
            out.append(dict(type=st["type"], x=float(x), y=float(y), yaw_deg=float(yaw),
                            length_m=L, beam_m=B, height_m=H, polygon=poly))
            excl_geoms.append(poly.buffer(st.get("exclusion_margin_m", 1.0)))
    excl = np.zeros(grid.shape, bool)
    if excl_geoms:
        excl = features.rasterize([(g, 1) for g in excl_geoms], out_shape=grid.shape, transform=grid.transform()).astype(bool)
    return out, excl


class _Placer:
    """Keeps placed discs and rejects overlaps."""

    def __init__(self):
        self.xy = np.zeros((0, 2))
        self.r = np.zeros(0)

    def ok(self, x, y, r, gap=0.1):
        if len(self.r) == 0:
            return True
        d = np.hypot(self.xy[:, 0] - x, self.xy[:, 1] - y)
        return bool(np.all(d >= self.r + r + gap))

    def add(self, x, y, r):
        self.xy = np.vstack([self.xy, [x, y]])
        self.r = np.append(self.r, r)


def _sample_px(rng, lam, n, grid: Grid, X, Y):
    p = lam.ravel().astype(np.float64)
    tot = p.sum()
    if tot <= 0:
        return np.zeros((0, 2))
    idx = rng.choice(p.size, size=n, p=p / tot)
    jit = rng.uniform(-0.5, 0.5, (n, 2)) * grid.res_m
    return np.column_stack([X.ravel()[idx], Y.ravel()[idx]]) + jit


def place_objects(spec, grid: Grid, seed, X, Y, hab, names, cstd, excl, survey_half):
    """Return a list of instance dicts (no IDs yet)."""
    name_idx = {n: i for i, n in enumerate(names)}
    placer = _Placer()
    instances = []

    def lam_for(o):
        aff = np.zeros(len(names), np.float32)
        for hname, a in o.get("affinity", {}).items():
            aff[name_idx[hname]] = a
        lam = aff[hab]
        g = sum(coef * cstd[k] for k, coef in o.get("terrain", {}).items())
        lam = lam * np.exp(g) if not np.isscalar(g) else lam
        lam = lam * _region_mask(grid, X, Y, o.get("region", "scene"), survey_half) * ~excl
        return lam.astype(np.float32)

    def try_add(rng, cls, x, y, size_rng, role, lam, anomalous=False):
        size = _u(rng, size_rng)
        r, c = grid.to_pixel(x, y)
        if lam[r, c] <= 0 or not placer.ok(x, y, size / 2):
            return False
        placer.add(x, y, size / 2)
        instances.append(dict(cls=cls, role=role, x=float(x), y=float(y), yaw_deg=float(rng.uniform(0, 360)),
                              size_m=float(size), habitat=names[hab[r, c]], anomalous=anomalous))
        return True

    for cls, o in spec.get("objects", {}).items():
        rng = stage_rng(seed, f"obj_{cls}")
        lam = lam_for(o)
        if o.get("process", "poisson") == "cluster":
            n_par = _ui(rng, o["parents"])
            for px, py in _sample_px(rng, lam, n_par, grid, X, Y):
                pr, pc = grid.to_pixel(px, py)
                lam_p = lam[pr, pc]
                for _ in range(1 + rng.poisson(max(o["children_mean"] - 1, 0))):
                    for _try in range(20):
                        cx, cy = np.array([px, py]) + rng.normal(0, o["cluster_radius_m"] / 2, 2)
                        cr, cc = grid.to_pixel(cx, cy)
                        if rng.uniform() < min(1.0, lam[cr, cc] / max(lam_p, 1e-9)) and try_add(rng, cls, cx, cy, o["size_m"], o["role"], lam):
                            break
        else:
            n = _ui(rng, o["count"])
            placed, tries = 0, 0
            while placed < n and tries < 50 * n:
                for x, y in _sample_px(rng, lam, n - placed, grid, X, Y):
                    placed += try_add(rng, cls, x, y, o["size_m"], o["role"], lam)
                tries += n

    for k, a in enumerate(spec.get("anomalies", [])):
        rng = stage_rng(seed, f"anomaly_{k}")
        aff = spec.get("objects", {}).get(a["object"], {}).get("affinity", {})
        habs = list(name_idx) if a["habitats"] == "all" else a["habitats"]
        for hname in habs:
            if aff.get(hname, 0) != 0:
                raise ValueError(f"anomaly {a['object']} in {hname}: affinity is not 0, so it would not be out of context")
        # fixed count, or rare: Poisson with mean_count
        count = int(rng.poisson(a["mean_count"])) if "mean_count" in a else int(a["count"])
        hmask = np.isin(hab, [name_idx[h] for h in habs])
        lam = (hmask & _region_mask(grid, X, Y, a.get("region", "survey"), survey_half) & ~excl).astype(np.float32)
        placed, tries = 0, 0
        while placed < count and tries < 200:
            for x, y in _sample_px(rng, lam, 1, grid, X, Y):
                placed += try_add(rng, a["object"], x, y, a["size_m"], "anomalous", lam, anomalous=True)
            tries += 1
    return instances


def dressing_densities(spec, hab, names, excl):
    """Per-asset density rasters (instances per m^2) for the Blender scatter stage."""
    out = {}
    for asset, per_hab in spec.get("dressing", {}).items():
        per_hab = per_hab.get("habitats", per_hab)       # {habitats: {...}, items: {...}} or {habitat: density}
        d = np.zeros(len(names), np.float32)
        for hname, v in per_hab.items():
            d[names.index(hname)] = v
        out[asset] = (d[hab] * ~excl).astype(np.float32)
    return out


def instance_geometry(inst):
    return Point(inst["x"], inst["y"]).buffer(inst["size_m"] / 2, 16)


def to_feature(geom, props):
    return {"type": "Feature", "geometry": mapping(geom), "properties": props}
