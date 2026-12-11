"""Layer A: natural terrain (elevation, z up, metres)."""
from __future__ import annotations

import numpy as np

from .fields import Grid, grf, slope_deg, stage_rng


def _u(rng, r):
    """Sample uniformly from [a, b], or return a scalar unchanged."""
    return float(rng.uniform(r[0], r[1])) if isinstance(r, (list, tuple)) else float(r)


def _ui(rng, r):
    return int(rng.integers(r[0], r[1] + 1)) if isinstance(r, (list, tuple)) else int(r)


def build_terrain(spec: dict, grid: Grid, seed: int, survey_half: float):
    """Return elevation z (float32, n x n) and the sampled terrain parameters."""
    t = spec["terrain"]
    rng = stage_rng(seed, "terrain")
    X, Y = grid.centers()
    S = grid.size_m
    params: dict = {}

    base = _u(rng, t["base_depth_m"])
    slope_pct = _u(rng, t["regional_slope_pct"])
    theta = float(rng.uniform(0, 2 * np.pi))
    plane = (slope_pct / 100.0) * (np.cos(theta) * X + np.sin(theta) * Y)
    params.update(base_depth_m=base, regional_slope_pct=slope_pct, regional_dip_dir_deg=np.degrees(theta))

    relief = np.zeros(grid.shape, np.float32)

    # Ridges: Gaussian cross-section (FWHM = width) along a line, height modulated along its length.
    ridges = []
    for _ in range(_ui(rng, t["ridges"]["count"])):
        x0, y0 = rng.uniform(-S / 3, S / 3, 2)
        phi = rng.uniform(0, np.pi)
        h, w = _u(rng, t["ridges"]["height_m"]), _u(rng, t["ridges"]["width_m"])
        d = np.abs(-np.sin(phi) * (X - x0) + np.cos(phi) * (Y - y0))
        mod = np.clip(1.0 + 0.35 * grf(rng, grid.shape, grid.res_m, 20.0), 0.3, 1.6)
        relief += h * mod * np.exp(-4 * np.log(2) * (d / w) ** 2)
        ridges.append(dict(x=float(x0), y=float(y0), azimuth_deg=float(np.degrees(phi)), height_m=h, width_m=w))
    params["ridges"] = ridges

    def bumps(key, sign, hkey):
        out = []
        for _ in range(_ui(rng, t[key]["count"])):
            x0, y0 = rng.uniform(-S / 2, S / 2, 2)
            h, R = _u(rng, t[key][hkey]), _u(rng, t[key]["radius_m"])
            r2 = (X - x0) ** 2 + (Y - y0) ** 2
            out.append(dict(x=float(x0), y=float(y0), amp_m=sign * h, radius_m=R))
            yield sign * h * np.exp(-0.5 * r2 / (R / 2) ** 2)
        params[key] = out

    for b in bumps("mounds", +1.0, "height_m"):
        relief += b
    for b in bumps("basins", -1.0, "depth_m"):
        relief += b

    for i, nz in enumerate(t["noise"]):
        relief += nz["amp_m"] * grf(stage_rng(seed, f"terrain_noise_{i}"), grid.shape, grid.res_m, nz["corr_m"])

    # Cap the steepness inside the survey area by scaling the relief (not the regional plane).
    inside = (np.abs(X) <= survey_half) & (np.abs(Y) <= survey_half)
    scale = 1.0
    for _ in range(6):
        z = (-base + plane + scale * relief).astype(np.float32)
        p99 = float(np.percentile(slope_deg(z, grid.res_m, 1.0)[inside], 99))
        if p99 <= t["max_slope_deg"]:
            break
        scale *= 0.97 * np.tan(np.radians(t["max_slope_deg"])) / np.tan(np.radians(p99))
    params.update(relief_scale=float(scale), survey_slope_p99_deg=p99)
    return z, params
