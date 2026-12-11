"""Covariates and layer B: habitat from terrain.

Model (per pixel x, class h):
    s_h(x) = sum_k w_hk * c_k(x)                (c_k: standardised terrain covariates)
    u_h(x) = beta * s_h(x) + b_h + sigma * eps_h(x)
    habitat(x) = argmax_h u_h(x)
eps_h are unit-variance Gaussian random fields (correlation length sets patch size).
The oracle p(h | terrain) marginalises eps (iid per pixel marginally) by Monte Carlo.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from .fields import Grid, block_mean, disk_mean, gaussian_smooth, grf, slope_deg, stage_rng


def compute_covariates(z: np.ndarray, grid: Grid, cspec: dict):
    """Raw covariates (physical units) and standardised ones (z-scores over the scene)."""
    raw = {"depth": -z, "slope": slope_deg(z, grid.res_m, cspec["slope_scale_m"])}
    for r in cspec["bpi_radii_m"]:
        raw[f"bpi_{int(r)}"] = z - disk_mean(z, r, grid.res_m)
    # Rugosity: RMS of relief finer than rugosity_detrend_m, averaged over rugosity_window_m.
    resid = z - gaussian_smooth(z, cspec["rugosity_detrend_m"] / 2.0, grid.res_m)
    win = int(round(cspec["rugosity_window_m"] / grid.res_m))
    raw["rugosity"] = np.sqrt(ndimage.uniform_filter(resid**2, size=win)).astype(np.float32)
    std, stats = {}, {}
    for k, v in raw.items():
        m, s = float(v.mean()), float(v.std()) + 1e-9
        std[k] = ((v - m) / s).astype(np.float32)
        stats[k] = dict(mean=m, std=s)
    return raw, std, stats


def sample_rule(hspec: dict, seed: int, strength: str):
    """Per-scene random rule: each class depends on 1-2 covariates with random weights.

    Signs: if the template gives `rule.signs` ({class: {covariate: +1 | -1 | 0}}), a class draws its covariates
    only from its listed ones, with the listed sign (0 = sign random), e.g. sediment in lows (bpi -), rock on highs
    (bpi +). A fraction `rule.atypical_prob` of scenes ignores the signs (fully random rule), so models cannot
    rely on the physical prior alone. Classes without signs are fully random."""
    rng = stage_rng(seed, "habitat_rule")
    r = hspec["rule"]
    names = [c["name"] for c in hspec["classes"]]
    covs = r["covariates"]
    signs = r.get("signs") or {}
    atypical = bool(signs) and bool(rng.uniform() < float(r.get("atypical_prob", 0.0)))
    W = np.zeros((len(names), len(covs)), np.float32)
    lo, hi = r["covariates_per_class"]
    for i, name in enumerate(names):
        allowed = {} if atypical else {k: v for k, v in signs.get(name, {}).items() if k in covs}
        pool = [covs.index(k) for k in allowed] if allowed else list(range(len(covs)))
        n = min(int(rng.integers(lo, hi + 1)), len(pool))
        ks = rng.choice(pool, size=n, replace=False)
        mag = rng.uniform(*r["weight_abs"], size=n)
        sg = np.array([float(np.sign(allowed[covs[k]])) if allowed and allowed[covs[k]] else rng.choice([-1.0, 1.0])
                       for k in ks])
        W[i, ks] = mag * sg
    W *= np.array([c.get("rule_scale", 1.0) for c in hspec["classes"]], np.float32)[:, None]
    beta = float(r["strengths"][strength])
    return names, covs, W, beta, atypical


def _scores(W, covs, cstd):
    C = np.stack([cstd[k] for k in covs])  # K x H x W
    return np.tensordot(W, C, axes=1)  # Classes x H x W


def _remove_small_patches(lab: np.ndarray, min_px: int) -> np.ndarray:
    small = np.zeros(lab.shape, bool)
    for c in np.unique(lab):
        cc, n = ndimage.label(lab == c)
        if n == 0:
            continue
        sizes = np.bincount(cc.ravel())
        bad = np.where(sizes < min_px)[0]
        bad = bad[bad != 0]
        small |= np.isin(cc, bad)
    if small.any():
        _, (ri, ci) = ndimage.distance_transform_edt(small, return_indices=True)
        lab = lab[ri, ci]
    return lab


def build_habitat(spec: dict, grid: Grid, seed: int, strength: str, cstd: dict, calib_mask: np.ndarray,
                  query_retry: int = 0):
    """calib_mask: pixels over which the target prevalences are enforced (the survey area).
    query_retry > 0 redraws only the query classes' noise fields (same rule), used when a query class has too
    few patches in the survey."""
    h = spec["habitat"]
    names, covs, W, beta, atypical = sample_rule(h, seed, strength)
    target = np.array([c["prevalence"] for c in h["classes"]], np.float64)
    target /= target.sum()
    sigma = h["noise_sigma"]
    min_px = int(round(h["min_patch_m2"] / grid.res_m**2))

    s = _scores(W, covs, cstd)
    eps = np.stack([
        grf(stage_rng(seed, f"habitat_noise_{i}" + (f"_r{query_retry}" if query_retry and c.get("role") == "query" else "")),
            grid.shape, grid.res_m, c.get("noise_corr_m", h["noise_corr_m"]))
        for i, c in enumerate(h["classes"])
    ])
    base = beta * s + sigma * eps

    # Calibrate biases b_h so realised area fractions in calib_mask match the target prevalences.
    # Coarse loop without cleanup, then a few iterations including small-patch removal.
    b = np.zeros(len(names), np.float32)
    n_it = 60
    for it in range(n_it):
        lab = np.argmax(base + b[:, None, None], axis=0).astype(np.uint8)
        if it >= n_it - 6:
            lab = _remove_small_patches(lab, min_px)
        frac = np.bincount(lab[calib_mask], minlength=len(names)) / calib_mask.sum()
        step = 0.3 / (1.0 + it / 15.0)  # damped: avoids oscillation when beta is small
        b += (step * (np.log(target) - np.log(np.maximum(frac, 1e-4)))).astype(np.float32)
        b -= b.mean()
    lab = _remove_small_patches(np.argmax(base + b[:, None, None], axis=0).astype(np.uint8), min_px)

    # Oracle p(h | terrain) at the map resolution: Monte Carlo over the noise.
    f = int(round(spec["grid"]["oracle_res_m"] / grid.res_m))
    sc = beta * block_mean(s, f) + b[:, None, None]
    rng = stage_rng(seed, "oracle_mc")
    counts = np.zeros(sc.shape, np.float32)
    n_mc = 512
    for _ in range(n_mc // 64):
        u = sc[None] + sigma * rng.standard_normal((64, *sc.shape), dtype=np.float32)
        win = np.argmax(u, axis=1)
        for c in range(len(names)):
            counts[c] += (win == c).sum(axis=0)
    p_oracle = counts / n_mc

    rule = dict(
        strength=strength, beta=beta, sigma=sigma, covariates=covs, atypical=atypical, query_retry=query_retry,
        signs_constrained=bool(h["rule"].get("signs")) and not atypical,
        weights={n: {covs[k]: round(float(W[i, k]), 3) for k in np.nonzero(W[i])[0]} for i, n in enumerate(names)},
        bias={n: round(float(b[i]), 3) for i, n in enumerate(names)},
    )
    return names, lab, p_oracle, rule
