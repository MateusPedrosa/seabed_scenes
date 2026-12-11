"""Quick-look figure of one scene's layers."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LightSource, ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Polygon, Rectangle  # noqa: E402

HABITAT_COLORS = {
    "kelp_forest": "#2e7d32", "urchin_barren": "#8e24aa", "bare_rock": "#616161", "gravel": "#a1887f",
    "sand": "#f2d16b", "mud": "#6d4c41", "shell_bed": "#4fc3f7",
    "coral_reef": "#ff7043", "seagrass": "#9ccc65", "rubble": "#bcaaa4", "rock_pavement": "#78909c",
    "rock_armour": "#455a64", "shell_debris": "#b3e5fc",
}
ROLE_STYLE = {"target": ("o", "#d50000"), "distractor": ("s", "#212121"), "background": (".", "#6a1b9a"),
              "anomalous": ("*", "#ff6d00"), "query": ("D", "#0277bd")}


def _rule_text(rule):
    unused = " - weights unused" if rule["beta"] == 0 else ""
    lines = [f"rule: {rule['strength']} (beta={rule['beta']}){unused}"]
    for n, w in rule["weights"].items():
        terms = " ".join(f"{v:+.1f}·{k}" for k, v in w.items())
        lines.append(f"{n}: {terms}")
    return "\n".join(lines)


def quicklook(out, grid, survey_half, z, raw, hab, names, p_oracle, feats, struct_feats, rule):
    s = 4  # plot every 4th pixel
    ext = [-grid.half, grid.half, -grid.half, grid.half]
    fig, ax = plt.subplots(2, 3, figsize=(18, 11.5), constrained_layout=True)
    survey = lambda a: a.add_patch(Rectangle((-survey_half, -survey_half), 2 * survey_half, 2 * survey_half,  # noqa: E731
                                             fill=False, ec="white", lw=1.5, ls="--"))

    ls = LightSource(azdeg=315, altdeg=35)
    zz = z[::s, ::s]
    a = ax[0, 0]
    a.imshow(ls.shade(zz, plt.cm.viridis, vert_exag=3, dx=grid.res_m * s, dy=grid.res_m * s, blend_mode="soft"), extent=ext)
    a.contour(np.linspace(ext[0], ext[1], zz.shape[1]), np.linspace(ext[3], ext[2], zz.shape[0]), zz,
              levels=np.arange(np.floor(zz.min()), np.ceil(zz.max()) + 1, 1.0), colors="k", linewidths=0.3)
    a.set_title(f"DEM (natural): depth {-z.max():.1f}–{-z.min():.1f} m, 1 m contours")
    survey(a)

    for a, key, cmap, title in [(ax[0, 1], "slope", "magma", "slope (deg, 2 m scale)"),
                                (ax[0, 2], "bpi_25", "RdBu_r", "BPI 25 m (m): + crest, − hollow")]:
        v = raw[key][::s, ::s]
        kw = dict(vmin=-np.percentile(np.abs(v), 99), vmax=np.percentile(np.abs(v), 99)) if key.startswith("bpi") else {}
        im = a.imshow(v, extent=ext, cmap=cmap, **kw)
        fig.colorbar(im, ax=a, shrink=0.8)
        a.set_title(title)
        survey(a)

    cmap = ListedColormap([HABITAT_COLORS.get(n, "#999999") for n in names])
    a = ax[1, 0]
    a.imshow(hab[::s, ::s], extent=ext, cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5, interpolation="nearest")
    a.legend(handles=[Patch(color=HABITAT_COLORS.get(n, "#999"), label=n) for n in names], loc="lower left", fontsize=8, framealpha=0.8)
    a.set_title("habitat (realised)")
    survey(a)

    a = ax[1, 1]
    im = a.imshow(p_oracle.max(0), extent=ext, cmap="cividis", vmin=0, vmax=1)
    fig.colorbar(im, ax=a, shrink=0.8)
    a.set_title("oracle: max p(habitat | terrain)\n(best possible confidence from bathymetry alone)")
    a.text(0.01, 0.99, _rule_text(rule), transform=a.transAxes, va="top", fontsize=7, family="monospace",
           bbox=dict(fc="white", alpha=0.8, lw=0))
    survey(a)

    a = ax[1, 2]
    a.imshow(hab[::s, ::s], extent=ext, cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5, interpolation="nearest", alpha=0.45)
    for f in struct_feats:
        a.add_patch(Polygon(np.array(f["geometry"]["coordinates"][0]), fc="#00000055", ec="k", lw=1.5))
    seen = set()
    for f in feats:
        p = f["properties"]
        if p["kind"] == "habitat_patch":
            ring = np.array(f["geometry"]["coordinates"][0])
            a.plot(ring[:, 0], ring[:, 1], color=ROLE_STYLE["query"][1], lw=1.0)
            continue
        m, c = ROLE_STYLE[p["role"]]
        lab = f"{p['role']}: {p['cls']}"
        a.scatter(p["x"], p["y"], s=12 + 30 * p["size_m"], marker=m, c=c, edgecolors="white", linewidths=0.4,
                  label=lab if lab not in seen else None, zorder=3)
        seen.add(lab)
    a.plot([], [], color=ROLE_STYLE["query"][1], label="query: shell_bed patches")
    a.legend(loc="lower left", fontsize=7, framealpha=0.85)
    a.set_title("instances by role (survey area dashed)")
    survey(a)

    for a in ax.ravel():
        a.set_xlabel("east (m)")
        a.set_ylabel("north (m)")
    fig.suptitle(out.name, fontsize=14)
    fig.savefig(out / "quicklook.png", dpi=110)
    plt.close(fig)
