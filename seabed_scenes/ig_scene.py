"""Master scene in Blender (Infinigen terrain + our layers + reviewed assets) and test renders.

Inputs
- terrain dir from seabed_scenes/ig_terrain.py: terrain.blend (Infinigen terrain mesh), dem.npy;
- layers dir from `python -m seabed_scenes.generate <template> --dem <terrain>/dem.npy`: habitat.tif,
  density_<class>.tif, instances.geojson, scene_resolved.yaml;
- the template (materials per habitat, dressing items, object assets);
- assets/ig_library/<item>/v*.blend from tools/setup_assets.py.

Builds
- terrain with Infinigen's terrain shaders blended per habitat (vertex weights from the habitat raster,
  blurred 0.5 m, through Infinigen's MixedSurface);
- dressing as geometry-node instances, one point cloud per dressing class (variant, rotation, scale per point),
  Poisson-sampled from the density rasters; urchins, shells, crabs, rocks, corals and seaweed follow the slope;
- discrete instances (targets, distractors, anomalies) as linked duplicates, with instance id and role;
- water (absorption, 5 m+ column to the surface at z = 0), sun;
- cameras: down camera at 2 m altitude above the local top (terrain or canopy) over chosen
  spots, plus one oblique overview.

Run by tools/make_scene.py. By hand: with Infinigen's Python, from Infinigen's folder, under tools/capped.sh
(P = this project's folder):
    cd ~/infinigen && $P/tools/capped.sh .venv/bin/python $P/seabed_scenes/ig_scene.py \
        --terrain <scene>/terrain --layers <scene>/layers/<name> --template $P/templates/e1_ig.yaml \
        --out <scene>/master [--samples 128] [--no_render]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy  # noqa: I001
import numpy as np
import yaml
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from seabed_scenes import auv_rig  # noqa: E402

LIB = ROOT / "assets/ig_library"
FX, W0, H0, SCALE = 464.713, 640, 480, 2
HFOV = 2 * math.atan(W0 / 2 / FX)
SLOPE_FOLLOW = {"urchin", "shell", "crab", "rock_small", "coral_small", "seaweed", "contact_debris"}
# Per-item size caps (m), applied per variant in the scatter. "max": uniform scale so the largest extent fits;
# "max_xy": squeeze the horizontal spread only (height kept). L. hyperborea canopy: 2-3 m tall, fronds ~1-1.5 m
# across; juvenile sporophytes 0.1-0.5 m.
SIZE_CAP = {"kelp_juvenile": {"max": 0.5}, "kelp_canopy": {"max_xy": 1.6}}
BURY = {"urchin": 0.10, "shell": 0.25, "rock_small": 0.25, "crab": 0.0, "coral_small": 0.05, "seaweed": 0.0,
        "kelp_plant": 0.02, "contact_debris": 0.3}


def mem(tag):
    """Log resident memory (GB) at a stage."""
    try:
        rss = int(open("/proc/self/statm").read().split()[1]) * 4096 / 1e9
    except Exception:
        rss = -1
    print(f"MEM {tag}: {rss:.1f} GB", flush=True)


# ------------------------------------------------------------------------------------------- rasters
def read_tif(path):
    import tifffile  # in Infinigen's venv via imageio deps? fall back to PIL
    return tifffile.imread(path)


def load_raster(path):
    try:
        return read_tif(path)
    except Exception:
        from PIL import Image
        return np.array(Image.open(path))


class Raster:
    def __init__(self, a, size_m):
        self.a, self.size, self.res = a, size_m, size_m / a.shape[1]
        self.half = size_m / 2

    def rc(self, x, y):
        c = np.clip(((x + self.half) / self.res).astype(int), 0, self.a.shape[1] - 1)
        r = np.clip(((self.half - y) / self.res).astype(int), 0, self.a.shape[0] - 1)
        return r, c

    def nearest(self, x, y):
        return self.a[self.rc(x, y)]

    def bilinear(self, x, y):
        fx = (x + self.half) / self.res - 0.5
        fy = (self.half - y) / self.res - 0.5
        x0 = np.clip(np.floor(fx).astype(int), 0, self.a.shape[1] - 2)
        y0 = np.clip(np.floor(fy).astype(int), 0, self.a.shape[0] - 2)
        tx, ty = np.clip(fx - x0, 0, 1), np.clip(fy - y0, 0, 1)
        a = self.a
        return ((1 - tx) * (1 - ty) * a[y0, x0] + tx * (1 - ty) * a[y0, x0 + 1]
                + (1 - tx) * ty * a[y0 + 1, x0] + tx * ty * a[y0 + 1, x0 + 1])

    def normal(self, x, y, h=0.3):
        zx = (self.bilinear(x + h, y) - self.bilinear(x - h, y)) / (2 * h)
        zy = (self.bilinear(x, y + h) - self.bilinear(x, y - h)) / (2 * h)
        n = np.stack([-zx, -zy, np.ones_like(zx)], -1)
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


# ------------------------------------------------------------------------------------------- terrain
SHADERS = {
    "sand": ("infinigen.assets.materials.terrain.sand", "shader_SAND"),
    "mud": ("infinigen.assets.materials.terrain.mud", "shader_mud"),
    "cobble_stone": ("infinigen.assets.materials.terrain.cobble_stone", "shader_cobblestone"),
    "stone": ("infinigen.assets.materials.terrain.stone", "shader_stone"),
}


def shader(name):
    import importlib
    mod, fn = SHADERS[name]
    return getattr(importlib.import_module(mod), fn)


SEDIMENT_DEFAULT = dict(
    habitats=dict(sand=1.0, mud=1.0, shell_bed=1.0, gravel=1.0),   # sediment cover weight per habitat
    transition_m=1.0,        # blur of the habitat edge
    max_filter_m=1.5,        # cover drapes over rock relief narrower than this
    smooth_m=1.0,            # smoothness of the cover surface
    clearance_m=0.03,        # cover at least this far above the rock (vertex maxima per 10 cm cell)
    edge_drop_m=1.0,         # outside sediment the surface dips this far below the smoothed rock
    max_burial_m=0.4,        # cover at most this far above the smoothed rock: taller rock stays an outcrop
    cull_margin_m=0.20,      # rock faces entirely this far below the sediment are deleted
    mesh_res_m=dict(survey=0.025, outer=0.10),
    survey_margin_m=2.0,
)


def sediment_surface(z_rock, z_top, hab, names, cfg, res):
    """Sediment as a separate draped surface (rock mesh untouched):
        z_cov = G_smooth(max_filter(z_top)) (+ corrections until z_cov >= z_top + clearance everywhere)
        z_sed = w z_cov + (1 - w) (G_smooth(z_rock) - edge_drop)
    w = sediment weight of the habitat, blurred over transition_m. Where w ~ 1 the rock is buried; at habitat
    edges the surface dips below the rock, so outcrops emerge along a contact line. z_top = highest rock vertex per
    raster cell (catches mesh peaks between DEM samples). Returns z_sed, w, {habitat: blurred indicator}."""
    from scipy import ndimage
    sig = cfg["smooth_m"] / res
    size = max(1, int(round(cfg["max_filter_m"] / res)))
    wv = np.zeros(len(names), np.float32)
    for h, v in cfg["habitats"].items():
        if h in names:
            wv[names.index(h)] = v
    w = ndimage.gaussian_filter(wv[hab], cfg["transition_m"] / res, mode="nearest").astype(np.float32)
    target = z_top + cfg["clearance_m"]
    zc = ndimage.gaussian_filter(ndimage.maximum_filter(target, size=size), sig, mode="nearest")
    for it in range(8):                                      # push the smooth cover up where it cuts the rock
        d = np.clip(target - zc, 0, None)
        if d.max() < 0.002:
            break
        zc = zc + 1.5 * ndimage.gaussian_filter(ndimage.maximum_filter(d, size=size), sig, mode="nearest")
    resid = float(np.clip(target - zc, 0, None).max())
    z_smooth = ndimage.gaussian_filter(z_rock, sig, mode="nearest")
    zc = np.minimum(zc, z_smooth + cfg["max_burial_m"])     # no metre-thick mounds over crests
    z_low = z_smooth - cfg["edge_drop_m"]
    z_sed = (w * zc + (1 - w) * z_low).astype(np.float32)
    w_hab = {h: ndimage.gaussian_filter((hab == names.index(h)).astype(np.float32), cfg["transition_m"] / res,
                                        mode="nearest") for h in cfg["habitats"] if h in names}
    lift = (zc - z_rock)[w > 0.98]
    out = (z_top > zc)[w > 0.98].mean() if (w > 0.98).any() else 0.0
    print(f"sediment cover: {it + 1} iterations, residual {resid * 100:.1f} cm; outcrops (rock above cover) "
          f"{out * 100:.1f} % of full-sediment area; cover over rock DEM "
          f"(w > 0.98) median {np.median(lift) if lift.size else 0:.2f} m, p95 "
          f"{np.percentile(lift, 95) if lift.size else 0:.2f} m", flush=True)
    return z_sed, w, w_hab


def _mesh_arrays(me):
    nv, nf = len(me.vertices), len(me.polygons)
    lt = np.empty(nf, np.int32)
    me.polygons.foreach_get("loop_total", lt)
    assert (lt == 3).all(), "expected a triangle mesh"
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    tri = np.empty(nf * 3, np.int32)
    me.polygons.foreach_get("vertices", tri)
    attrs = {}
    for a in me.attributes:
        if a.domain == "POINT" and not a.name.startswith(".") and a.name != "position" and a.data_type in ("FLOAT", "INT"):
            v = np.empty(nv, np.float32 if a.data_type == "FLOAT" else np.int32)
            a.data.foreach_get("value", v)
            attrs[a.name] = (a.data_type, v)
    return co.reshape(-1, 3), tri.reshape(-1, 3), attrs


def _build_mesh(name, co, faces, attrs=None, materials=()):
    """Mesh from vertex array + face index array (n, k), keeping only used vertices. numpy only."""
    used, inv = np.unique(faces, return_inverse=True)
    k = faces.shape[1]
    m_ = bpy.data.meshes.new(name)
    m_.vertices.add(len(used))
    m_.vertices.foreach_set("co", co[used].astype(np.float32).ravel())
    m_.loops.add(faces.size)
    m_.loops.foreach_set("vertex_index", inv.astype(np.int32).ravel())
    m_.polygons.add(len(faces))
    m_.polygons.foreach_set("loop_start", np.arange(0, faces.size, k, dtype=np.int32))
    m_.update(calc_edges=True)
    for key, (t, v) in (attrs or {}).items():
        m_.attributes.new(key, t, "POINT").data.foreach_set("value", v[used])
    for mt in materials:
        m_.materials.append(mt)
    m_.shade_smooth()
    return m_


CONTACT_DEFAULT = dict(
    width_m=[0.2, 0.5],      # contact band width (varies along the edge, smooth random field)
    darken=0.35,             # albedo x (1 - darken) at the rock edge (finer, wetter, organic-rich sediment)
    coarse_weight=1.2,       # share of the coarse texture at the edge = cw / (1 + cw)
    coarse_pool=["sed_rocky_gravel", "sed_river_small_rocks", "sed_sandy_gravel_02"],
    debris=None,             # {density_per_m2, items, max_size_m, scale}: pebbles / shell hash at the edge
)
ROCK_VARIATION_DEFAULT = dict(
    tone_amp=0.25, tone_m=3.0, silt_amount=0.7, silt_reach_m=1.5, silt_height_m=0.6,
    encrust_cover=[0.05, 0.25], encrust_scale_m=[0.4, 1.0],
    encrust_palette=[[1.6, 0.75, 0.85], [1.35, 0.9, 1.05], [1.7, 0.95, 0.4], [1.2, 1.15, 1.0]],   # tints x rock colour
)


def rock_variation_params(spec, picks, rng):
    """Per-scene rock look: silt colour = the scene's mud (else sand / first) texture mean; encrusting cover
    fraction, patch size and two crust colours drawn from the template ranges."""
    from seabed_scenes import materials as smat
    rv = {**ROCK_VARIATION_DEFAULT, **spec.get("rock_variation", {})}
    items = {m["id"]: m for m in yaml.safe_load((ROOT / spec["sediment_layer"]["pool_source"]).read_text())["sediments"]}
    src = next((picks[h] for h in ("mud", "sand", "shell_bed", "gravel") if h in picks), None)
    silt = smat.texture_mean_linear(items[src]["tex"]) if src else (0.12, 0.10, 0.07)
    pal = rv["encrust_palette"]
    k = rng.choice(len(pal), 2, replace=False)
    return dict(silt_rgb=[round(v, 4) for v in silt], encrust_rgbs=[pal[k[0]], pal[k[1]]],
                encrust_cover=round(float(rng.uniform(*rv["encrust_cover"])), 3),
                encrust_scale_m=round(float(rng.uniform(*rv["encrust_scale_m"])), 3),
                tone_amp=rv["tone_amp"], tone_m=rv["tone_m"], silt_amount=rv["silt_amount"])


def contact_raster(sed, res, rng, cfg):
    """0..1 on sediment cells next to exposed rock (rock at/above the sediment surface, or a rock habitat),
    falling to 0 over a band width varying smoothly between width_m[0] and width_m[1]."""
    from scipy import ndimage
    w, z_sed = sed["w"], sed["z_sed"]
    exposed = (w <= 0.02) | (sed["z_top"] > z_sed - 0.01)
    d = ndimage.distance_transform_edt(~exposed) * res
    u = ndimage.gaussian_filter(rng.standard_normal(w.shape).astype(np.float32), 2.0 / res)
    u = np.clip(0.5 + 0.5 * u / (u.std() + 1e-9), 0, 1)
    width = cfg["width_m"][0] + (cfg["width_m"][1] - cfg["width_m"][0]) * u
    c = np.clip(1 - d / width, 0, 1) ** 1.5
    c[exposed] = 1.0                                         # under-rock edge cells (sediment dips below rock)
    return np.where(w > 0.02, c, 0).astype(np.float32)


def setup_terrain(terrain_blend, hab, names, spec, size_m, seed, dem):
    """Rock = the Infinigen terrain mesh, unmodified except that faces buried deep under the sediment are deleted.
    Returns (rock object, sediment dict with z_sed / w / w_hab rasters and cfg)."""
    from scipy import ndimage

    from infinigen.core import surface

    bpy.ops.wm.open_mainfile(filepath=str(terrain_blend))
    ter = bpy.data.objects.get("OpaqueTerrain")
    for o in list(bpy.data.objects):
        if o is not ter:
            bpy.data.objects.remove(o, do_unlink=True)
    ter.data.materials.clear()
    for m in list(ter.modifiers):
        ter.modifiers.remove(m)
    co, tri, _ = _mesh_arrays(ter.data)
    mem(f"terrain verts {len(co)} faces {len(tri)}")
    z_top = dem.a.copy()                                     # highest rock vertex per DEM cell
    z_bot = dem.a.copy()                                     # lowest rock vertex per cell (under overhangs)
    r, c = dem.rc(co[:, 0], co[:, 1])
    np.maximum.at(z_top, (r, c), co[:, 2])
    np.minimum.at(z_bot, (r, c), co[:, 2])
    del r, c
    cfg = {**SEDIMENT_DEFAULT, **spec.get("sediment_layer", {})}
    z_sed, w, w_hab = sediment_surface(dem.a, z_top, hab, names, cfg, dem.res)
    zs_v = Raster(z_sed, size_m).bilinear(co[:, 0], co[:, 1]).astype(np.float32)
    # a vertex is hidden only if the sediment surface lies above ALL rock in its column (3x3 cells), so cliff
    # faces under a protruding rock top are never deleted (no see-through holes)
    covered = Raster((z_sed > ndimage.maximum_filter(z_top, size=3)) & (w > 0.02), size_m).nearest(co[:, 0], co[:, 1])
    buried_v = (co[:, 2] < zs_v - cfg["cull_margin_m"]) & covered
    keep = ~buried_v[tri].all(1)
    print(f"rock faces buried under sediment and deleted: {int((~keep).sum())} of {len(tri)}", flush=True)
    new = _build_mesh("rock", co, tri[keep])
    used = np.unique(tri[keep])
    depth_below = (zs_v - co[:, 2])[used]                    # > 0: vertex under the sediment surface
    sed_here = Raster(w, size_m).bilinear(co[used, 0], co[used, 1]) > 0.02
    del zs_v, buried_v, covered
    old = ter.data
    ter.data = new
    bpy.data.meshes.remove(old)
    del co, tri
    V = np.empty(len(ter.data.vertices) * 3, np.float32)
    ter.data.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    np.random.seed(seed)
    rock_mat = spec.get("rock_material", "stone")
    att = ter.data.attributes.new(f"w_{rock_mat}", "FLOAT", "POINT")
    att.data.foreach_set("value", np.ones(len(V), np.float32))
    surface.add_material(ter, shader(rock_mat), selection=f"w_{rock_mat}")
    # rock micro-relief fades out below the sediment surface (no displaced rock poking through the cover);
    # outcrops above it keep full relief
    rd = np.where(sed_here, np.clip((0.15 - depth_below) / 0.3, 0, 1), 1.0).astype(np.float32)
    ter.data.attributes.new("rock_disp", "FLOAT", "POINT").data.foreach_set("value", rd)
    hv = Raster(hab, size_m).nearest(V[:, 0], V[:, 1]).astype(np.int32)
    ter.data.attributes.new("habitat_id", "INT", "POINT").data.foreach_set("value", hv)
    # silt on rock: strongest next to / just above the sediment (fines settle where the current slackens),
    # fading over silt_reach_m horizontally and silt_height_m above the sediment surface
    rv = {**ROCK_VARIATION_DEFAULT, **spec.get("rock_variation", {})}
    d_sed = ndimage.distance_transform_edt(~(w > 0.02)) * dem.res
    near = Raster(np.clip(1 - d_sed / rv["silt_reach_m"], 0, 1).astype(np.float32), size_m).bilinear(V[:, 0], V[:, 1])
    above = V[:, 2] - Raster(np.where(w > 0.02, z_sed, dem.a), size_m).bilinear(V[:, 0], V[:, 1])
    low = np.clip(1 - above / rv["silt_height_m"], 0, 1)
    silt = np.clip(near * (0.3 + 0.7 * low), 0, 1).astype(np.float32)
    ter.data.attributes.new("silt", "FLOAT", "POINT").data.foreach_set("value", silt)
    del d_sed, near, above, low, silt
    ter.pass_index = 1
    from scipy.ndimage import minimum_filter
    return ter, dict(z_sed=z_sed, w=w, w_hab=w_hab, cfg=cfg, z_bot=minimum_filter(z_bot, size=3), z_top=z_top)


def heightfield(name, zr, x0, x1, y0, y1, step, keep_cell, attr_fns, exclude=None):
    """Quad heightfield on a regular grid (z bilinear from raster zr); cells kept where keep_cell(xc, yc) and not
    exclude(xc, yc). attr_fns: {name: f(x, y) -> float per vertex}."""
    xs = np.arange(x0, x1 + step / 2, step)
    ys = np.arange(y0, y1 + step / 2, step)
    nx, ny = len(xs), len(ys)
    xc, yc = np.meshgrid((xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2)
    xc, yc = xc.ravel(), yc.ravel()
    keep = keep_cell(xc, yc)
    if exclude is not None:
        keep &= ~exclude(xc, yc)
    del xc, yc
    j, i = np.divmod(np.nonzero(keep)[0], nx - 1)             # cell row j (y), column i (x)
    v00 = j * nx + i
    faces = np.stack([v00, v00 + 1, v00 + nx + 1, v00 + nx], 1)
    used = np.unique(faces)
    X, Y = xs[used % nx], ys[used // nx]
    co = np.zeros((nx * ny, 3), np.float32)                  # only used rows matter (_build_mesh keeps used)
    co[used, 0], co[used, 1] = X, Y
    co[used, 2] = zr.bilinear(X, Y)
    attrs = {}
    for k, f in attr_fns.items():
        v = np.zeros(nx * ny, np.float32)
        v[used] = f(X, Y)
        attrs[k] = ("FLOAT", v)
    me = _build_mesh(name, co, faces, attrs)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    print(f"{name}: {len(faces)} quads at {step * 100:g} cm", flush=True)
    return ob


def build_sediment_layer(sed, spec, size_m, survey_half, rng):
    """Sediment meshes (2.5 cm grid over the survey + margin, 10 cm outside) where w > 0.02 and the sediment is
    not hidden under rock, with one photo texture per sediment habitat drawn from the template pool (blended by
    the habitat weights; true displacement, faded to 0 at the survey-grid seam)."""
    from seabed_scenes import materials as smat
    cfg = sed["cfg"]
    zr, wr, zb = Raster(sed["z_sed"], size_m), Raster(sed["w"], size_m), Raster(sed["z_bot"], size_m)

    def keep(x, y):      # drop only sediment below the LOWEST rock surface of the column (inside solid rock);
        return (wr.bilinear(x, y) > 0.02) & (zr.bilinear(x, y) > zb.nearest(x, y) - 0.3)   # kept under overhangs

    hab_r = {h: Raster(a, size_m) for h, a in sed["w_hab"].items()}
    lim = round((survey_half + cfg["survey_margin_m"]) / 0.1) * 0.1
    fns = {f"w_sed_{h}": (lambda r: (lambda x, y: r.bilinear(x, y)))(r) for h, r in hab_r.items()}
    ccfg = {**CONTACT_DEFAULT, **spec.get("contact_zone", {})}
    cr = Raster(sed["contact"], size_m)
    fns["contact"] = lambda x, y: cr.bilinear(x, y)
    fns["w_sed_contact"] = lambda x, y: ccfg["coarse_weight"] * cr.bilinear(x, y) * wr.bilinear(x, y)
    fns_in = dict(fns, disp_fade=lambda x, y: np.clip(lim - np.maximum(np.abs(x), np.abs(y)), 0, 1))
    fns_out = dict(fns, disp_fade=lambda x, y: np.zeros_like(x))
    res = cfg["mesh_res_m"]
    inner = heightfield("sediment_survey", zr, -lim, lim, -lim, lim, res["survey"], keep, fns_in)
    mem("sediment survey mesh")
    h = size_m / 2
    outer = heightfield("sediment_outer", zr, -h, h, -h, h, res["outer"], keep, fns_out,
                        exclude=lambda x, y: (np.abs(x) < lim) & (np.abs(y) < lim))
    mem("sediment outer mesh")
    lay = spec["sediment_layer"]
    items = {m["id"]: m for m in yaml.safe_load((ROOT / lay["pool_source"]).read_text())["sediments"]}
    picks, texs = {}, []
    for hn in hab_r:
        pool = [i for i in lay["pool"][hn] if items[i]["kind"] == "pbr"]
        pid = pool[rng.integers(len(pool))]
        it = items[pid]
        picks[hn] = pid
        texs.append(smat.PBRTexture(it["tex"], disp_m=it.get("disp_m", 0.01), wet=it.get("wet", 0.6),
                                    sat=it.get("sat", 1.15), ripples_m=it.get("ripples_m", 0.0),
                                    ripple_wavelength_m=it.get("ripple_wavelength_m", 0.15),
                                    seed=int(rng.integers(1 << 30))))
    cid = ccfg["coarse_pool"][rng.integers(len(ccfg["coarse_pool"]))]
    it = items[cid]
    picks["contact_zone"] = cid
    texs.append(smat.PBRTexture(it["tex"], disp_m=it.get("disp_m", 0.01), wet=it.get("wet", 0.6) * 0.85,
                                sat=it.get("sat", 1.15), seed=int(rng.integers(1 << 30))))
    mat = smat.blended_material("sediment", texs, [f"w_sed_{h}" for h in hab_r] + ["w_sed_contact"],
                                disp_fade_attr="disp_fade", tint_attr="contact", tint_strength=ccfg["darken"])
    for ob in (inner, outer):
        ob.data.materials.append(mat)
        ob.pass_index = 2
    print(f"sediment textures: {picks}", flush=True)
    return [inner, outer], picks, len(inner.data.polygons) + len(outer.data.polygons)


def split_mesh(ter, lim):
    """Split a triangle mesh into faces with centre inside |x|,|y| <= lim (new object) and outside (kept in ter)."""
    co, tri, attrs = _mesh_arrays(ter.data)
    cen = co[tri].mean(1)
    inside = (np.abs(cen[:, 0]) <= lim) & (np.abs(cen[:, 1]) <= lim)
    mats = list(ter.data.materials)
    inner_me = _build_mesh("terrain_survey", co, tri[inside], attrs, mats)
    outer_me = _build_mesh("terrain_outer", co, tri[~inside], attrs, mats)
    inner = bpy.data.objects.new("OpaqueTerrain_survey", inner_me)
    bpy.context.scene.collection.objects.link(inner)
    inner.pass_index = ter.pass_index
    old = ter.data
    ter.data = outer_me
    bpy.data.meshes.remove(old)
    return inner, ter


def add_displacement(ter, mats, survey_half=None, adaptive=False):
    """Micro-relief per seabed material as shader displacement, resolved by Cycles adaptive subdivision (~1 px
    micropolygons near the camera, on any trajectory), mixed with the same habitat weights as the shaders.
    Amplitudes follow Infinigen's geo_* SDF perturbations (stone: 8-15 cm low-frequency bumps + ~1 cm noise;
    cobbles ~8 cm; sand ripples; mud nearly flat). If survey_half is given, only faces inside |x|,|y| <= survey_half
    + 2 m get adaptive subdivision (separate object); the rest keeps the plain mesh."""
    mat = ter.data.materials[0]
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    pos = N.new("ShaderNodeTexCoord").outputs["Object"]

    def sock(v, node_in):
        if isinstance(v, (int, float)):
            node_in.default_value = v
        else:
            L.new(v, node_in)

    def m(op, a, b=0.0):
        x = N.new("ShaderNodeMath")
        x.operation = op
        sock(a, x.inputs[0])
        sock(b, x.inputs[1])
        return x.outputs[0]

    def noise(scale, detail, rough, w):
        x = N.new("ShaderNodeTexNoise")
        x.noise_dimensions = "4D"
        L.new(pos, x.inputs["Vector"])
        for k, v in (("Scale", scale), ("Detail", detail), ("Roughness", rough), ("W", w)):
            x.inputs[k].default_value = v
        return m("SUBTRACT", x.outputs["Fac"], 0.5)

    def voronoi(scale, feature="F1", out="Distance"):
        x = N.new("ShaderNodeTexVoronoi")
        x.feature = feature
        L.new(pos, x.inputs["Vector"])
        x.inputs["Scale"].default_value = scale
        return x.outputs[out]

    def stone():
        bumps = m("MULTIPLY", noise(0.5, 6, 0.6, 1.3), 0.22)                       # 8-15 cm, metre scale
        ridged = m("MULTIPLY", m("SUBTRACT", 0.25, m("ABSOLUTE", noise(3.0, 8, 0.7, 2.6))), 0.12)  # 3-6 cm ridges
        fine = m("MULTIPLY", noise(15, 12, 0.65, 4.1), 0.02)                        # cm grain
        return m("ADD", m("ADD", bumps, ridged), fine)

    def cobble_stone():
        d = voronoi(12.0)                                    # ~8 cm cobbles
        dome = m("MULTIPLY", m("POWER", m("MAXIMUM", m("SUBTRACT", 1.0, m("MULTIPLY", d, 1.4)), 0.0), 0.6), 0.04)
        return m("ADD", dome, m("MULTIPLY", noise(40, 4, 0.5, 2.2), 0.004))

    def sand():
        wv = N.new("ShaderNodeTexWave")
        L.new(pos, wv.inputs["Vector"])
        wv.inputs["Scale"].default_value = 1.2               # ripple wavelength ~10-15 cm
        wv.inputs["Distortion"].default_value = 3.0
        wv.inputs["Detail"].default_value = 2.0
        rip = m("MULTIPLY", m("SUBTRACT", wv.outputs["Fac"], 0.5), 0.018)
        return m("ADD", rip, m("MULTIPLY", noise(25, 4, 0.5, 7.7), 0.004))

    def mud():
        return m("ADD", m("MULTIPLY", noise(2, 4, 0.5, 5.5), 0.012), m("MULTIPLY", noise(30, 2, 0.4, 9.1), 0.002))

    fn = dict(stone=stone, cobble_stone=cobble_stone, sand=sand, mud=mud)
    num, den = 0.0, 0.0
    for name in mats:
        at = N.new("ShaderNodeAttribute")
        at.attribute_name = f"w_{name}"
        w = at.outputs["Fac"]
        num = m("ADD", num, m("MULTIPLY", w, fn[name]()))
        den = m("ADD", den, w)
    h = m("DIVIDE", num, m("MAXIMUM", den, 1e-4))
    if "rock_disp" in ter.data.attributes:                 # no rock micro-relief under the sediment cover
        at = N.new("ShaderNodeAttribute")
        at.attribute_name = "rock_disp"
        h = m("MULTIPLY", h, at.outputs["Fac"])
    disp = N.new("ShaderNodeDisplacement")
    disp.inputs["Midlevel"].default_value = 0.0
    disp.inputs["Scale"].default_value = 1.0
    L.new(h, disp.inputs["Height"])
    out = next(x for x in N if x.bl_idname == "ShaderNodeOutputMaterial" and x.is_active_output)
    L.new(disp.outputs[0], out.inputs["Displacement"])
    mat.displacement_method = "BOTH"
    ter.data.shade_smooth()
    if not adaptive:
        # Default: displacement "BOTH" on the plain mesh = true displacement at the vertices (Infinigen's mesher
        # gives ~5 cm triangles at 120 m / 768 cells x 3 upscale) + bump for finer grain. Adaptive subdivision over
        # a 120 m scene needs more than 22 GB of extra RAM in Cycles.
        return [ter]
    objs = [ter]
    if survey_half is not None:
        inner, outer = split_mesh(ter, survey_half + 2.0)
        objs = [inner]
    for o in objs:
        sub = o.modifiers.new("adaptive", "SUBSURF")
        sub.subdivision_type = "SIMPLE"
        sub.levels = 0                   # never subdivide in a depsgraph evaluation (6 M tris -> tens of GB)
        sub.render_levels = 0            # Cycles adaptive dicing replaces the levels at render time
        o.cycles.use_adaptive_subdivision = True
    sc = bpy.context.scene
    sc.cycles.feature_set = "EXPERIMENTAL"
    sc.cycles.dicing_rate = 1.0
    sc.cycles.offscreen_dicing_scale = 8.0
    sc.cycles.max_subdivisions = 10
    return objs


# ------------------------------------------------------------------------------------------- library
MAX_TRIS = 400_000          # per variant, in memory only (library files untouched); 2 mm/px at 2 m altitude
NO_DECIMATE = ("urchin_",)  # thin spines collapse under decimation: use the lighter variants instead
_VARIANTS: dict = {}


def _decimate(o, target):
    n = len(o.data.polygons)
    if n <= target:
        return
    # evaluated_depsgraph_get() evaluates the WHOLE scene: refuse if the terrain already has modifiers
    # (subdividing the full terrain here would need tens of GB)
    heavy = [ob.name for ob in bpy.context.scene.objects if ob.type == "MESH" and ob.modifiers]
    if heavy:
        raise RuntimeError(f"_decimate called after modifiers were added to {heavy}; preload variants first")
    bpy.context.scene.collection.objects.link(o)
    m = o.modifiers.new("dec", "DECIMATE")
    m.ratio = target / n
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    o.modifiers.remove(m)
    old = o.data
    o.data = me
    bpy.data.meshes.remove(old)
    bpy.context.scene.collection.objects.unlink(o)


# Laminaria hyperborea: dark olive-brown, ~5-8 % reflectance (linear RGB). Infinigen's monocot ramp gives
# saturated yellow-green or red-brown, which read orange after the underwater white balance.
KELP_DARK = np.array([0.030, 0.022, 0.009])
KELP_LIGHT = np.array([0.072, 0.054, 0.019])


def recolour_kelp(o, k):
    rng = np.random.default_rng(1000 + k)
    for slot in o.material_slots:
        m = slot.material
        if m is None or not m.use_nodes:
            continue
        m = m.copy() if m.users > 1 else m
        slot.material = m
        for n in m.node_tree.nodes:
            if n.bl_idname != "ShaderNodeValToRGB":
                continue
            val = rng.uniform(0.85, 1.15)                    # per-variant brightness
            olive = rng.uniform(-0.06, 0.06)                 # hue: more olive (+g) or more brown (-g)
            for e in n.color_ramp.elements:
                c = KELP_DARK if e.position < 0.5 else KELP_LIGHT
                c = c * val * np.array([1.0, 1.0 + olive, 1.0])
                e.color = (*c.tolist(), 1.0)


def refine_rock(o, seed=0, levels=2, amp=0.08):
    """Infinigen's BlenderRockFactory rocks are ~200 tris (Infinigen refines them in-scene): Catmull-Clark
    subdivision + lumpy noise displacement scaled to the rock size, applied. Same evaluation guard as _decimate."""
    heavy = [ob.name for ob in bpy.context.scene.objects if ob.type == "MESH" and ob.modifiers]
    if heavy:
        raise RuntimeError(f"refine_rock called after modifiers were added to {heavy}; preload variants first")
    size = float(max(o.dimensions))
    bpy.context.scene.collection.objects.link(o)
    sub = o.modifiers.new("sub", "SUBSURF")
    sub.levels = sub.render_levels = levels
    tex = bpy.data.textures.new(f"rocknoise_{o.name}", "CLOUDS")
    tex.noise_scale = 0.3 * size
    tex.noise_depth = 3
    tex.noise_basis = "VORONOI_F1" if seed % 2 else "BLENDER_ORIGINAL"
    dsp = o.modifiers.new("dsp", "DISPLACE")
    dsp.texture = tex
    dsp.texture_coords = "LOCAL"
    dsp.strength = amp * size
    dsp.mid_level = 0.5
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
    for m in list(o.modifiers):
        o.modifiers.remove(m)
    old = o.data
    o.data = me
    bpy.data.meshes.remove(old)
    bpy.data.textures.remove(tex)
    bpy.context.scene.collection.objects.unlink(o)


LICHEN = None   # per-scene lichen config (main sets it): dict(items, cover, patch_m, seed) or None


def set_stone(o):
    """Stone on the rock body; keeps extra slots of merged lichen (has_lichen meshes)."""
    if o.data.get("has_lichen"):
        o.data.materials[0] = stone_material()
    else:
        o.data.materials.clear()
        o.data.materials.append(stone_material())


def grow_lichen(o, seed, cover, patch_m):
    """Infinigen lichen (LichenFactory scatter, as in infinigenBenthic) on patches of a library rock variant
    (~cover of its surface, patches patch_m across, not on undersides), realised and merged into the variant
    mesh as extra material slots, so every placement of the variant carries it."""
    import bmesh
    from scipy.spatial import cKDTree

    from infinigen.assets.scatters import lichen as lichen_scatter
    from infinigen.core.nodes.node_info import Nodes
    heavy = [ob.name for ob in bpy.context.scene.objects if ob.type == "MESH" and ob.modifiers]
    if heavy:
        raise RuntimeError(f"grow_lichen called after modifiers were added to {heavy}; preload variants first")
    me = o.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    nz = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("normal", nz)
    nz = nz.reshape(-1, 3)[:, 2]
    rng = np.random.default_rng(seed)
    tree = cKDTree(co)
    mask = np.zeros(n, bool)
    cand = np.nonzero(nz > -0.3)[0]
    for _ in range(5000):
        if mask.mean() >= cover:
            break
        mask[tree.query_ball_point(co[rng.choice(cand)], rng.uniform(*patch_m) / 2)] = True
    me.attributes.new("lichen_mask", "FLOAT", "POINT").data.foreach_set("value", mask.astype(np.float32))
    # rock body: one slot (stone set later by set_stone), lichen slots follow
    fi = np.zeros(len(me.polygons), np.int32)
    me.polygons.foreach_set("material_index", fi)
    me.materials.clear()
    me.materials.append(stone_material())

    def sel(nw):
        return nw.new_node(Nodes.NamedAttribute, ["lichen_mask"], attrs={"data_type": "FLOAT"})

    bpy.context.scene.collection.objects.link(o)
    before = set(bpy.data.objects)
    np.random.seed(seed % (2**31))
    sc = lichen_scatter.apply(o, selection=sel)
    for m in sc.modifiers:                                   # realise the instances before reading the mesh
        if m.type == "NODES":
            ng = m.node_group
            out = next(x for x in ng.nodes if x.bl_idname == "NodeGroupOutput")
            lk = next(lk for lk in ng.links if lk.to_node == out)
            rz = ng.nodes.new("GeometryNodeRealizeInstances")
            src = lk.from_socket
            ng.links.remove(lk)
            ng.links.new(src, rz.inputs[0])
            ng.links.new(rz.outputs[0], out.inputs[0])
    dg = bpy.context.evaluated_depsgraph_get()
    lm = bpy.data.meshes.new_from_object(sc.evaluated_get(dg), preserve_all_data_layers=False, depsgraph=dg)
    lm.transform(o.matrix_world.inverted() @ sc.matrix_world)
    off = len(me.materials)
    mi = np.empty(len(lm.polygons), np.int32)
    lm.polygons.foreach_get("material_index", mi)
    lm.polygons.foreach_set("material_index", mi + off)
    for m in lm.materials:
        me.materials.append(m)
    n_lichen = len(lm.polygons)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.from_mesh(lm)                                         # appends
    bm.to_mesh(me)
    bm.free()
    me["has_lichen"] = 1
    bpy.data.meshes.remove(lm)
    bpy.context.scene.collection.objects.unlink(o)
    for ob in set(bpy.data.objects) - before:                # scatter object + lichen asset objects
        bpy.data.objects.remove(ob, do_unlink=True)
    for c in list(bpy.data.collections):
        if ("lichen" in c.name or c.name == "scatters") and not c.objects:
            bpy.data.collections.remove(c)
    print(f"lichen on {o.name}: {n_lichen} faces, cover {mask.mean():.2f}", flush=True)


def load_variants(item, max_n=None):
    """Variants of a library item, loaded once (shared by dressing and instances)."""
    if item in _VARIANTS:
        return _VARIANTS[item]
    meta = yaml.safe_load((LIB / item / "meta.yaml").read_text())
    files = sorted((LIB / item).glob("v*.blend"))[:max_n]
    if item.startswith(NO_DECIMATE):
        tris = {v["file"]: v["tris"] for v in meta["variants"]}
        light = [f for f in files if tris.get(f.name, 0) <= 1.75 * MAX_TRIS]
        files = light or sorted(files, key=lambda f: tris.get(f.name, 0))[:1]
    objs = []
    for f in files:
        with bpy.data.libraries.load(str(f), link=False) as (src, dst):
            dst.objects = list(src.objects)
        objs += [o for o in dst.objects if o is not None and o.type == "MESH"]
    if not item.startswith(NO_DECIMATE):
        for o in objs:
            if not o.get("reduced"):              # assets/prebuilt: stored already reduced
                _decimate(o, MAX_TRIS)
    if item.startswith("kelp_"):
        for k, o in enumerate(objs):
            recolour_kelp(o, k)
    if item == "rock_ig":                         # ~200-tri Infinigen rocks: refine like Infinigen's scene does
        for k, o in enumerate(objs):
            refine_rock(o, seed=k)
    if LICHEN and item in LICHEN["items"]:
        for k, o in enumerate(objs):
            r = np.random.default_rng([LICHEN["seed"], k, len(item)])
            grow_lichen(o, int(r.integers(1 << 30)), float(r.uniform(*LICHEN["cover"])), LICHEN["patch_m"])
    _VARIANTS[item] = (objs, meta)
    return objs, meta


def stone_material():
    from infinigen.core import surface
    if "lib_stone" not in bpy.data.materials:
        m = surface.shaderfunc_to_material(shader("stone"))
        m.name = "lib_stone"
    return bpy.data.materials["lib_stone"]


def library_collection(name):
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    bpy.context.view_layer.layer_collection.children[name].exclude = True
    return col


def instancer_tree():
    if "ig_instancer" in bpy.data.node_groups:
        return bpy.data.node_groups["ig_instancer"]
    ng = bpy.data.node_groups.new("ig_instancer", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Collection", in_out="INPUT", socket_type="NodeSocketCollection")
    ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    ci = N.new("GeometryNodeCollectionInfo")
    ci.transform_space = "ORIGINAL"
    ci.inputs["Separate Children"].default_value = True
    ci.inputs["Reset Children"].default_value = True
    iop = N.new("GeometryNodeInstanceOnPoints")
    iop.inputs["Pick Instance"].default_value = True
    na = {}
    for k, t in (("variant", "INT"), ("rot", "FLOAT_VECTOR"), ("scl", "FLOAT_VECTOR")):
        n = N.new("GeometryNodeInputNamedAttribute")
        n.data_type = t
        n.inputs["Name"].default_value = k
        na[k] = n
    L.new(gi.outputs["Collection"], ci.inputs["Collection"])
    L.new(gi.outputs["Geometry"], iop.inputs["Points"])
    L.new(ci.outputs["Instances"], iop.inputs["Instance"])
    L.new(na["variant"].outputs["Attribute"], iop.inputs["Instance Index"])
    L.new(na["rot"].outputs["Attribute"], iop.inputs["Rotation"])
    L.new(na["scl"].outputs["Attribute"], iop.inputs["Scale"])
    L.new(iop.outputs["Instances"], go.inputs["Geometry"])
    return ng


def align_rot(normals, yaw):
    """Euler XYZ rotating +z to each normal, after a yaw about the local z."""
    out = np.zeros((len(yaw), 3), np.float32)
    for i, (n, a) in enumerate(zip(normals, yaw)):
        q = Vector((0, 0, 1)).rotation_difference(Vector(n))
        R = q.to_matrix() @ Matrix.Rotation(a, 3, "Z")
        out[i] = R.to_euler("XYZ")[:]
    return out


def scatter_dressing(cls, cfg, dens, dem, size_m, rng, current_az):
    """Poisson points from a density raster (per m^2), as one point cloud object instancing the class's assets."""
    res = size_m / dens.shape[1]
    lam = dens.astype(np.float64) * res * res
    n = rng.poisson(lam.sum())
    if n == 0:
        return None, {}
    p = (lam / lam.sum()).ravel()
    idx = rng.choice(p.size, n, p=p)
    r, c = np.unravel_index(idx, dens.shape)
    x = -size_m / 2 + (c + rng.uniform(0, 1, n)) * res
    y = size_m / 2 - (r + rng.uniform(0, 1, n)) * res
    # variants: all variants of all items, item weight split evenly over its variants
    col = library_collection(f"lib_{cls}")
    entries, w = [], []
    for item, wt in cfg["items"].items():
        objs, meta = load_variants(item)
        if cfg.get("copy_variants"):            # variants are shared with other classes: own copies (mesh shared)
            objs = [o.copy() for o in objs]
        for o in objs:
            if item in ("rock_ig", "boulder_ig"):
                set_stone(o)
            d = np.array(o.dimensions[:])
            sv = np.ones(3, np.float32)
            cap = dict(max=cfg["max_size_m"]) if "max_size_m" in cfg else SIZE_CAP.get(item, {})
            if "max" in cap and d.max() > cap["max"]:
                sv[:] = cap["max"] / d.max()
            if "max_xy" in cap and d[:2].max() > cap["max_xy"]:
                sv[:2] = cap["max_xy"] / d[:2].max()
            entries.append((item, o, max(d[2] * sv[2], 1e-3), sv))
            w.append(wt / len(objs))
    entries_sorted = sorted(range(len(entries)), key=lambda i: entries[i][1].name)
    for k, i in enumerate(entries_sorted):
        o = entries[i][1]
        o.name = f"{k:03d}_{o.name}"
        col.objects.link(o)
    order = {i: k for k, i in enumerate(entries_sorted)}
    w = np.array(w) / np.sum(w)
    pick = rng.choice(len(entries), n, p=w)
    variant = np.array([order[i] for i in pick], np.int32)
    s = rng.uniform(*cfg.get("scale", (0.8, 1.2)), n).astype(np.float32)
    heights = np.array([entries[i][2] for i in pick]) * s
    svec = np.array([entries[i][3] for i in pick], np.float32) * s[:, None]
    z = dem.bilinear(x, y) - np.array([BURY.get(cls, 0.0) for _ in range(n)]) * heights
    if cls == "kelp_plant":                      # upright, streaming with the current
        yaw = np.radians(current_az + rng.normal(0, 15, n))
        rot = np.stack([np.zeros(n), np.zeros(n), yaw], -1).astype(np.float32)
    elif cls in SLOPE_FOLLOW:
        rot = align_rot(dem.normal(x, y), rng.uniform(0, 2 * np.pi, n))
    else:
        rot = np.stack([np.zeros(n), np.zeros(n), rng.uniform(0, 2 * np.pi, n)], -1).astype(np.float32)
    me = bpy.data.meshes.new(f"pts_{cls}")
    me.from_pydata(np.column_stack([x, y, z]).tolist(), [], [])
    for k, data, t in (("variant", variant, "INT"), ("rot", rot, "FLOAT_VECTOR"),
                       ("scl", svec, "FLOAT_VECTOR")):
        a = me.attributes.new(k, t, "POINT")
        a.data.foreach_set("value" if t == "INT" else "vector", np.ascontiguousarray(data).ravel())
    ob = bpy.data.objects.new(f"dressing_{cls}", me)
    bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new("instancer", "NODES")
    mod.node_group = instancer_tree()
    sock = next(s_.identifier for s_ in mod.node_group.interface.items_tree if getattr(s_, "name", "") == "Collection"
                and getattr(s_, "in_out", "") == "INPUT")
    mod[sock] = col
    counts = {}
    for i in pick:
        counts[entries[i][0]] = counts.get(entries[i][0], 0) + 1
    return dict(x=x, y=y, top=z + heights * (1 - BURY.get(cls, 0.0))), counts


# ------------------------------------------------------------------------------------------- discrete instances
POSE = {  # (rotation to apply before yaw, bury fraction of height)
    "old_tyre": ((math.pi / 2, 0, 0), 0.3),
    "rusted_wheel_rim_01": ((math.pi / 2, 0, 0), 0.2),
    "antique_ceramic_vase_01": ((math.pi / 2, 0, 0), 0.25),
    "boulder_ig": ((0, 0, 0), 0.15),
    "bush_coral": ((0, 0, 0), 0.0),
}


def place_instances(feats, spec, dem, rng):
    assets = {k: o["asset"] for k, o in spec.get("objects", {}).items()}
    loaded, placed = {}, []
    col = bpy.data.collections.new("instances")
    bpy.context.scene.collection.children.link(col)
    for f in feats:
        p = f["properties"]
        if p.get("kind") != "object":
            continue
        item = assets.get(p["cls"], p["cls"])
        if item not in loaded:
            objs, _ = load_variants(item)
            libc = library_collection(f"lib_inst_{item}")
            for o in objs:
                if item in ("boulder_ig", "rock_ig"):
                    set_stone(o)
                libc.objects.link(o)
            loaded[item] = objs
        src = loaded[item][rng.integers(len(loaded[item]))]
        ob = bpy.data.objects.new(f"inst{p['id']:04d}_{p['cls']}", src.data)
        col.objects.link(ob)
        pre, bury = POSE.get(item, ((0, 0, 0), 0.0))
        R0 = Euler(pre, "XYZ").to_matrix().to_4x4()
        # size: largest extent after the pre-rotation
        co = np.empty(len(src.data.vertices) * 3, np.float32)
        src.data.vertices.foreach_get("co", co)
        V = co.reshape(-1, 3) @ np.array(R0.to_3x3()).T
        ext = V.max(0) - V.min(0)
        k = p["size_m"] / max(ext[0], ext[1], ext[2])
        zmin = V[:, 2].min() * k
        h = ext[2] * k
        x, y = p["x"], p["y"]
        ob.matrix_world = (Matrix.Translation((x, y, float(dem.bilinear(np.array([x]), np.array([y]))[0]) - zmin - bury * h))
                           @ Matrix.Rotation(math.radians(p["yaw_deg"]), 4, "Z") @ Matrix.Scale(k, 4) @ R0)
        ob["instance_id"], ob["cls"], ob["role"] = int(p["id"]), p["cls"], p["role"]
        ob.pass_index = int(p["id"])
        placed.append(dict(id=p["id"], cls=p["cls"], role=p["role"], item=item, variant=src.name, x=x, y=y,
                           size_m=p["size_m"], scale=float(k), top=float(dem.bilinear(np.array([x]), np.array([y]))[0]) + h * (1 - bury)))
    return placed


# ------------------------------------------------------------------------------------------- built bathymetry
def pack_external_images():
    """Pack every image file used by the scene (sediment photo textures, ...) into the .blend, so master.blend can be
    sent on its own. The asset_library paths Blender lists for appended data are bookkeeping only (data is local)."""
    n = 0
    for im in bpy.data.images:
        if im.source == "FILE" and im.filepath and not im.packed_file:
            im.pack()
            n += 1
    return n


def render_heightmaps(out_dir, size_m, res_m=0.1, z_cam=5.0):
    """Top-down orthographic Cycles depth renders of the built scene (water hidden) -> elevation rasters, row 0 =
    north, same grid as dem.npy. Includes render-time displacement. Writes
      dem_objects.npy: seabed (rock + sediment) + discrete instances (targets, distractors, anomalies);
      dem_full.npy:    + all dressing (kelp canopy, urchins, shells, small rocks, ...).
    Restores the render settings it changes."""
    sc = bpy.context.scene
    vl = bpy.context.view_layer
    n = int(round(size_m / res_m))
    saved = dict(cam=sc.camera, rx=sc.render.resolution_x, ry=sc.render.resolution_y, pct=sc.render.resolution_percentage,
                 spp=sc.cycles.samples, den=sc.cycles.use_denoising, zp=vl.use_pass_z, nodes=sc.use_nodes,
                 comp=sc.render.use_compositing, mb=sc.cycles.max_bounces, fw=sc.cycles.filter_width)
    hidden = {o.name: o.hide_render for o in bpy.data.objects}
    cam = bpy.data.objects.new("cam_heightmap", bpy.data.cameras.new("cam_heightmap"))
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = size_m
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.clip_start, cam.data.clip_end = 0.01, 500.0
    cam.location = (0.0, 0.0, z_cam)
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.resolution_x = sc.render.resolution_y = n
    sc.render.resolution_percentage = 100
    sc.cycles.samples = 1
    sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 0
    sc.cycles.filter_width = 0.01                           # sample at the pixel centre
    vl.use_pass_z = True
    sc.use_nodes = True
    sc.render.use_compositing = True
    nt = sc.node_tree
    rl = nt.nodes.new("CompositorNodeRLayers")
    vw = nt.nodes.new("CompositorNodeOutputFile")           # Viewer images are not filled in background mode
    tmp = Path(out_dir) / "_heightmap_tmp"
    vw.base_path = str(tmp)
    vw.format.file_format = "OPEN_EXR"
    vw.format.color_depth = "32"
    vw.format.color_mode = "RGB"
    vw.file_slots[0].path = "depth_"
    nt.links.new(rl.outputs["Depth"], vw.inputs[0])
    for o in bpy.data.objects:
        if o.name == "water" or o.type == "LIGHT":
            o.hide_render = True
    results = {}
    for name, show_dressing in (("dem_objects", False), ("dem_full", True)):
        for o in bpy.data.objects:
            if o.name.startswith("dressing_"):
                o.hide_render = hidden[o.name] if show_dressing else True
        for f in tmp.glob("depth_*.exr") if tmp.exists() else []:
            f.unlink()
        bpy.ops.render.render(write_still=False)
        f = next(tmp.glob("depth_*.exr"))
        img = bpy.data.images.load(str(f))
        img.colorspace_settings.name = "Non-Color"
        d = np.array(img.pixels[:], np.float32).reshape(n, n, -1)[::-1, :, 0]
        bpy.data.images.remove(img)
        f.unlink()
        z = np.where(d < 1e5, z_cam - d, np.nan).astype(np.float32)
        np.save(Path(out_dir) / f"{name}.npy", z)
        results[name] = z
        print(f"{name}: {np.isnan(z).mean() * 100:.2f} % no hit, z {np.nanmin(z):.2f} .. {np.nanmax(z):.2f}", flush=True)
    if tmp.exists():
        tmp.rmdir()
    for nm, h in hidden.items():                              # restore
        if nm in bpy.data.objects:
            bpy.data.objects[nm].hide_render = h
    nt.nodes.remove(rl)
    nt.nodes.remove(vw)
    bpy.data.objects.remove(cam, do_unlink=True)
    sc.camera, sc.render.resolution_x, sc.render.resolution_y = saved["cam"], saved["rx"], saved["ry"]
    sc.render.resolution_percentage, sc.cycles.samples, sc.cycles.use_denoising = saved["pct"], saved["spp"], saved["den"]
    vl.use_pass_z, sc.use_nodes, sc.render.use_compositing = saved["zp"], saved["nodes"], saved["comp"]
    sc.cycles.max_bounces, sc.cycles.filter_width = saved["mb"], saved["fw"]
    return results


def export_bathymetry(out_dir, template):
    """GeoTIFFs + covariates on the built seabed, written by the project venv (rasterio)."""
    import subprocess
    r = subprocess.run([str(ROOT / ".venv/bin/python"), "-m", "seabed_scenes.export_bathymetry",
                        "--build", str(Path(out_dir).resolve()), "--template", str(Path(template).resolve())],
                       cwd=ROOT, capture_output=True, text=True)
    print(r.stdout.strip(), flush=True)
    if r.returncode != 0:
        print(f"export_bathymetry FAILED: {r.stderr.strip()[-500:]}", flush=True)


# ------------------------------------------------------------------------------------------- water, light, cameras
def render_frame(cam, out_jpg, cal):
    """Render with the AUV rig. <name>.jpg: fixed survey white balance + exposure (auv_rig.calibrate);
    <name>_ae.jpg: same white balance, exposure scaled so the median luminance is 18 % grey (gain 0.5-16x)."""
    from PIL import Image
    bpy.context.scene.camera = cam
    a = auv_rig.render_linear(out_jpg.with_suffix(".exr"))
    out_jpg.with_suffix(".exr").unlink()
    Image.fromarray(auv_rig.develop(a, cal)).save(out_jpg, quality=90)
    g = np.array(cal["gains_rgb"], np.float32)
    ev = float(np.clip(0.18 / max(np.median((a * g).mean(2)), 1e-6), 0.5, 16.0))
    Image.fromarray(auv_rig.develop(a, dict(cal, gains_rgb=(g * ev).tolist()))).save(
        out_jpg.with_name(out_jpg.stem + "_ae.jpg"), quality=90)
    return ev


def render_overview(cam, out_jpg):
    """Layout view without water (daylight only), median auto exposure."""
    from PIL import Image
    bpy.context.scene.camera = cam
    a = auv_rig.render_linear(out_jpg.with_suffix(".exr"))
    out_jpg.with_suffix(".exr").unlink()
    a = np.clip(a * (0.18 / max(np.percentile(a.mean(2), 50), 1e-6)), 0, 1)
    a = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1 / 2.4) - 0.055)
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(out_jpg, quality=90)


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--terrain", type=Path, required=True)
    ap.add_argument("--layers", type=Path, required=True)
    ap.add_argument("--template", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--shots", type=int, default=6, help="down-camera test shots")
    ap.add_argument("--no_render", action="store_true")
    ap.add_argument("--lichen", choices=["auto", "on", "off"], default="auto",
                    help="lichen on boulders / loose rocks: auto = per-scene draw (rock_variation.lichen.prob_scene)")
    ap.add_argument("--adaptive", action="store_true",
                    help="Cycles adaptive subdivision on the survey terrain (only for coarse terrain meshes; heavy RAM)")
    a = ap.parse_args()
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    import infinigen_examples.generate_nature  # noqa: F401
    from infinigen.core import init
    folder = [Path("infinigen_examples/configs_nature/scene_types")]
    init.apply_gin_configs(config_folders="infinigen_examples/configs_nature",
                           configs=["base_nature.gin", "kelp_forest.gin"], overrides=[], skip_unknown=True,
                           mandatory_folders=folder, mutually_exclusive_folders=folder)

    spec = yaml.safe_load(a.template.read_text())
    resolved = yaml.safe_load((a.layers / "scene_resolved.yaml").read_text())
    names = [resolved["summary"]["classes"][i] for i in sorted(resolved["summary"]["classes"])]
    size_m = spec["grid"]["size_m"]
    seed = int(resolved["seed"])
    rng = np.random.default_rng([seed, 4242])
    hab = load_raster(a.layers / "habitat.tif").astype(np.int32)
    dem = Raster(np.load(a.terrain / "dem.npy").astype(np.float32), size_m)
    if np.isnan(dem.a).any():
        from scipy import ndimage
        idx = ndimage.distance_transform_edt(np.isnan(dem.a), return_distances=False, return_indices=True)
        dem.a = dem.a[tuple(idx)]

    half_sv = spec["grid"]["survey_size_m"] / 2
    sv = np.abs(np.arange(dem.a.shape[0]) * dem.res - size_m / 2 + dem.res / 2) <= half_sv
    depth_survey = float(-np.median(dem.a[np.ix_(sv, sv)]))
    cal = auv_rig.calibrate(alt_m=2.0, depth_m=round(depth_survey))     # resets the file: before the scene
    print(f"camera calibration (grey card at 2 m, {round(depth_survey)} m deep): gains {cal['gains_rgb']}", flush=True)

    ter, sed = setup_terrain(a.terrain / "terrain.blend", hab, names, spec, size_m, seed, dem)
    mem("rock loaded+culled+material")
    init.configure_blender()
    auv_rig.setup_cycles(a.samples)                          # engine = Cycles before any subdivision modifier
    ccfg = {**CONTACT_DEFAULT, **spec.get("contact_zone", {})}
    sed["contact"] = contact_raster(sed, dem.res, np.random.default_rng([seed, 5151]), ccfg)
    print(f"contact zone: {float((sed['contact'] > 0.05).mean() * 100):.1f} % of cells", flush=True)
    sed_objs, sed_picks, sed_faces = build_sediment_layer(sed, spec, size_m, half_sv,
                                                              np.random.default_rng([seed, 3131]))
    rv_params = rock_variation_params(spec, sed_picks, np.random.default_rng([seed, 6161]))
    from seabed_scenes import materials as smat
    for m in {s_.material for s_ in ter.material_slots if s_.material}:
        smat.rock_variation(m, seed=seed, **rv_params)
    smat.rock_variation(stone_material(), seed=seed + 1, **rv_params)   # loose rocks / boulders (no silt attr)
    mem("contact zone + rock variation")
    z_final = np.where(sed["w"] > 0.02, np.maximum(dem.a, sed["z_sed"]), dem.a).astype(np.float32)
    dem.a = z_final                                          # placements and cameras use the built seabed
    np.save(a.out / "dem_final.npy", z_final)
    items = {it for cfg in spec.get("dressing", {}).values() for it in cfg["items"]}
    items |= {o["asset"] for o in spec.get("objects", {}).values()}
    items |= {an["object"] for an in spec.get("anomalies", [])}
    global LICHEN
    lc = (spec.get("rock_variation") or {}).get("lichen")
    if lc:
        on = {"on": True, "off": False}.get(a.lichen)
        if on is None:
            on = bool(np.random.default_rng([seed, 8181]).uniform() < lc["prob_scene"])
        if on:
            LICHEN = dict(items=lc["items"], cover=lc["cover"], patch_m=lc["patch_m"], seed=seed)
    print(f"lichen: {LICHEN}", flush=True)
    for it in sorted(items):                                 # load + decimate every variant before any
        load_variants(it)                                    # instancer modifiers exist
    mem("library preloaded")
    split = half_sv if size_m > 60 else None
    add_displacement(ter, [spec.get("rock_material", "stone")], split, adaptive=a.adaptive)
    mem("displacement")
    t_ter = time.time() - t0
    current_az = float(rng.uniform(0, 360))
    report = dict(scene=resolved["scene"], seed=seed, current_dir_deg_enu=current_az, dressing={},
                  tris_rock=len(ter.data.polygons), quads_sediment=sed_faces, sediment_textures=sed_picks,
                  sediment_layer={k: v for k, v in sed["cfg"].items() if k not in ("pool",)},
                  survey_depth_m=round(depth_survey, 2), camera_calibration=cal, rock_variation=rv_params,
                  lichen=LICHEN,
                  contact_zone={k: v for k, v in ccfg.items()},
                  dem_final="dem_final.npy = max(rock, sediment) where sediment; covariates use dem.npy")
    tops = []
    deb = ccfg.get("debris")
    if deb:                                       # pebbles / shell hash along the rock-sediment contact
        dcfg = dict(deb, copy_variants=True)
        dens = (sed["contact"] * deb["density_per_m2"]).astype(np.float32)
        pts, counts = scatter_dressing("contact_debris", dcfg, dens, dem, size_m,
                                      np.random.default_rng([seed, 7171]), current_az)
        report["dressing"]["contact_debris"] = counts
        print(f"dressing contact_debris: {sum(counts.values())} instances {counts}", flush=True)
        mem("dressing contact_debris")
    for cls, cfg in spec.get("dressing", {}).items():
        f = a.layers / f"density_{cls}.tif"
        if not f.exists():
            continue
        pts, counts = scatter_dressing(cls, cfg, load_raster(f).astype(np.float32), dem, size_m, rng, current_az)
        report["dressing"][cls] = counts
        if pts:
            tops.append((cls, pts))
        print(f"dressing {cls}: {sum(counts.values())} instances {counts}", flush=True)
        mem(f"dressing {cls}")
    feats = json.loads((a.layers / "instances.geojson").read_text())["features"]
    placed = place_instances(feats, spec, dem, rng)
    mem("instances")
    report["instances"] = placed
    auv_rig.water_box(size_m * 1.5, float(dem.a.min()) - 2.0, 0.0)     # real water column up to the surface
    auv_rig.daylight()

    # canopy-top raster (kelp tops) for the altitude rule: 2 m above the highest thing below the camera
    # test-shot altitude (stand-in for the survey trajectory): 2 m above the ground below the camera
    # (DVL-like, 1 m-smoothed), at least 1 m above rock / objects / small dressing within 1.5 m, and 2 m
    # above kelp tops within 3.5 m (the robot flies above the canopy)
    from scipy import ndimage
    obst = dem.a.copy()
    kelp = np.full_like(dem.a, -1e9)
    for cls, pts in tops:
        r, c = dem.rc(pts["x"], pts["y"])
        np.maximum.at(kelp if cls == "kelp_plant" else obst, (r, c), pts["top"])
    for p in placed:
        r, c = dem.rc(np.array([p["x"]]), np.array([p["y"]]))
        obst[r, c] = np.maximum(obst[r, c], p["top"])
    clear_r = Raster(np.maximum(ndimage.maximum_filter(obst, size=int(2.0 / dem.res)) + 1.0,
                                ndimage.maximum_filter(kelp, size=int(3.5 / dem.res)) + 2.0), size_m)
    ground_r = Raster(ndimage.uniform_filter(dem.a, size=int(1.0 / dem.res)), size_m)

    def cam_z(x, y):
        zg = ground_r.bilinear(np.atleast_1d(x), np.atleast_1d(y))
        return np.maximum(zg + 2.0, clear_r.bilinear(np.atleast_1d(x), np.atleast_1d(y))), zg

    # test shots: targets/distractor/anomalies + one per habitat present in the survey, then overview
    shots = []
    objs_sv = [f["properties"] for f in feats if f["properties"].get("kind") == "object" and f["properties"]["in_survey"]]
    for role, k in (("target", 2), ("distractor", 1), ("anomalous", 99)):
        for p in [q for q in objs_sv if q["role"] == role][:k]:
            shots.append((f"{p['role']}_{p['cls']}_{p['id']}", p["x"], p["y"]))
    n_obj = len(shots)
    X = np.linspace(-half_sv + 3, half_sv - 3, 40)
    for hi, hn in enumerate(names):
        cand = [(x, y) for x in X for y in X if hab[dem.rc(np.array([x]), np.array([y]))][0] == hi]
        if cand:                                   # random among the spots an AUV sees from ~2 m (lowest altitude)
            cx, cy = np.array(cand).T
            zc, zg = cam_z(cx, cy)
            alt = zc - zg
            ok = np.nonzero(alt <= max(2.3, float(alt.min()) + 0.1))[0]
            k = ok[rng.integers(len(ok))]
            shots.append((f"habitat_{hn}", float(cx[k]), float(cy[k])))
    shots = shots[: n_obj + a.shots]
    cams = []
    for name, x, y in shots:
        zc, zg = cam_z(x, y)
        z_cam, zg = float(zc[0]), float(zg[0])
        cams.append((name, auv_rig.down_camera(f"cam_{name}", (x, y, z_cam)), z_cam - zg))
    ov = bpy.data.objects.new("cam_overview", bpy.data.cameras.new("cam_overview"))
    ov.data.lens = 24
    bpy.context.scene.collection.objects.link(ov)
    zc = float(np.median(dem.a))
    ov.location = (-half_sv * 1.1, -half_sv * 1.1, zc + 18)
    ov.rotation_euler = (Vector((0, 0, zc)) - ov.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.preferences.filepaths.save_version = 0      # no master.blend1 backup (4 GB each)
    n_packed = pack_external_images()                       # master.blend is a single self-contained file
    bpy.ops.wm.save_as_mainfile(filepath=str((a.out / "master.blend").resolve()))
    mem(f"saved ({n_packed} images packed)")
    report["seconds_build"] = round(time.time() - t0, 1)
    report["seconds_terrain_setup"] = round(t_ter, 1)
    print(f"scene built in {report['seconds_build']} s", flush=True)
    if not a.no_render:
        sc = bpy.context.scene
        sc.render.resolution_x, sc.render.resolution_y = W0 * SCALE, H0 * SCALE
        shots_out = []
        for name, cam, alt in cams:
            t1 = time.time()
            ev = render_frame(cam, a.out / f"{name}.jpg", cal)
            shots_out.append(dict(name=name, x=cam.location.x, y=cam.location.y, z=cam.location.z,
                                  altitude_m=round(alt, 2), auto_exposure_gain=round(ev, 2),
                                  seconds=round(time.time() - t1, 1)))
            print(f"rendered {name} ({time.time() - t1:.0f} s)", flush=True)
        sc.render.resolution_x, sc.render.resolution_y = 1600, 900
        t1 = time.time()
        bpy.data.objects["water"].hide_render = True
        render_overview(ov, a.out / "overview.jpg")
        bpy.data.objects["water"].hide_render = False
        shots_out.append(dict(name="overview", seconds=round(time.time() - t1, 1)))
        report["shots"] = shots_out
    t1 = time.time()
    render_heightmaps(a.out, size_m)
    export_bathymetry(a.out, a.template)
    report["bathymetry"] = dict(
        seconds=round(time.time() - t1, 1),
        files=dict(dem_final="rock + sediment (0.1 m)", dem_objects="+ discrete instances (0.1 m)",
                   dem_full="+ all dressing incl. kelp canopy (0.1 m)", dem_full_0p5m="dem_full block mean, 0.5 m",
                   covariates_final="habitat covariates on dem_final"),
        note="habitat map / p_habitat were generated from the bare-rock terrain (terrain/dem.npy)")
    report["seconds_total"] = round(time.time() - t0, 1)
    (a.out / "build_report.yaml").write_text(yaml.safe_dump(json.loads(json.dumps(report, default=float)), sort_keys=False))
    print(f"done in {report['seconds_total']} s", flush=True)


if __name__ == "__main__":
    main()
