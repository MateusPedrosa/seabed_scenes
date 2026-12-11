"""Generate sea-urchin variants with Infinigen's UrchinFactory, re-parameterised per species.

Stock Infinigen draws spine length = log_uniform(1.0, 5.0) x body radius and hue in [0.75, 1.15) (red to
purple): a long-spined, Diadema/Centrostephanus-like urchin. Only two things are changed per preset:
the spine-length range (by intercepting that one log_uniform call in geo_extrude) and the hue range of
the three materials (spines, girdle, base). Geometry construction, shading and variation are Infinigen's.

Presets (morphology from standard NE-Atlantic / Indo-Pacific field guides):
- droebachiensis: Strongylocentrotus droebachiensis, green sea urchin, dominant in North Atlantic urchin
  barrens. Test 4-8 cm, short dense spines (~0.4-0.6 x test radius), olive-green to brown.
- echinus: Echinus esculentus, edible sea urchin, NE Atlantic. Larger test (10-15 cm), short spines
  (~0.25-0.45 x radius), pinkish-red to purple.
- diadema: stock Infinigen values (long spines); for tropical scenes.

Run by tools/setup_assets.py (with Infinigen's Python, from Infinigen's folder).
Writes OUT_DIR/<preset>_s<seed>/scene.blend (+ params.yaml).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import bpy
import numpy as np
import yaml

import infinigen.assets.objects.underwater.urchin as urchin_mod
from infinigen.assets.objects.underwater.urchin import UrchinFactory
from infinigen.core import init, surface
from infinigen.core.util.math import FixedSeed

PRESETS = {
    "droebachiensis": dict(spine=(0.4, 0.6), hue=(0.12, 0.28), size_m=(0.05, 0.08)),
    "echinus": dict(spine=(0.25, 0.45), hue=(0.93, 1.02), size_m=(0.10, 0.15)),
    "diadema": dict(spine=(1.0, 5.0), hue=(0.75, 1.15), size_m=(0.10, 0.25)),
}
_orig_log_uniform = urchin_mod.log_uniform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--preset", choices=list(PRESETS), default="droebachiensis")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subdiv", type=int, default=4, help="body icosphere subdivisions (stock 4 = ~630 spines, 5 = ~2500)")
    ap.add_argument("--body_v", type=float, default=None,
                    help="override HSV value of test (base) and girdle colours; stock 0.01-0.02 / 0.02-0.1 (near black)")
    ap.add_argument("--spine_transmission", type=float, default=None,
                    help="override spine transmission; stock 0.95-0.99 makes dense spines look like dark glass")
    a = ap.parse_args()
    p = PRESETS[a.preset]
    init.apply_gin_configs(["infinigen_examples/configs_indoor", "infinigen_examples/configs_nature"],
                           configs=[], overrides=[], skip_unknown=True)
    init.configure_blender()

    def log_uniform(lo, hi, *args, **kw):          # only the spine-length draw is re-ranged
        if (lo, hi) == (1.0, 5.0):
            return _orig_log_uniform(*p["spine"], *args, **kw)
        return _orig_log_uniform(lo, hi, *args, **kw)

    urchin_mod.log_uniform = log_uniform
    _orig_ico = urchin_mod.new_icosphere
    urchin_mod.new_icosphere = lambda subdivisions=4, **kw: _orig_ico(subdivisions=a.subdiv, **kw)
    for i in range(a.n):
        seed = a.seed + i
        bpy.ops.wm.read_factory_settings(use_empty=True)
        fac = UrchinFactory(seed)
        with FixedSeed(seed + 104729):
            fac.base_hue = float(np.random.uniform(*p["hue"]) % 1)
            fac.materials = [surface.shaderfunc_to_material(s, fac.base_hue)
                             for s in (fac.shader_spikes, fac.shader_girdle, fac.shader_base)]
        if a.body_v is not None:                     # lighter test/girdle (keeps Infinigen's hue and saturation)
            import colorsys
            for m in fac.materials[1:]:
                for n in m.node_tree.nodes:
                    if n.type == "BSDF_PRINCIPLED":
                        r, g, b, al = n.inputs["Base Color"].default_value
                        h, s_, _ = colorsys.rgb_to_hsv(r, g, b)
                        n.inputs["Base Color"].default_value = (*colorsys.hsv_to_rgb(h, s_, a.body_v), al)
        if a.spine_transmission is not None:
            for n in fac.materials[0].node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    n.inputs["Transmission Weight"].default_value = a.spine_transmission
        asset = fac.spawn_asset(seed)
        fac.finalize_assets(asset)
        asset.name = f"UrchinFactory({seed}).spawn_asset({seed})"
        d = a.out / (f"{a.preset}_s{seed:03d}" + ("" if a.subdiv == 4 else f"_sub{a.subdiv}")
                     + ("" if a.body_v is None else f"_v{a.body_v:g}")
                     + ("" if a.spine_transmission is None else f"_t{a.spine_transmission:g}"))
        d.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str((d / "scene.blend").resolve()))
        info = dict(factory="infinigen UrchinFactory", seed=seed, preset=a.preset, subdiv=a.subdiv, spine_range=list(p["spine"]),
                    base_hue=fac.base_hue, body_v=a.body_v, spine_transmission=a.spine_transmission, nominal_size_m=list(p["size_m"]),
                    polys=len(asset.data.polygons) if asset.type == "MESH" else None)
        (d / "params.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
        print(info, flush=True)


if __name__ == "__main__":
    main()
