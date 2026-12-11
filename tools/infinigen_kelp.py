"""Generate kelp variants with Infinigen's KelpMonocotFactory, following the parameter changes of
infinigenBenthic (Frontiers in Marine Science 2025, doi:10.3389/fmars.2025.1581778,
github.com/hdoi5324/infinigenBenthic: stem_offset 10 -> U(0.3, 0.6), leaf count 512 -> U(200, 400)),
with stem lengths for a North Atlantic kelp canopy and the leaf streaming direction fixed to +x, so the scene can
align a whole forest with one current direction.

Run by tools/setup_assets.py (with Infinigen's Python, from Infinigen's folder).
Writes OUT_DIR/<preset>_s<seed>/scene.blend (+ params.yaml).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import bpy
import numpy as np
import yaml

from infinigen.assets.objects.monocot import KelpMonocotFactory
from infinigen.core import init
from infinigen.core.util.math import FixedSeed

PRESETS = {
    # stem length (Infinigen units ~ m) and leaf count; canopy plants ~1-2 m, juveniles/understorey small
    "canopy": dict(stem=(0.9, 1.6), count=(200, 400)),
    "juvenile": dict(stem=(0.1, 0.3), count=(40, 100)),
    "benthic_paper": dict(stem=(0.3, 0.6), count=(200, 400)),   # exactly the published values
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preset", choices=list(PRESETS), default="canopy")
    a = ap.parse_args()
    init.apply_gin_configs(["infinigen_examples/configs_indoor", "infinigen_examples/configs_nature"],
                           configs=[], overrides=[], skip_unknown=True)
    init.configure_blender()
    p = PRESETS[a.preset]
    for i in range(a.n):
        seed = a.seed + i
        bpy.ops.wm.read_factory_settings(use_empty=True)
        fac = KelpMonocotFactory(seed)
        with FixedSeed(seed + 7919):
            fac.stem_offset = float(np.random.uniform(*p["stem"]))
            fac.count = int(np.random.uniform(*p["count"]))
            fac.align_direction = (1.0, 0.0, float(np.random.uniform(-0.2, 0.2)))   # stream towards +x
        asset = fac.spawn_asset(seed)
        fac.finalize_assets(asset)
        asset.name = f"KelpMonocotFactory({seed}).spawn_asset({seed})"
        d = a.out / f"{a.preset}_s{seed:03d}"
        d.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str((d / "scene.blend").resolve()))
        info = dict(factory="infinigen KelpMonocotFactory", seed=seed, preset=a.preset,
                    stem_offset=fac.stem_offset, count=fac.count, align_direction=list(fac.align_direction),
                    dims=[round(x, 3) for x in asset.dimensions])
        (d / "params.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
        print(info, flush=True)


if __name__ == "__main__":
    main()
