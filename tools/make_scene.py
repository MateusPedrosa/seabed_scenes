"""Make random scenes: one command from a seed to a finished Blender scene.

    .venv/bin/python tools/make_scene.py                       one scene with a random seed
    .venv/bin/python tools/make_scene.py --seed 7              scene number 7 (the same every time)
    .venv/bin/python tools/make_scene.py --seed 7 8 9          several scenes
    .venv/bin/python tools/make_scene.py --count 5             five scenes with random seeds

Add --trajectory for a survey path. Everything goes to scenes/s<seed>/.
Run the same command again to continue an interrupted scene: finished steps are skipped (--force redoes them).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, JobFailed, default_mem, run_blender, run_python, step  # noqa: E402

PKG = ROOT / "seabed_scenes"


def check_assets(spec):
    """Stop early if the asset setup is not finished."""
    items = {i for d in spec.get("dressing", {}).values() for i in d["items"]}
    items |= set(((spec.get("contact_zone") or {}).get("debris") or {}).get("items", {}))
    items |= {o["asset"] for o in spec.get("objects", {}).values()} | {an["object"] for an in spec.get("anomalies", [])}
    missing = sorted(i for i in items if not list((ROOT / "assets/ig_library" / i).glob("v*.blend")))
    sed = {s["id"]: s for s in yaml.safe_load((ROOT / spec["sediment_layer"]["pool_source"]).read_text())["sediments"]}
    pool = {i for p in spec["sediment_layer"]["pool"].values() for i in p}
    missing += sorted(i for i in pool if not (ROOT / "assets/sources/polyhaven_tex" / sed[i]["tex"] / "source.yaml").exists())
    if missing:
        sys.exit(f"Missing assets: {', '.join(missing)}\nRun first: .venv/bin/python tools/setup_assets.py")


def make(seed, a, spec):
    sid = f"s{seed:03d}"
    S = a.out / sid
    terrain = S / "terrain"
    layers = S / "layers" / f"{spec['template']}_{sid}_{a.strength}"
    master = S / f"master_{a.strength}"
    log = S / "logs"
    print(f"\nScene {sid} (habitat rule: {a.strength}) -> {S}", flush=True)
    jobs = []           # (label, file that marks the step as finished, function)

    t = spec["terrain"]
    jobs.append(("1. Terrain", terrain / "dem.yaml", lambda: run_blender(
        PKG / "ig_terrain.py", ["--seed", seed, "--out", terrain, "--size_m", spec["grid"]["size_m"],
                                "--res_m", spec["grid"]["res_m"], "--ground_m", t["ground_m"],
                                "--mountain_m", *t["mountain_m"], "--device", a.device],
        log / "terrain.log", a.mem, 4 * 3600)))
    jobs.append(("2. Habitat map and objects", layers / "quicklook.png", lambda: run_python(
        ["-m", "seabed_scenes.generate", a.template, "--seed", seed, "--strength", a.strength,
         "--dem", terrain / "dem.npy", "--out", S / "layers"], log / f"layers_{a.strength}.log")))
    jobs.append(("3. Blender scene" + ("" if a.no_render else " and test images"), master / "build_report.yaml",
                 lambda: run_blender(
        PKG / "ig_scene.py", ["--terrain", terrain, "--layers", layers, "--template", a.template, "--out", master,
                              "--samples", a.samples, *(["--no_render"] if a.no_render else [])],
        log / f"master_{a.strength}.log", a.mem, 4 * 3600)))
    if a.trajectory:
        jobs.append(("4. Survey trajectory", master / "trajectory/trajectory.yaml", lambda: run_python(
            ["tools/make_trajectory.py", "--build", master, "--layers", layers, "--template", a.template,
             "--config", a.trajectory], log / f"trajectory_{a.strength}.log")))

    redo = a.force
    for label, marker, fn in jobs:
        # the trajectory takes seconds and its settings file may have changed: always redo it
        if marker.exists() and not redo and not label.startswith("4."):
            print(f"  {label}: already done")
            continue
        redo = True                                     # a redone step invalidates the ones after it
        if marker.exists():
            marker.unlink()
        with step(f"  {label}"):
            fn()
        if not marker.exists():
            raise JobFailed(f"finished without writing {marker}; see {log}")
        if label.startswith("2."):
            for w in yaml.safe_load((layers / "scene_resolved.yaml").read_text())["summary"]["warnings"]:
                print(f"     note: {w}")
        if label.startswith("3.") and not (master / "bathymetry.yaml").exists():
            print(f"     note: the bathymetry files were not written; see {log}")
    print(f"  Scene file: {master / 'master.blend'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, nargs="+", default=None, help="scene seed(s); left out: random")
    ap.add_argument("--count", type=int, default=1, help="how many random scenes (without --seed)")
    ap.add_argument("--strength", choices=["strong", "weak", "none"], default="strong",
                    help="how strongly habitats follow the terrain")
    ap.add_argument("--trajectory", type=Path, nargs="?", const=ROOT / "templates/trajectory.yaml", metavar="FILE",
                    help="also plan a survey trajectory, with the settings in FILE (default templates/trajectory.yaml)")
    ap.add_argument("--no_render", action="store_true", help="skip the test images")
    ap.add_argument("--samples", type=int, default=128, help="render quality of the test images")
    ap.add_argument("--template", type=Path, default=ROOT / "templates/e1_ig.yaml")
    ap.add_argument("--out", type=Path, default=ROOT / "scenes", help="folder for the scenes")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="where terrain is computed")
    ap.add_argument("--mem", default=default_mem(), help="RAM limit per step (default %(default)s)")
    ap.add_argument("--force", action="store_true", help="redo finished steps")
    a = ap.parse_args()
    a.out, a.template = a.out.resolve(), a.template.resolve()
    if a.trajectory:
        a.trajectory = a.trajectory.resolve()
        if not a.trajectory.exists():
            sys.exit(f"Trajectory settings not found: {a.trajectory}")
    spec = yaml.safe_load(a.template.read_text())
    check_assets(spec)
    if a.seed is None:
        a.seed = random.sample(range(1, 100000), a.count)
    failed = []
    for seed in a.seed:
        try:
            make(seed, a, spec)
        except JobFailed as e:
            print(f"  {e}", flush=True)
            failed.append(seed)
    if failed:
        sys.exit(f"\nNot finished: seed {', '.join(map(str, failed))}")


if __name__ == "__main__":
    main()
