"""Download and build every asset the scenes use (once per machine), then check them against the lock files.

    .venv/bin/python tools/setup_assets.py                 everything; safe to stop and run again
    .venv/bin/python tools/setup_assets.py --check         only check what is there
    .venv/bin/python tools/setup_assets.py --only crab     (re)build one or more items

1. Poly Haven files (textures and models): the exact files listed in assets/polyhaven.lock.yaml, checked by SHA-256.
2. Infinigen assets: generated locally with fixed seeds, as listed in assets/catalogue.yaml, into assets/ig_library/.
   Their size and triangle count are compared with assets/ig_library.lock.yaml. The few that cannot be generated
   identically are copied from assets/prebuilt/.
"""
from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, JobFailed, run_blender, step  # noqa: E402

ASSETS = ROOT / "assets"
SRC = ASSETS / "sources"
LIB = ASSETS / "ig_library"
PREBUILT = ASSETS / "prebuilt"
LOGS = ROOT / "logs/assets"
UA = {"User-Agent": "seabed-scenes-asset-fetch/1.0"}


def load(p):
    return yaml.safe_load(p.read_text())


# ------------------------------------------------------------------------------------------- Poly Haven
def sha256(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def polyhaven(lock, check_only):
    """Returns a list of problems."""
    bad, n_new, n = [], 0, 0
    for kind, sub in (("textures", "polyhaven_tex"), ("models", "polyhaven")):
        for aid, rec in lock[kind].items():
            d = SRC / sub / aid
            for rel, f in rec["files"].items():
                p = d / rel
                n += 1
                if p.exists() and sha256(p) == f["sha256"]:
                    continue
                if check_only:
                    bad.append(f"{aid}/{rel}: {'differs from the lock file' if p.exists() else 'missing'}")
                    continue
                print(f"  downloading {aid}/{rel} ({f['size'] / 1e6:.1f} MB)", flush=True)
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_name(p.name + ".part")
                try:
                    with urllib.request.urlopen(urllib.request.Request(f["url"], headers=UA), timeout=300) as r:
                        tmp.write_bytes(r.read())
                except OSError as e:
                    bad.append(f"{aid}/{rel}: download failed ({e})")
                    continue
                if sha256(tmp) != f["sha256"]:
                    bad.append(f"{aid}/{rel}: Poly Haven now serves a different file (kept as {tmp.name})")
                    continue
                tmp.replace(p)
                n_new += 1
            if not check_only:
                d.mkdir(parents=True, exist_ok=True)
                (d / "source.yaml").write_text(yaml.safe_dump(rec["info"], sort_keys=False))
    print(f"Poly Haven: {n - len(bad)} of {n} files OK ({n_new} downloaded)", flush=True)
    return bad


# ------------------------------------------------------------------------------------------- Infinigen
def seeds_of(it, n):
    if it["kind"] == "polyhaven":
        return [0]
    return it.get("seeds") or list(range(n))


def build_variant(it, k, seed):
    """Build assets/ig_library/<id>/v<k>.blend; returns its provenance."""
    if it["kind"] == "prebuilt":
        (LIB / it["id"]).mkdir(parents=True, exist_ok=True)
        shutil.copy(PREBUILT / it["id"] / f"v{k}.blend", LIB / it["id"] / f"v{k}.blend")
        return dict(source=it["source"], license=it["license"])
    src = None
    if it["kind"] == "preset":                          # first the generator with our parameters ...
        work = SRC / "infinigen" / it["tool"].removesuffix(".py").removeprefix("infinigen_")
        src = work / f"{it['preset']}_s{seed:03d}/scene.blend"
        if not src.exists():
            run_blender(ROOT / "tools" / it["tool"], [work, "--preset", it["preset"], "--n", 1, "--seed", seed],
                        LOGS / f"{it['id']}_v{k}_preset.log", timeout=1800)
    job = dict(item=it, seed=seed, src=str(src) if src else None, out=str(LIB / it["id"] / f"v{k}.blend"))
    out = run_blender(ROOT / "tools/asset_builder.py", [json.dumps(job)], LOGS / f"{it['id']}_v{k}.log", timeout=1800)
    prov = next((json.loads(ln[5:]) for ln in out.splitlines() if ln.startswith("PROV ")), None)
    if prov is None:
        raise JobFailed(f"no result in the log ({LOGS / (it['id'] + f'_v{k}.log')})")
    return prov


def infinigen_assets(cat, only, rebuild):
    bad = []
    items = [i for i in cat["items"] if not only or i["id"] in only]
    for it in items:
        mf = LIB / it["id"] / "meta.yaml"
        done = {} if rebuild or not mf.exists() else {v["variant"]: v for v in load(mf)["variants"]}
        for k, seed in enumerate(seeds_of(it, cat["variants"])):
            blend = LIB / it["id"] / f"v{k}.blend"
            if k in done and blend.exists():
                continue
            try:
                with step(f"  {it['id']} {k + 1}/{len(seeds_of(it, cat['variants']))}"):
                    done[k] = dict(variant=k, file=blend.name, **build_variant(it, k, seed))
            except JobFailed as e:
                bad.append(f"{it['id']} v{k}: {e}")
                continue
            mf.write_text(yaml.safe_dump(dict(id=it["id"], kind=it["kind"], variants=[done[i] for i in sorted(done)]),
                                         sort_keys=False))
    return bad


def check_library(cat, lock, only):
    """(missing, different): variants that are not there, and variants unlike the lock file's."""
    missing, different, n = [], [], 0
    for it in cat["items"]:
        if only and it["id"] not in only:
            continue
        mf = LIB / it["id"] / "meta.yaml"
        have = {v["variant"]: v for v in load(mf)["variants"]} if mf.exists() else {}
        for k in range(len(seeds_of(it, cat["variants"]))):
            n += 1
            v = have.get(k)
            if v is None or not (LIB / it["id"] / f"v{k}.blend").exists():
                missing.append(f"{it['id']} v{k}")
                continue
            if it["kind"] == "prebuilt":
                if not filecmp.cmp(LIB / it["id"] / f"v{k}.blend", PREBUILT / it["id"] / f"v{k}.blend", shallow=False):
                    different.append(f"{it['id']} v{k}: not the file in assets/prebuilt (fix: --only {it['id']})")
                continue
            ref = (lock.get(it["id"]) or {}).get(k)
            if ref is None:
                continue                                # an item added after the lock file was written
            dt = abs(v["tris"] - ref["tris"]) / max(ref["tris"], 1)
            same_size = all(abs(x - y) <= max(0.0015, 0.01 * y) for x, y in zip(v["bbox_m"], ref["bbox_m"]))
            if dt > 0.01 or not same_size:
                different.append(f"{it['id']} v{k}: {v['bbox_m']} m, {v['tris']} triangles; "
                                 f"expected {ref['bbox_m']} m, {ref['tris']}")
    print(f"Infinigen assets: {n - len(missing) - len(different)} of {n} variants OK", flush=True)
    return missing, different


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only check; download and build nothing")
    ap.add_argument("--only", nargs="+", default=None, metavar="ITEM", help="rebuild only these items")
    a = ap.parse_args()
    cat = load(ASSETS / "catalogue.yaml")
    if unknown := set(a.only or []) - {i["id"] for i in cat["items"]}:
        sys.exit(f"not in assets/catalogue.yaml: {sorted(unknown)}")
    problems = polyhaven(load(ASSETS / "polyhaven.lock.yaml"), a.check)
    if not a.check:
        print("Infinigen assets (already built ones are skipped):", flush=True)
        problems += infinigen_assets(cat, a.only, bool(a.only))
    missing, different = check_library(cat, load(ASSETS / "ig_library.lock.yaml"), a.only)
    if different:
        print("\nThese assets differ from the reference library (another Infinigen version?). Scenes will still build,"
              "\nbut will not look exactly the same:\n  " + "\n  ".join(different))
    problems += [f"missing: {m}" for m in missing]
    if problems:
        sys.exit("\nNot complete:\n  " + "\n  ".join(problems) + "\nRun tools/setup_assets.py again to retry.")
    print("\nAll assets are ready." if not different else "")


if __name__ == "__main__":
    main()
