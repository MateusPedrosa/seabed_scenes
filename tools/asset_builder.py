"""Build one asset variant with Blender (run by tools/setup_assets.py, with Infinigen's Python).

The asset becomes one mesh with its materials: z up, base at z = 0, centred in x / y, scaled to its real size,
saved as a .blend file. Prints a line "PROV {...}" with its size, triangle count, source and licence.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import traceback
from pathlib import Path

import bpy  # noqa: I001
import numpy as np
import yaml
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
POLYHAVEN = ROOT / "assets/sources/polyhaven"
sys.path.insert(0, str(ROOT))


def _join(parts):
    """Drop every object except `parts` and join those into one object called 'high'."""
    for o in list(bpy.data.objects):
        if o not in parts:
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    high = bpy.context.view_layer.objects.active
    high.name = "high"
    return high


def load_source(src: Path):
    """Open an Infinigen .blend (the '*spawn_asset*' object) or a .gltf as one mesh, modifiers applied."""
    if src.suffix == ".blend":
        bpy.ops.wm.open_mainfile(filepath=str(src))
        cands = [o for o in bpy.data.objects if o.type == "MESH" and "spawn_asset" in o.name]
        if not cands:
            cands = [o for o in bpy.data.objects if o.type == "MESH" and o.name not in ("Grid",)]
    else:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(src))
        cands = [o for o in bpy.data.objects if o.type == "MESH"]
    dg = bpy.context.evaluated_depsgraph_get()
    parts = []
    for o in cands:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        me.transform(o.matrix_world)
        ob = bpy.data.objects.new(o.name + "_real", me)
        bpy.context.scene.collection.objects.link(ob)
        parts.append(ob)
    return _join(parts)


def realise_scene_meshes():
    """Every visible mesh of the current scene as one mesh, modifiers applied."""
    dg = bpy.context.evaluated_depsgraph_get()
    parts = []
    for o in [o for o in bpy.data.objects if o.type in ("MESH", "CURVE") and not o.hide_render and o.visible_get()]:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True, depsgraph=dg)
        if len(me.polygons) == 0:
            continue
        me.transform(o.matrix_world)
        ob = bpy.data.objects.new(o.name + "_real", me)
        bpy.context.scene.collection.objects.link(ob)
        parts.append(ob)
    return _join(parts)


def normalise(high, size_m):
    """Scale so the largest horizontal extent is size_m (None: keep), base at z = 0, centred in x / y."""
    V = np.array([v.co[:] for v in high.data.vertices])
    lo, hi = V.min(0), V.max(0)
    s = 1.0 if not size_m else size_m / max(hi[0] - lo[0], hi[1] - lo[1])
    c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    high.data.transform(Matrix.Diagonal((s, s, s, 1.0)) @ Matrix.Translation(Vector(-c)))
    high.data.update()
    return s


def init_infinigen():
    from infinigen.core import init
    init.apply_gin_configs(["infinigen_examples/configs_indoor", "infinigen_examples/configs_nature"],
                           configs=[], overrides=[], skip_unknown=True)
    init.configure_blender()


def spawn(it, seed):
    """Generate an asset with an Infinigen factory."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    init_infinigen()
    if "crustacean" in it["factory"]:
        # Infinigen's postprocess_inputs can return parts (eyes, fins) that it already removed from the scene;
        # assign_material then cannot select them. Keep only the parts still in the scene.
        from infinigen.assets.objects.creatures import crustacean as _cr
        from infinigen.assets.objects.creatures.util import joining
        _orig = joining.postprocess_inputs

        def _in_scene(root):
            body, extras = _orig(root)
            names = set(bpy.context.scene.objects.keys())
            return [o for o in body if o.name in names], [o for o in extras if o.name in names]
        joining.postprocess_inputs = _in_scene
        _cr.joining.postprocess_inputs = _in_scene
    mod, cls = it["factory"].rsplit(".", 1)
    fac = getattr(importlib.import_module(mod), cls)(seed)
    obj = fac.spawn_asset(seed)
    try:
        fac.finalize_assets([obj])
    except Exception:                                   # some factories expect a single object
        fac.finalize_assets(obj)
    return realise_scene_meshes()


def build_item(it, seed, src=None):
    """Return (object, provenance). `src`: the .blend made by a preset tool."""
    if it["kind"] == "preset":
        high = load_source(Path(src))
        prov = dict(source=it["source"], license=it["license"], seed=seed)
    elif it["kind"] == "polyhaven":
        d = POLYHAVEN / it["src"]
        high = load_source(next(d.glob("*.gltf")))
        meta = yaml.safe_load((d / "source.yaml").read_text())
        prov = dict(source=meta["source"], license=meta["license"], authors=meta.get("authors"))
    elif it["kind"] == "factory":
        high = spawn(it, seed)
        prov = dict(source=it["source"], license=it["license"], factory=it["factory"], seed=seed)
    else:
        raise ValueError(it["kind"])
    scale = normalise(high, it.get("size_m"))
    if it.get("height_m"):
        k = it["height_m"] / max(v.co.z for v in high.data.vertices)
        high.data.transform(Matrix.Diagonal((k, k, k, 1.0)))
        high.data.update()
        scale *= k
    V = np.array([v.co[:] for v in high.data.vertices])
    prov.update(bbox_m=[round(float(x), 3) for x in V.max(0) - V.min(0)], scale_applied=round(float(scale), 5),
                tris=int(sum(len(p.vertices) - 2 for p in high.data.polygons)))
    return high, prov


def main():
    job = json.loads(sys.argv[1])                       # {item, seed, src, out}
    out = Path(job["out"])
    high, prov = build_item(job["item"], job["seed"], job.get("src"))
    for o in list(bpy.data.objects):
        if o is not high:
            bpy.data.objects.remove(o, do_unlink=True)
    high.name = f"{job['item']['id']}_{out.stem}"
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(out))
    print("PROV " + json.dumps(prov), flush=True)


if __name__ == "__main__":
    rc = 0
    try:
        main()
    except Exception:
        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)                                        # skip Blender's teardown: it can crash after Infinigen imports
