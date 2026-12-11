"""AUV camera rig for Blender/Cycles: onboard spot lights, water column with absorption + scattering, fixed camera
white balance / exposure. Used by seabed_scenes/ig_scene.py.

Lights follow infinigenBenthic (Doig et al., github.com/hdoi5324/infinigenBenthic, BSD-3,
infinigen/core/placement/camera.py configure_camera_lights + configs_nature/benthic/auv_camera.gin): two spot
lights fore and aft of the camera at +-1.2 m, tilted 10 deg towards the camera axis, spot_size 2.6 rad, blend 0.2,
250 W each. Their water uses VolumeScatter with the Fournier-Forand phase (Blender >= 4.3); Infinigen's bpy here is
4.2, so the scatter uses Henyey-Greenstein with forward anisotropy instead.

Camera post-processing is FIXED for a survey (like a real camera with manual exposure and white balance):
per-channel gains from a calibration render of an 18 % grey card at the survey altitude with the same rig and water
(`calibrate`, cached in assets/calibration/). Light fall-off, range-dependent colour and vignetting then stay in
the images, as in real AUV imagery.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import bpy
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CAL_DIR = ROOT / "assets/calibration"

# Coastal fjord water: absorption 1/m (R, G, B) and weak forward scattering.
WATER = dict(absorb=(0.45, 0.10, 0.15), scatter_density=0.008, scatter_albedo=(0.75, 0.95, 0.95), anisotropy=0.75)
LIGHTS = dict(energy_w=250.0, offset_m=1.2, angle_deg=10.0, spot_size_rad=2.6, blend=0.2)
SUN = dict(energy=4.0, elevation_deg=60.0, azimuth_deg=60.0)     # daylight entering at the surface (z = 0)
CAMERA = dict(fx_px=464.713, width=640, height=480)               # pinhole (rendered at 2x by callers)


def hfov(cam=CAMERA):
    return 2 * math.atan(cam["width"] / 2 / cam["fx_px"])


# ------------------------------------------------------------------------------------------------ water + daylight
def water_material(water=WATER):
    m = bpy.data.materials.new("water")
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    ab = nt.nodes.new("ShaderNodeVolumeAbsorption")
    ab.inputs["Color"].default_value = (*(1 - np.array(water["absorb"])), 1)   # sigma_a = density * (1 - color)
    ab.inputs["Density"].default_value = 1.0
    sc = nt.nodes.new("ShaderNodeVolumeScatter")
    sc.inputs["Color"].default_value = (*water["scatter_albedo"], 1)
    sc.inputs["Density"].default_value = water["scatter_density"]
    sc.inputs["Anisotropy"].default_value = water["anisotropy"]
    if hasattr(sc, "phase"):                                     # Blender >= 4.3
        sc.phase = "FOURNIER_FORAND"
    add = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(ab.outputs[0], add.inputs[0])
    nt.links.new(sc.outputs[0], add.inputs[1])
    nt.links.new(add.outputs[0], out.inputs["Volume"])
    return m


def water_box(half_xy, z_bottom, z_top=0.0, water=WATER):
    """Water from below the seabed up to the surface (z_top = 0); wide so no light enters through the sides."""
    depth = z_top - z_bottom
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, z_bottom + depth / 2))
    box = bpy.context.active_object
    box.name = "water"
    box.scale = (2 * half_xy, 2 * half_xy, depth)
    box.data.materials.append(water_material(water))
    return box


def daylight(sun=SUN, world_strength=0.3):
    sc = bpy.context.scene
    w = bpy.data.worlds.new("sky")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = world_strength
    sc.world = w
    s = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    s.data.energy = sun["energy"]
    s.data.angle = math.radians(2)
    s.rotation_euler = (math.radians(90 - sun["elevation_deg"]), 0, math.radians(sun["azimuth_deg"]))
    sc.collection.objects.link(s)
    return s


# ------------------------------------------------------------------------------------------------ camera + lights
def down_camera(name, loc, yaw=0.0, cam=CAMERA):
    c = bpy.data.cameras.new(name)
    c.sensor_fit = "HORIZONTAL"
    c.angle = hfov(cam)
    c.clip_start, c.clip_end = 0.05, 300
    ob = bpy.data.objects.new(name, c)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = loc
    ob.rotation_euler = (0, 0, yaw)                     # looks down -z, image x = world x at yaw 0
    add_lights(ob)
    return ob


def add_lights(cam_ob, lights=LIGHTS):
    """Fore and aft spots (camera-frame +-y), each tilted towards the camera axis (as infinigenBenthic's configure_camera_lights)."""
    out = []
    for j, sign in enumerate((+1, -1)):
        L = bpy.data.lights.new(f"{cam_ob.name}_spot{j}", "SPOT")
        L.energy = lights["energy_w"]
        L.spot_size = lights["spot_size_rad"]
        L.spot_blend = lights["blend"]
        L.shadow_soft_size = 0.05
        ob = bpy.data.objects.new(L.name, L)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = cam_ob
        ob.location = (0, sign * lights["offset_m"], 0)
        ob.rotation_euler = (-sign * math.radians(lights["angle_deg"]), 0, 0)   # +y light points towards -y
        out.append(ob)
    return out


# ------------------------------------------------------------------------------------------------ fixed camera post
def _key(alt_m, depth_m):
    s = json.dumps(dict(water=WATER, lights=LIGHTS, sun=SUN, cam=CAMERA, alt=round(alt_m, 2), depth=round(depth_m, 1)),
                   sort_keys=True)
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def calibrate(alt_m=2.0, depth_m=20.0, samples=64):
    """Per-channel gains mapping an 18 % grey card at alt_m (seabed depth depth_m) to 0.18. Cached.
    Renders in a fresh empty scene; call BEFORE building a scene (it resets the file)."""
    CAL_DIR.mkdir(parents=True, exist_ok=True)
    f = CAL_DIR / f"auv_rig_{_key(alt_m, depth_m)}.yaml"
    if f.exists():
        return yaml.safe_load(f.read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    setup_cycles(samples)
    sc.render.resolution_x, sc.render.resolution_y = 320, 240
    bpy.ops.mesh.primitive_plane_add(size=40, location=(0, 0, -depth_m))
    card = bpy.context.active_object
    m = bpy.data.materials.new("grey18")
    m.use_nodes = True
    bs = m.node_tree.nodes["Principled BSDF"]
    bs.inputs["Base Color"].default_value = (0.18, 0.18, 0.18, 1)
    bs.inputs["Roughness"].default_value = 1.0
    card.data.materials.append(m)
    water_box(200, -depth_m - 2, 0.0)
    daylight()
    sc.camera = down_camera("cal", (0, 0, -depth_m + alt_m))
    a = render_linear(Path(CAL_DIR) / "_cal.exr")
    h, w = a.shape[:2]
    centre = a[h // 2 - h // 10: h // 2 + h // 10, w // 2 - w // 10: w // 2 + w // 10].reshape(-1, 3).mean(0)
    gains = (0.18 / np.maximum(centre, 1e-8)).tolist()
    cal = dict(gains_rgb=gains, card_centre_linear=centre.tolist(), alt_m=alt_m, depth_m=depth_m,
               water=WATER, lights=LIGHTS, sun=SUN, camera=CAMERA,
               note="fixed survey white balance + exposure: an 18% grey card at alt_m renders 0.18 grey")
    f.write_text(yaml.safe_dump(cal, sort_keys=False))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return cal


def setup_cycles(samples):
    """Cycles on the GPU (OptiX, else CUDA); on the CPU if there is no NVIDIA GPU."""
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    sc.cycles.device = "CPU"
    for device in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = device
        except TypeError:
            continue
        prefs.get_devices()
        if any(d.type == device for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == device
            sc.cycles.device = "GPU"
            break
    else:
        print("note: no NVIDIA GPU found, rendering on the CPU (slow)", flush=True)
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.volume_bounces = 1
    sc.view_settings.view_transform = "Standard"
    sc.render.image_settings.file_format = "OPEN_EXR"
    sc.render.image_settings.color_depth = "32"


def render_linear(exr: Path):
    sc = bpy.context.scene
    sc.render.filepath = str(exr)
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(str(exr))
    w, h = img.size
    a = np.array(img.pixels[:], np.float32).reshape(h, w, 4)[::-1, :, :3]
    bpy.data.images.remove(img)
    return a


def develop(a, cal):
    """Fixed gains, clip, sRGB -> uint8."""
    a = np.clip(a * np.array(cal["gains_rgb"], np.float32), 0, 1)
    a = np.where(a <= 0.0031308, 12.92 * a, 1.055 * np.power(a, 1 / 2.4) - 0.055)
    return (a * 255 + 0.5).astype(np.uint8)
