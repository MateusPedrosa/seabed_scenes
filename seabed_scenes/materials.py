"""Seabed sediment materials for Blender/Cycles.

PBRTexture: Poly Haven CC0 photoscanned textures (assets/sources/polyhaven_tex/<id>, downloaded by
tools/setup_assets.py) at their true real-world size, object-space box projection, anti-tiling (two samples of the same
texture, rotated/offset, blended by low-frequency noise, plus macro albedo variation), normal map, displacement
(method BOTH: true displacement at vertices + bump). Land textures are dry: `wet` darkens albedo like a wet,
submerged surface (lower albedo, higher saturation, lower roughness).

ComplexSand: port of infinigenBenthic's ComplexSand (Doig et al., github.com/hdoi5324/infinigenBenthic,
infinigen/assets/materials/sandcomplex.py, BSD-3; originally from Infinigen's soil by Zeyu Ma): pebble geometry
(geometry_soil) + speckled shader_rocky_ground. Ported function by function for Infinigen 1.26.

Both expose .apply(obj, selection=None) like Infinigen's terrain materials.
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
TEX = ROOT / "assets/sources/polyhaven_tex"


def _sock(L, v, inp):
    if isinstance(v, (int, float)):
        inp.default_value = v
    else:
        L.new(v, inp)


def blended_material(name, textures, weight_attrs, disp_fade_attr=None, tint_attr=None, tint_strength=0.35):
    """One material mixing several PBRTexture by per-point weight attributes (normalised), with mixed
    displacement (optionally scaled by a 0..1 point attribute, e.g. to fade it out at mesh seams).
    tint_attr: 0..1 point attribute that darkens every texture's albedo by up to tint_strength (contact zone)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    N, L = nt.nodes, nt.links
    N.remove(N["Principled BSDF"])
    out = N["Material Output"]
    tc = N.new("ShaderNodeTexCoord")

    def math(op, a, b):
        x = N.new("ShaderNodeMath")
        x.operation = op
        _sock(L, a, x.inputs[0])
        _sock(L, b, x.inputs[1])
        return x.outputs[0]

    ws = []
    for a in weight_attrs:
        at = N.new("ShaderNodeAttribute")
        at.attribute_name = a
        ws.append(at.outputs["Fac"])
    tot = ws[0]
    for w in ws[1:]:
        tot = math("ADD", tot, w)
    tot = math("MAXIMUM", tot, 1e-4)
    tint = None
    if tint_attr:
        ta = N.new("ShaderNodeAttribute")
        ta.attribute_name = tint_attr
        tint = math("MULTIPLY_ADD", ta.outputs["Fac"], -tint_strength)      # 1 - strength * fac
        tint.node.inputs[2].default_value = 1.0
    shader, acc, height = None, None, 0.0
    for tex, w in zip(textures, ws):
        sh, h = tex.build(nt, tc, tint=tint)
        wn = math("DIVIDE", w, tot)
        if h is not None:
            height = math("ADD", height, math("MULTIPLY", h, wn))
        if shader is None:
            shader, acc = sh, wn
            continue
        acc = math("ADD", acc, wn)                       # running weight; mix fac = w_k / sum_{j<=k} w_j
        mix = N.new("ShaderNodeMixShader")
        L.new(math("DIVIDE", wn, math("MAXIMUM", acc, 1e-4)), mix.inputs[0])
        L.new(shader, mix.inputs[1])
        L.new(sh, mix.inputs[2])
        shader = mix.outputs[0]
    L.new(shader, out.inputs["Surface"])
    if disp_fade_attr:
        at = N.new("ShaderNodeAttribute")
        at.attribute_name = disp_fade_attr
        height = math("MULTIPLY", height, at.outputs["Fac"])
    dn = N.new("ShaderNodeDisplacement")
    dn.inputs["Midlevel"].default_value = 0.0
    dn.inputs["Scale"].default_value = 1.0
    _sock(L, height, dn.inputs["Height"])
    L.new(dn.outputs[0], out.inputs["Displacement"])
    m.displacement_method = "BOTH"
    return m


class PBRTexture:
    def __init__(self, tex_id, disp_m=0.01, wet=0.6, sat=1.15, ripples_m=0.0, ripple_wavelength_m=0.15,
                 macro=0.15, seed=0):
        self.tex_id, self.disp_m, self.wet, self.sat = tex_id, disp_m, wet, sat
        self.ripples_m, self.ripple_wl, self.macro, self.seed = ripples_m, ripple_wavelength_m, macro, seed
        meta = yaml.safe_load((TEX / tex_id / "source.yaml").read_text())
        self.size_m = float(meta["dimensions_mm"][0]) / 1000.0
        self.meta = meta

    def material(self):
        m = bpy.data.materials.new(f"tex_{self.tex_id}")
        m.use_nodes = True
        nt = m.node_tree
        N, L = nt.nodes, nt.links
        N.remove(N["Principled BSDF"])
        out = N["Material Output"]
        sh, h = self.build(nt, N.new("ShaderNodeTexCoord"))
        L.new(sh, out.inputs["Surface"])
        if h is not None:
            dn = N.new("ShaderNodeDisplacement")
            dn.inputs["Midlevel"].default_value = 0.0
            dn.inputs["Scale"].default_value = 1.0
            L.new(h, dn.inputs["Height"])
            L.new(dn.outputs[0], out.inputs["Displacement"])
            m.displacement_method = "BOTH"
        return m

    def build(self, nt, tc, tint=None):
        """Add this texture's nodes to node tree nt (texture coordinates node tc). Returns (BSDF output socket,
        height socket in metres or None). tint: optional float socket multiplying the albedo."""
        d = TEX / self.tex_id
        N, L = nt.nodes, nt.links
        bsdf = N.new("ShaderNodeBsdfPrincipled")
        rng = np.random.default_rng(self.seed)

        def mapping(rot, off):
            mp = N.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (1 / self.size_m,) * 3
            mp.inputs["Rotation"].default_value = (0, 0, rot)
            mp.inputs["Location"].default_value = (*off, 0)
            L.new(tc.outputs["Object"], mp.inputs["Vector"])
            return mp.outputs[0]

        def img(name, vec, noncolor):
            n = N.new("ShaderNodeTexImage")
            n.image = bpy.data.images.load(str(d / name), check_existing=True)
            if noncolor:
                n.image.colorspace_settings.name = "Non-Color"
            n.projection = "BOX"
            n.projection_blend = 0.3
            n.interpolation = "Cubic"
            L.new(vec, n.inputs["Vector"])
            return n.outputs["Color"]

        v1 = mapping(0.0, (0, 0))
        v2 = mapping(float(rng.uniform(0.6, 2.4)), tuple(rng.uniform(0, 1, 2)))
        # blend mask: low-frequency noise (patches ~ 2-3 texture sizes) -> hides the tile period
        nz = N.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 0.4 / self.size_m
        nz.inputs["Detail"].default_value = 2.0
        L.new(tc.outputs["Object"], nz.inputs["Vector"])
        ramp = N.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].position = 0.42
        ramp.color_ramp.elements[1].position = 0.58
        L.new(nz.outputs["Fac"], ramp.inputs["Fac"])
        mask = ramp.outputs["Color"]

        def mixed(name, noncolor, dtype="RGBA"):
            mx = N.new("ShaderNodeMix")
            mx.data_type = dtype
            L.new(mask, mx.inputs[0])
            a, b = img(name, v1, noncolor), img(name, v2, noncolor)
            if dtype == "RGBA":
                L.new(a, mx.inputs[6]); L.new(b, mx.inputs[7])           # noqa: E702
                return mx.outputs[2]
            L.new(a, mx.inputs[2]); L.new(b, mx.inputs[3])               # noqa: E702
            return mx.outputs[0]

        files = self.meta["maps"]
        col = mixed(files["diff"], False)
        # wet / submerged look + macro variation
        hsv = N.new("ShaderNodeHueSaturation")
        hsv.inputs["Saturation"].default_value = self.sat
        hsv.inputs["Value"].default_value = self.wet
        L.new(col, hsv.inputs["Color"])
        mac = N.new("ShaderNodeTexNoise")
        mac.inputs["Scale"].default_value = 0.15
        mac.inputs["Detail"].default_value = 3.0
        L.new(tc.outputs["Object"], mac.inputs["Vector"])
        mr = N.new("ShaderNodeMapRange")
        mr.inputs["To Min"].default_value = 1 - self.macro
        mr.inputs["To Max"].default_value = 1 + self.macro
        L.new(mac.outputs["Fac"], mr.inputs["Value"])
        mul = N.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs[0].default_value = 1.0
        L.new(hsv.outputs[0], mul.inputs[6])
        L.new(mr.outputs[0], mul.inputs[7])
        base = mul.outputs[2]
        if tint is not None:
            tm = N.new("ShaderNodeMix")
            tm.data_type = "RGBA"
            tm.blend_type = "MULTIPLY"
            tm.inputs[0].default_value = 1.0
            L.new(base, tm.inputs[6])
            L.new(tint, tm.inputs[7])
            base = tm.outputs[2]
        L.new(base, bsdf.inputs["Base Color"])
        if "rough" in files:
            r = mixed(files["rough"], True, "FLOAT")
            rr = N.new("ShaderNodeMath")
            rr.operation = "MULTIPLY"
            rr.inputs[1].default_value = 0.85                            # wet surfaces are a bit glossier
            L.new(r, rr.inputs[0])
            L.new(rr.outputs[0], bsdf.inputs["Roughness"])
        if "nor_gl" in files:
            nm = N.new("ShaderNodeNormalMap")
            L.new(mixed(files["nor_gl"], True), nm.inputs["Color"])
            L.new(nm.outputs[0], bsdf.inputs["Normal"])
        # displacement: texture height (0..1 -> +-disp_m/2) + optional ripples
        h = None
        if "disp" in files:
            dsp = mixed(files["disp"], True, "FLOAT")
            h = N.new("ShaderNodeMath")
            h.operation = "MULTIPLY_ADD"
            h.inputs[1].default_value = self.disp_m
            h.inputs[2].default_value = -0.5 * self.disp_m
            L.new(dsp, h.inputs[0])
            h = h.outputs[0]
        if self.ripples_m > 0:
            wv = N.new("ShaderNodeTexWave")
            wv.inputs["Scale"].default_value = 2 * math.pi / (20.0 * self.ripple_wl)   # bands: period = 2pi/(20 scale)
            wv.inputs["Distortion"].default_value = 2.5
            wv.inputs["Detail"].default_value = 1.5
            mp = N.new("ShaderNodeMapping")
            mp.inputs["Rotation"].default_value = (0, 0, float(rng.uniform(0, math.pi)))
            L.new(tc.outputs["Object"], mp.inputs["Vector"])
            L.new(mp.outputs[0], wv.inputs["Vector"])
            rp = N.new("ShaderNodeMath")
            rp.operation = "MULTIPLY_ADD"
            rp.inputs[1].default_value = self.ripples_m
            rp.inputs[2].default_value = -0.5 * self.ripples_m
            L.new(wv.outputs["Fac"], rp.inputs[0])
            if h is None:
                h = rp.outputs[0]
            else:
                ad = N.new("ShaderNodeMath")
                L.new(h, ad.inputs[0])
                L.new(rp.outputs[0], ad.inputs[1])
                h = ad.outputs[0]
        return bsdf.outputs[0], h

    def apply(self, obj, selection=None, **kw):
        obj.data.materials.append(self.material())


# ------------------------------------------------------------------------------------------------ ComplexSand port
def _complexsand_funcs():
    """Import-time-light port of infinigenBenthic sandcomplex.py (BSD-3). Returns (geometry_soil, shader)."""
    from numpy.random import uniform

    from infinigen.core import surface
    from infinigen.core.nodes import node_utils
    from infinigen.core.nodes.node_wrangler import Nodes
    from infinigen.core.util.math import FixedSeed

    @node_utils.to_nodegroup("nodegroup_cs_displacement_to_offset", singleton=False, type="GeometryNodeTree")
    def nodegroup_displacement_to_offset(nw):
        gi = nw.new_node(Nodes.GroupInput, expose_input=[("NodeSocketVector", "Vector", (0.0, 0.0, 0.0)),
                                                          ("NodeSocketFloat", "Magnitude", 1.0)])
        mul = nw.new_node(Nodes.Math, input_kwargs={0: gi.outputs["Vector"], 1: gi.outputs["Magnitude"]},
                          attrs={"operation": "MULTIPLY"})
        mul1 = nw.new_node(Nodes.VectorMath, input_kwargs={0: mul, 1: nw.new_node(Nodes.InputNormal)},
                           attrs={"operation": "MULTIPLY"})
        nw.new_node(Nodes.GroupOutput, input_kwargs={"Vector": mul1.outputs["Vector"]})

    def nodegroup_pebble(nw):
        position = nw.new_node(Nodes.InputPosition)
        w1 = nw.new_node(Nodes.Value)
        w1.outputs[0].default_value = uniform(0.0, 10.0)
        gi = nw.new_node(Nodes.GroupInput, expose_input=[("NodeSocketFloat", "PebbleScale", 5.0),
                                                          ("NodeSocketFloat", "NoiseMag", 0.2)])
        nt = nw.new_node(Nodes.NoiseTexture, input_kwargs={"W": w1, "Scale": gi.outputs["PebbleScale"]},
                         attrs={"noise_dimensions": "4D"})
        mul = nw.new_node(Nodes.VectorMath, input_kwargs={0: nt.outputs["Color"], 1: gi.outputs["NoiseMag"]},
                          attrs={"operation": "MULTIPLY"})
        add = nw.new_node(Nodes.VectorMath, input_kwargs={0: mul.outputs["Vector"], 1: position})
        w2 = nw.new_node(Nodes.Value)
        w2.outputs[0].default_value = uniform(0.0, 10.0)
        vt = nw.new_node(Nodes.VoronoiTexture, input_kwargs={"Vector": add.outputs["Vector"], "W": w2,
                                                             "Scale": gi.outputs["PebbleScale"]},
                         attrs={"voronoi_dimensions": "4D"})
        nw.new_node(Nodes.GroupOutput, input_kwargs={"Distance": vt.outputs["Distance"]})

    @node_utils.to_nodegroup("nodegroup_cs_pebble", singleton=False)
    def nodegroup_pebble_geo(nw):
        nw.force_input_consistency()
        nodegroup_pebble(nw)

    def ramp3(nw, fac, rnd, amount):
        cr = nw.new_node(Nodes.ColorRamp, input_kwargs={"Fac": fac})
        cr.color_ramp.elements[0].position = 0.0
        cr.color_ramp.elements[0].color = (rnd, rnd, rnd, 1.0)
        cr.color_ramp.elements.new(1)
        cr.color_ramp.elements[1].color = (rnd / 2, rnd / 2, rnd / 2, 1.0)
        cr.color_ramp.elements[1].position = amount / 8
        cr.color_ramp.elements[2].position = amount
        cr.color_ramp.elements[2].color = (0.0, 0.0, 0.0, 1.0)
        return cr

    def geometry_soil(nw, selection=None, random_seed=0):
        nw.force_input_consistency()
        with FixedSeed(random_seed):
            s1 = uniform(2.0, 5.0)
            g1 = nw.new_node(nodegroup_pebble_geo().name, input_kwargs={"PebbleScale": s1,
                                                                        "NoiseMag": (1 / s1) * uniform(1.5, 2)})
            c1 = ramp3(nw, g1, uniform(0.5, 1.0), uniform(0.2, 0.5))
            s2 = uniform(5, 9)
            g2 = nw.new_node(nodegroup_pebble_geo().name, input_kwargs={"PebbleScale": s2,
                                                                        "NoiseMag": (1 / s2) * uniform(1.5, 2)})
            c2 = ramp3(nw, g2, uniform(0.3, 0.8), uniform(0.2, 0.5))
            add = nw.new_node(Nodes.Math, input_kwargs={0: c1.outputs["Color"], 1: c2.outputs["Color"]})
            g3 = nw.new_node(nodegroup_pebble_geo().name, input_kwargs={"PebbleScale": uniform(12.0, 18.0),
                                                                        "NoiseMag": uniform(0.05, 0.35)})
            c3 = nw.new_node(Nodes.ColorRamp, input_kwargs={"Fac": g3})
            c3.color_ramp.elements[0].position = 0.0
            c3.color_ramp.elements[0].color = (0.15, 0.15, 0.15, 1.0)
            c3.color_ramp.elements[1].position = 0.9
            c3.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
            add1 = nw.new_node(Nodes.Math, input_kwargs={0: add, 1: c3.outputs["Color"]})
        offset = nw.new_node(nodegroup_displacement_to_offset().name, input_kwargs={"Vector": add1, "Magnitude": 0.1})
        gi = nw.new_node(Nodes.GroupInput)
        if selection is not None:
            offset = nw.multiply(offset, surface.eval_argument(nw, selection))
        sp = nw.new_node(Nodes.SetPosition, input_kwargs={"Geometry": gi, "Offset": offset})
        nw.new_node(Nodes.GroupOutput, input_kwargs={"Geometry": sp})

    def shader_rocky_ground(nw, random_seed=0):
        tc = nw.new_node(Nodes.TextureCoord)
        n2 = nw.new_node(Nodes.NoiseTexture, input_kwargs={"Vector": tc.outputs["Object"], "Scale": 15.0})
        c3 = nw.new_node(Nodes.ColorRamp, input_kwargs={"Fac": n2.outputs["Fac"]})
        c3.color_ramp.interpolation = "EASE"
        c3.color_ramp.elements[0].position = 0.3527
        c3.color_ramp.elements[0].color = [0, 0, 0, 1]
        c3.color_ramp.elements[1].position = 0.5018
        c3.color_ramp.elements[1].color = [1, 1, 1, 1]
        v2 = nw.new_node(Nodes.VoronoiTexture, input_kwargs={"Vector": tc.outputs["Object"], "Scale": 8},
                         attrs={"feature": "F2"})
        n3 = nw.new_node(Nodes.NoiseTexture, input_kwargs={"Vector": v2.outputs["Color"], "Scale": 20, "Roughness": 0.8})
        c4 = nw.new_node(Nodes.ColorRamp, input_kwargs={"Fac": n3.outputs["Fac"]})
        c4.color_ramp.elements.new(0)
        c4.color_ramp.elements.new(0)
        for e, (p, col) in zip(c4.color_ramp.elements, [(0.0, [0, 0, 0, 1]), (0.2437, [0.4380, 0.0120, 0.2609, 1]),
                                                        (0.5273, [0.0090, 0.0550, 0.0163, 1]),
                                                        (0.7527, [0.0532, 0.0034, 0.0393, 1])]):
            e.position, e.color = p, col
        n4 = nw.new_node(Nodes.NoiseTexture, input_kwargs={"Vector": tc.outputs["Object"], "Scale": 8.0})
        v = nw.new_node(Nodes.VoronoiTexture, input_kwargs={"Vector": n4.outputs["Color"], "Scale": 15,
                                                            "Randomness": 0.5}, attrs={"feature": "SMOOTH_F1"})
        c5 = nw.new_node(Nodes.ColorRamp, input_kwargs={"Fac": v.outputs["Distance"]})
        c5.color_ramp.interpolation = "EASE"
        c5.color_ramp.elements[0].position = 0.2
        c5.color_ramp.elements[0].color = [0.9332, 0.9332, 0.9332, 1]
        c5.color_ramp.elements[1].position = 0.2255
        c5.color_ramp.elements[1].color = [0, 0, 0, 1]
        v1 = nw.new_node(Nodes.VoronoiTexture, input_kwargs={"Vector": tc.outputs["Object"], "Scale": 8,
                                                             "Randomness": 0.8}, attrs={"feature": "F2"})
        c6 = nw.new_node(Nodes.ColorRamp, input_kwargs={"Fac": v1.outputs["Distance"]})
        c6.color_ramp.elements[0].position = 0.1855
        c6.color_ramp.elements[0].color = [0.9332, 0.9332, 0.9332, 1]
        c6.color_ramp.elements[1].position = 0.4636
        c6.color_ramp.elements[1].color = [0, 0, 0, 1]
        mix = nw.new_node(Nodes.Mix, input_kwargs={0: 1.0, 6: c5.outputs["Color"], 7: c6.outputs["Color"]},
                          attrs={"data_type": "RGBA", "blend_type": "ADD"})
        n5 = nw.new_node(Nodes.NoiseTexture, input_kwargs={"Vector": tc.outputs["Object"], "Scale": 30.0,
                                                           "Detail": 2.1, "Roughness": 0.8})
        c7 = nw.new_node(Nodes.ColorRamp, input_kwargs={"Fac": n5.outputs["Fac"]})
        c7.color_ramp.elements.new(0)
        c7.color_ramp.elements.new(0)
        for e, (p, col) in zip(c7.color_ramp.elements, [(0.12, [1.0, 0.6133, 0.3730, 1]),
                                                        (0.2368, [0.0278, 0.0175, 0.0100, 1]),
                                                        (0.4882, [1.0, 0.5659, 0.2409, 1]),
                                                        (0.7055, [0.4209, 0.1969, 0.0849, 1])]):
            e.position, e.color = p, col
        mix1 = nw.new_node(Nodes.Mix, input_kwargs={0: mix.outputs[2], 6: c7.outputs["Color"],
                                                    7: (0.0577, 0.0285, 0.0099, 1.0)}, attrs={"data_type": "RGBA"})
        mix2 = nw.new_node(Nodes.Mix, input_kwargs={0: c3.outputs["Color"], 6: c4.outputs["Color"],
                                                    7: mix1.outputs[2]}, attrs={"data_type": "RGBA"})
        c8 = nw.new_node(Nodes.ColorRamp, input_kwargs={"Fac": mix1.outputs[2]})
        c8.color_ramp.elements[0].color = [0.5274, 0.5274, 0.5274, 1]
        c8.color_ramp.elements[1].color = [1, 1, 1, 1]
        return nw.new_node(Nodes.PrincipledBSDF, input_kwargs={"Base Color": mix2.outputs[2],
                                                               "Roughness": c8.outputs["Color"]})

    return geometry_soil, shader_rocky_ground


class ComplexSand:
    """infinigenBenthic ComplexSand: pebble-soil geometry (geomod, ~10 cm relief) + speckled rocky-ground shader."""

    def apply(self, obj, selection=None, **kw):
        from infinigen.core import surface
        geo, sh = _complexsand_funcs()
        surface.add_geomod(obj, geo, selection=selection)
        surface.add_material(obj, sh, selection=selection)


# ------------------------------------------------------------------------------------------------ rock variation
def texture_mean_linear(tex_id, wet=0.6):
    """Mean albedo (linear RGB) of a Poly Haven diffuse map, darkened like PBRTexture's wet look."""
    from PIL import Image
    meta = yaml.safe_load((TEX / tex_id / "source.yaml").read_text())
    a = np.asarray(Image.open(TEX / tex_id / meta["maps"]["diff"]).convert("RGB").resize((256, 256)),
                   np.float32) / 255.0
    lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).reshape(-1, 3).mean(0)
    return tuple(float(v) * wet for v in lin)


def rock_variation(mat, seed, silt_rgb, encrust_rgbs, encrust_cover=0.15, encrust_scale_m=0.6,
                   tone_amp=0.25, tone_m=3.0, silt_amount=0.7, silt_attr="silt"):
    """Edit a rock material in place: its base colour gets
      1. tonal patches (albedo x [1 - tone_amp, 1 + tone_amp], patch size ~tone_m),
      2. encrusting cover (coralline algae / sponge crust stand-in): patches covering ~encrust_cover of the
         surface, smothered where silted. encrust_rgbs are TINTS multiplying the rock's own colour (luminance
         ~1), so a crust is as bright as the rock it grows on (absolute colours glowed on the darker stone),
      3. silt dusting on upward-facing surfaces: fac = silt_amount * (0.2 + attr silt_attr) * n_z^2, with fine
         breakup; silt colour = the scene's sediment colour.
    Works on any material with one Principled BSDF (e.g. Infinigen's stone); a missing attribute reads 0."""
    from scipy.stats import norm
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    bsdf = next(n for n in N if n.bl_idname == "ShaderNodeBsdfPrincipled")
    inp = bsdf.inputs["Base Color"]
    if inp.links:
        src = inp.links[0].from_socket
        L.remove(inp.links[0])
    else:
        rgb = N.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = tuple(inp.default_value)
        src = rgb.outputs[0]
    rng = np.random.default_rng(seed)
    tc = N.new("ShaderNodeTexCoord")
    geo = N.new("ShaderNodeNewGeometry")

    def noise(scale, detail=3.0, rough=0.5):
        nz = N.new("ShaderNodeTexNoise")
        nz.noise_dimensions = "4D"
        nz.inputs["Scale"].default_value = scale
        nz.inputs["Detail"].default_value = detail
        nz.inputs["Roughness"].default_value = rough
        nz.inputs["W"].default_value = float(rng.uniform(0, 100))
        L.new(tc.outputs["Object"], nz.inputs["Vector"])
        return nz.outputs["Fac"]

    def mix(fac, a, b, blend="MIX"):
        mx = N.new("ShaderNodeMix")
        mx.data_type = "RGBA"
        mx.blend_type = blend
        _sock(L, fac, mx.inputs[0])
        for v, i in ((a, 6), (b, 7)):
            if isinstance(v, tuple):
                mx.inputs[i].default_value = (*v, 1.0)
            else:
                L.new(v, mx.inputs[i])
        return mx.outputs[2]

    def mathn(op, a, b=None, c=None, clamp=False):
        x = N.new("ShaderNodeMath")
        x.operation = op
        x.use_clamp = clamp
        for v, i in ((a, 0), (b, 1), (c, 2)):
            if v is not None:
                _sock(L, v, x.inputs[i])
        return x.outputs[0]

    def ramp(fac, lo, hi):
        r = N.new("ShaderNodeMapRange")
        r.clamp = True
        r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = lo, hi
        L.new(fac, r.inputs["Value"])
        return r.outputs[0]

    # 1. tonal patches
    tone = N.new("ShaderNodeMapRange")
    tone.inputs["From Min"].default_value, tone.inputs["From Max"].default_value = 0.3, 0.7
    tone.inputs["To Min"].default_value, tone.inputs["To Max"].default_value = 1 - tone_amp, 1 + tone_amp
    L.new(noise(1.0 / tone_m, 2.0), tone.inputs["Value"])
    col = mix(1.0, src, tone.outputs[0], "MULTIPLY")
    # silt factor (needed by 2 and 3)
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Normal"], sep.inputs[0])
    up = mathn("MAXIMUM", sep.outputs["Z"], 0.0)
    at = N.new("ShaderNodeAttribute")
    at.attribute_name = silt_attr
    breakup = ramp(noise(25.0, 4.0, 0.6), 0.35, 0.65)                         # 4 cm-scale speckle
    silt = mathn("MULTIPLY", mathn("MULTIPLY", mathn("ADD", at.outputs["Fac"], 0.2), mathn("POWER", up, 2.0)),
                 mathn("MULTIPLY_ADD", breakup, 0.5, 0.5))
    silt = mathn("MULTIPLY", silt, silt_amount, clamp=True)
    # 2. encrusting cover: threshold so ~encrust_cover of the surface is covered (noise Fac ~ N(0.5, 0.08))
    t = 0.5 + 0.08 * float(norm.ppf(1 - encrust_cover))
    enc = ramp(noise(1.0 / encrust_scale_m, 4.0, 0.6), t - 0.03, t + 0.03)
    enc = mathn("MULTIPLY", enc, mathn("SUBTRACT", 1.0, silt), clamp=True)
    ec = tuple(encrust_rgbs[0])
    ecol = (*ec,) if len(encrust_rgbs) == 1 else mix(ramp(noise(0.8 / encrust_scale_m, 2.0), 0.4, 0.6),
                                                       tuple(encrust_rgbs[0]), tuple(encrust_rgbs[1]))
    col = mix(enc, col, mix(1.0, col, ecol, "MULTIPLY"))
    # 3. silt
    col = mix(silt, col, tuple(silt_rgb))
    L.new(col, inp)
    return mat
