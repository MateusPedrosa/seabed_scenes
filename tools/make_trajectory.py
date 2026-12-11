"""Survey trajectory for a built scene, with a figure to check it over the map. Two passes:

  pass 1  camera lawnmower: lines along --line_dir (default N-S), spacing from the down-camera footprint at the target
          altitude with --side_overlap, no run-in (the camera looks straight down).
  pass 2  sonar cross lawnmower, perpendicular to pass 1, with a larger spacing: the largest spacing (0.5 m steps)
          for which the forward-looking sonar (FLS), on this pass alone, sees at least --sonar_coverage of the survey
          area. Every survey cell is then seen by the FLS while heading N or S (pass 1) and while heading E or W
          (pass 2). Lines run --sonar_runin_m past the survey edges on both sides (default --fls_range, capped so
          lines and turns stay inside the scene): the FLS only looks ahead, so a line must start before the edge
          for its first metres to be seen.
  A smooth transition joins the end of pass 1 to the start of pass 2 (cubic Hermite curve).

    .venv/bin/python tools/make_trajectory.py --build <scene>/master_strong \\
        --layers <scene>/layers/<name> --template templates/e1_ig.yaml

Depth, from the build's bathymetry (dem_final / dem_objects / dem_full .tif, written by ig_scene.py):
  z_required = max( smoothed seabed (dem_final)                     + altitude,
                    seabed + objects within obstacle_radius (dem_objects) + obstacle clearance,
                    kelp tops under the footprint (dem_full >0.5 m above dem_objects)
                      + kelp clearance where kelp covers >= canopy_cover of the footprint, else plant clearance )
then along the track the lowest depth profile that stays above z_required and never climbs or descends faster
than --max_climb per metre. The vehicle stays level (roll = pitch = 0); the camera looks straight down, image width
across track; the FLS looks forward, tilted --fls_tilt down.

FLS coverage model (defaults: Gemini 1200ikd HF, 120 x 12 deg, 12 deg down, crop to 20 m): a cell of
the top surface (dem_full, 0.5 m mean) is seen from a pose if its range is <= --fls_range and it lies inside the
horizontal and vertical apertures. No acoustic shadowing (relief hiding cells behind it) and no lever arm.

Writes into <build>/trajectory/:
  trajectory.csv   one pose per 1/rate s: t, ENU (x east, y north, z up, yaw from east CCW) and
                   NED (north, east, down, yaw from north CW), altitude above seabed / above dem_full,
                   pass_id (1 camera, 2 sonar cross, 0 transition), line_id (-1 in turns / transition)
  trajectory.yaml  parameters + stats (extent, length, duration, altitude, camera and FLS coverage)
  trajectory.png   track over the habitat map, camera coverage, FLS coverage by direction, depth profile
"""
import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
import yaml  # noqa: E402
from matplotlib.colors import LightSource, ListedColormap  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy import ndimage  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from seabed_scenes.quicklook import HABITAT_COLORS  # noqa: E402

CAMERA = dict(fx_px=464.713, width=640, height=480)   # same pinhole as seabed_scenes/auv_rig.py

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--build", type=Path, required=True)
ap.add_argument("--layers", type=Path, required=True)
ap.add_argument("--template", type=Path, required=True)
ap.add_argument("--altitude", type=float, default=2.0, help="target altitude above the seabed, m")
ap.add_argument("--obstacle_clearance", type=float, default=1.0, help="m above rock, boulders, corals, objects")
ap.add_argument("--obstacle_radius", type=float, default=1.0,
                help="horizontal radius (m) checked for obstacles: vehicle half-length + margin")
ap.add_argument("--kelp_clearance", type=float, default=2.0, help="m above a closed kelp canopy")
ap.add_argument("--canopy_cover", type=float, default=0.3,
                help="kelp cover under the footprint from which kelp counts as a canopy to fly above")
ap.add_argument("--plant_clearance", type=float, default=0.5, help="m above isolated kelp plants (below canopy_cover)")
ap.add_argument("--side_overlap", type=float, default=0.2, help="image overlap between pass-1 lines at the target altitude")
ap.add_argument("--speed", type=float, default=1.0, help="m/s")
ap.add_argument("--rate", type=float, default=2.0, help="poses per second (= camera frame rate)")
ap.add_argument("--line_dir", choices=["NS", "EW"], default="NS", help="pass-1 line direction (pass 2 is perpendicular)")
ap.add_argument("--max_climb", type=float, default=1.0,
                help="max climb / descent per metre along track (1.0 = 45 deg; 0.3 = 17 deg, a flight-style AUV)")
ap.add_argument("--margin_m", type=float, default=0.0, help="extend pass-1 lines beyond the survey edge")
ap.add_argument("--no_sonar_pass", action="store_true", help="pass 1 only")
ap.add_argument("--sonar_spacing", type=float, default=None, help="pass-2 line spacing, m (default: largest that "
                "reaches --sonar_coverage)")
ap.add_argument("--sonar_coverage", type=float, default=1.0, help="share of survey cells pass 2 alone must see")
ap.add_argument("--sonar_runin_m", type=float, default=None, help="pass-2 lines extend this far past the survey "
                "edges (default: --fls_range)")
ap.add_argument("--turn_radius", type=float, default=3.0, help="max turn radius of the pass-2 U-turns, m")
ap.add_argument("--fls_hfov", type=float, default=120.0, help="FLS horizontal aperture, deg")
ap.add_argument("--fls_vfov", type=float, default=12.0, help="FLS vertical aperture, deg")
ap.add_argument("--fls_tilt", type=float, default=12.0, help="FLS tilt below horizontal, deg")
ap.add_argument("--fls_range", type=float, default=20.0, help="FLS max range used, m")
a = ap.parse_args()
runin = a.fls_range if a.sonar_runin_m is None else a.sonar_runin_m

spec = yaml.safe_load(a.template.read_text())
half_sv = spec["grid"]["survey_size_m"] / 2
rd = lambda n: rasterio.open(a.build / f"{n}.tif").read(1).astype(np.float32)  # noqa: E731
final, objects, full = rd("dem_final"), rd("dem_objects"), rd("dem_full")
objects = np.where(np.isnan(objects), final, objects)
full = np.where(np.isnan(full), objects, full)
res = 0.1
n = final.shape[0]
half = n * res / 2
ds = 0.05
runin_max = half - half_sv - a.turn_radius - 1.0               # pass-2 lines and turns stay 1 m inside the scene
if runin > runin_max:
    print(f"pass-2 run-in capped at {runin_max:.1f} m (scene edge)", flush=True)
    runin = runin_max

# footprint at the target altitude; pass-1 lines spaced so neighbouring images overlap by side_overlap
fw = a.altitude * CAMERA["width"] / CAMERA["fx_px"]            # across track
fl = a.altitude * CAMERA["height"] / CAMERA["fx_px"]           # along track
spacing = fw * (1 - a.side_overlap)
r_fp = int(round(0.5 * math.hypot(fw, fl) / res))             # obstacles anywhere under the footprint
is_kelp = full - objects > 0.5                                 # tall dressing = kelp
kelp_top = ndimage.maximum_filter(np.where(is_kelp, full, -np.inf), size=2 * r_fp + 1)
cover = ndimage.uniform_filter(is_kelp.astype(np.float32), size=2 * r_fp + 1)
req = np.maximum.reduce([
    ndimage.uniform_filter(final, size=int(round(1.0 / res))) + a.altitude,
    ndimage.maximum_filter(objects, size=2 * int(round(a.obstacle_radius / res)) + 1) + a.obstacle_clearance,
    kelp_top + np.where(cover >= a.canopy_cover, a.kelp_clearance, a.plant_clearance),
])

# survey grid for the FLS coverage: top surface (dem_full), 0.5 m means
k0, k1 = int((half - half_sv) / res), int((half + half_sv) / res)
B = 5
top = full[k0:k1, k0:k1]
top = top.reshape(top.shape[0] // B, B, top.shape[1] // B, B).mean((1, 3))
gc = -half_sv + B * res * (np.arange(top.shape[1]) + 0.5)
GX, GY = np.meshgrid(gc, gc[::-1])
GX, GY, GZ = GX.ravel(), GY.ravel(), top.ravel()


def sample(r, x, y):                                            # bilinear on the cell-centre grid
    c = (x + half) / res - 0.5
    rr = (half - y) / res - 0.5
    return ndimage.map_coordinates(r, [rr, c], order=1, mode="nearest")


# ------------------------------------------------------------------------------------------- path
def uturn(o, end, gap, sgn, rmax):
    """(across, along) U-turn from (o, end) heading sgn*along to (o + gap, end) heading -sgn*along:
    quarter circle, straight across, quarter circle (= half circle when |gap| <= 2 rmax)."""
    sg = np.sign(gap)
    R = min(rmax, abs(gap) / 2)
    th = np.arange(0, math.pi / 2, ds / R)[1:]
    c1 = o + sg * R
    arc1 = np.stack([c1 - sg * R * np.cos(th), end + sgn * R * np.sin(th)], 1)
    a0, a1 = o + sg * R, o + gap - sg * R
    st = np.arange(a0, a1, sg * ds)[1:] if abs(a1 - a0) > ds else np.empty(0)
    straight = np.stack([st, np.full_like(st, end + sgn * R)], 1)
    c2 = o + gap - sg * R
    arc2 = np.stack([c2 + sg * R * np.sin(th), end + sgn * R * np.cos(th)], 1)
    return np.concatenate([arc1, straight, arc2])


def lawnmower(offs, L0, L1, line_dir, first_forward, rmax):
    """Lines at across-offsets offs from along L0 to L1, alternating direction. Returns [(xy, line_id)]."""
    segs = []
    for i, o in enumerate(offs):
        fwd = (i % 2 == 0) == first_forward
        s = np.arange(L0, L1 + ds / 2, ds)
        if not fwd:
            s = s[::-1]
        segs.append((np.stack([np.full_like(s, o), s], 1), i))
        if i < len(offs) - 1:
            segs.append((uturn(o, s[-1], offs[i + 1] - o, 1 if fwd else -1, rmax), -1))
    if line_dir == "EW":                                        # (across, along) -> (x, y)
        segs = [(xy[:, ::-1], i) for xy, i in segs]
    return segs


def hermite(p0, h0, p1, h1):
    """Smooth curve from p0 (unit heading h0) to p1 (heading h1), resampled every ds."""
    L = np.linalg.norm(p1 - p0)
    u = np.linspace(0, 1, 4000)[:, None]
    P = ((2 * u**3 - 3 * u**2 + 1) * p0 + (u**3 - 2 * u**2 + u) * L * h0 + (-2 * u**3 + 3 * u**2) * p1
         + (u**3 - u**2) * L * h1)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    t = np.arange(ds, s[-1] - ds / 2, ds)
    return np.stack([np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])], 1)


def offsets(sp):
    k = int(math.floor(2 * half_sv / sp)) + 1
    return -half_sv + (2 * half_sv - (k - 1) * sp) / 2 + sp * np.arange(k)


def concat(segs):
    xy = np.concatenate([s[0] for s in segs])
    lid = np.concatenate([np.full(len(s[0]), s[1]) for s in segs])
    pid = np.concatenate([np.full(len(s[0]), s[2]) for s in segs])
    keep = np.concatenate([[True], np.hypot(*np.diff(xy, axis=0).T) > 1e-6])
    xy, lid, pid = xy[keep], lid[keep], pid[keep]
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    return xy[:, 0], xy[:, 1], d, lid, pid


def profile(x, y, d):
    """Lowest depth profile above z_required with |dz/ds| <= max_climb (forward + backward cone dilation)."""
    zr = sample(req, x, y)
    step = a.max_climb * np.diff(d, prepend=d[0])
    z = zr.copy()
    for i in range(1, len(z)):
        z[i] = max(z[i], z[i - 1] - step[i])
    for i in range(len(z) - 2, -1, -1):
        z[i] = max(z[i], z[i + 1] - step[i + 1])
    return z


def heading(x, y):
    return np.arctan2(np.gradient(y), np.gradient(x))         # ENU yaw, rad


def fls_seen(x, y, z, yaw, every_m=0.5):
    """Boolean per survey grid cell: seen by the FLS from any of the poses (subsampled every every_m)."""
    d = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
    idx = np.searchsorted(d, np.arange(0, d[-1], every_m))
    t, hh, hv = math.radians(a.fls_tilt), math.radians(a.fls_hfov / 2), math.radians(a.fls_vfov / 2)
    seen = np.zeros(len(GX), bool)
    for i in idx:
        dx, dy, dn = GX - x[i], GY - y[i], z[i] - GZ               # dn = depth of the cell below the sensor
        r2 = dx * dx + dy * dy + dn * dn
        m = r2 <= a.fls_range ** 2
        if not m.any():
            continue
        c, s = math.cos(yaw[i]), math.sin(yaw[i])
        f = dx[m] * c + dy[m] * s                                   # forward
        lat = -dx[m] * s + dy[m] * c                                # left
        rng = np.sqrt(r2[m])
        bore = f * math.cos(t) + dn[m] * math.sin(t)                # along the boresight (tilted down by t)
        elev = np.arcsin(np.clip((-f * math.sin(t) + dn[m] * math.cos(t)) / np.maximum(rng, 1e-6), -1, 1))
        ok = (bore > 0) & (np.abs(np.arctan2(lat, bore)) <= hh) & (np.abs(elev) <= hv)
        seen[np.nonzero(m)[0][ok]] = True
    return seen


def swath_halfwidth(h):
    """Lateral reach (m) of the FLS on flat ground at altitude h (one side)."""
    f, lat = np.meshgrid(np.arange(0, a.fls_range, 0.05), np.arange(0, a.fls_range, 0.05))
    t = math.radians(a.fls_tilt)
    rng = np.sqrt(f**2 + lat**2 + h**2)
    bore = f * math.cos(t) + h * math.sin(t)
    elev = np.degrees(np.arcsin((-f * math.sin(t) + h * math.cos(t)) / rng))
    ok = (rng <= a.fls_range) & (np.abs(np.degrees(np.arctan2(lat, bore))) <= a.fls_hfov / 2) & \
         (np.abs(elev) <= a.fls_vfov / 2)
    return float(lat[ok].max()) if ok.any() else 0.0, float(np.hypot(f, 0)[ok].min()) if ok.any() else 0.0


# pass 1
segs1 = [(xy, i, 1) for xy, i in lawnmower(offsets(spacing), -half_sv - a.margin_m, half_sv + a.margin_m,
                                           a.line_dir, True, spacing / 2)]
segs = list(segs1)
dir2 = "EW" if a.line_dir == "NS" else "NS"
sonar = None
if not a.no_sonar_pass:
    # pass 2 starts at the corner nearest the end of pass 1, heading back across the area
    end = segs1[-1][0][-1]
    W, near = swath_halfwidth(a.altitude)

    def pass2(sp):
        offs = offsets(sp)
        ax_end = end[1] if dir2 == "EW" else end[0]              # coordinate across the pass-2 lines
        if ax_end > 0:
            offs = offs[::-1]
        along_end = end[0] if dir2 == "EW" else end[1]
        return lawnmower(offs, -half_sv - runin, half_sv + runin, dir2, along_end < 0, a.turn_radius)

    def cover2(sp):
        x, y, d, _, _ = concat([(xy, i, 2) for xy, i in pass2(sp)])
        z = profile(x, y, d)
        return fls_seen(x, y, z, heading(x, y)).mean()

    if a.sonar_spacing is not None:
        sp2 = a.sonar_spacing
    else:
        tried = []
        sp2 = None
        for sp in np.arange(math.floor(2 * W * 2) / 2, spacing, -0.5):
            cv = cover2(sp)
            tried.append((float(sp), round(float(cv), 4)))
            print(f"pass 2 spacing {sp:.1f} m: FLS sees {cv * 100:.2f} % of the survey area", flush=True)
            if cv >= a.sonar_coverage:
                sp2 = float(sp)
                break
        if sp2 is None:
            raise SystemExit(f"no pass-2 spacing reaches {a.sonar_coverage}: {tried}")
    p2 = pass2(sp2)
    first = p2[0][0]
    h0 = (segs1[-1][0][-1] - segs1[-1][0][-2])
    h1 = (first[1] - first[0])
    tr = hermite(end, h0 / np.linalg.norm(h0), first[0], h1 / np.linalg.norm(h1))
    segs += [(tr, -1, 0)] + [(xy, i, 2) for xy, i in p2]
    sonar = dict(spacing_m=sp2, lines=int(sum(1 for _, i in p2 if i >= 0)), runin_m=runin,
                 swath_halfwidth_flat_m=round(W, 2), near_ground_range_flat_m=round(near, 2))

x, y, d, lid, pid = concat(segs)
z = profile(x, y, d)

# ---- resample in time
t_end = d[-1] / a.speed
t = np.arange(0, t_end + 1e-9, 1.0 / a.rate)
dt_ = t * a.speed
X, Y, Z = (np.interp(dt_, d, v) for v in (x, y, z))
k_ = np.clip(np.searchsorted(d, dt_), 0, len(d) - 1)
LID, PID = lid[k_], pid[k_]
yaw = heading(X, Y)
yaw_enu = np.degrees(yaw)                                        # from east, counter-clockwise
yaw_ned = (90.0 - yaw_enu) % 360.0                               # from north, clockwise
alt = Z - sample(final, X, Y)
alt_full = Z - sample(full, X, Y)

out = a.build / "trajectory"
out.mkdir(exist_ok=True)
hdr = ("t_s,x_east_m,y_north_m,z_up_m,yaw_enu_deg,north_m,east_m,down_m,yaw_ned_deg,"
       "altitude_seabed_m,altitude_dem_full_m,pass_id,line_id")
np.savetxt(out / "trajectory.csv", np.column_stack([t, X, Y, Z, yaw_enu, Y, X, -Z, yaw_ned, alt, alt_full, PID, LID]),
           delimiter=",", header=hdr, comments="", fmt=["%.2f"] + ["%.4f"] * 10 + ["%d", "%d"])

# ---- camera coverage (footprint at the actual altitude, rotated with the heading), pass 1
cov = np.zeros_like(final, np.uint16)
for xi, yi, a_alt, ye in zip(X[PID == 1], Y[PID == 1], alt[PID == 1], yaw[PID == 1]):
    w2 = 0.5 * a_alt * CAMERA["width"] / CAMERA["fx_px"]
    l2 = 0.5 * a_alt * CAMERA["height"] / CAMERA["fx_px"]
    rad = math.hypot(w2, l2)
    c0, c1 = int((xi - rad + half) / res), int((xi + rad + half) / res) + 1
    r0, r1 = int((half - yi - rad) / res), int((half - yi + rad) / res) + 1
    c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, n), min(r1, n)
    cc, rr = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    px, py = (cc + 0.5) * res - half - xi, half - (rr + 0.5) * res - yi
    along = px * math.cos(ye) + py * math.sin(ye)
    across = -px * math.sin(ye) + py * math.cos(ye)
    m = (np.abs(along) <= l2) & (np.abs(across) <= w2)
    cov[rr[m], cc[m]] += 1
svm = np.zeros_like(final, bool)
svm[k0:k1, k0:k1] = True
imaged = np.nonzero(cov > 0)

# ---- FLS coverage per pass
fls1 = fls_seen(X[PID == 1], Y[PID == 1], Z[PID == 1], yaw[PID == 1])
fls2 = fls_seen(X[PID == 2], Y[PID == 2], Z[PID == 2], yaw[PID == 2]) if sonar else np.zeros_like(fls1)


def ext(m):
    return dict(x_east_m=[round(float(X[m].min()), 2), round(float(X[m].max()), 2)],
                y_north_m=[round(float(Y[m].min()), 2), round(float(Y[m].max()), 2)],
                size_m=[round(float(np.ptp(X[m])), 2), round(float(np.ptp(Y[m])), 2)])


def alt_stats(m):
    return dict(p5=round(float(np.percentile(alt[m], 5)), 2), median=round(float(np.median(alt[m])), 2),
                p95=round(float(np.percentile(alt[m], 95)), 2), max=round(float(alt[m].max()), 2))


on1 = (PID == 1) & (LID >= 0)
stats = dict(
    poses=int(len(t)), duration_min=round(float(t_end / 60), 1), length_m=round(float(d[-1]), 1),
    extent_all=ext(np.ones(len(X), bool)),
    pass1_camera=dict(
        lines=int(len(offsets(spacing))), line_spacing_m=round(spacing, 3),
        footprint_at_target_alt_m=[round(fw, 2), round(fl, 2)],
        length_m=round(float(np.ptp(d[pid == 1])), 1), extent=ext(PID == 1),
        imaged_rectangle_m=dict(x_east_m=[round(float(-half + imaged[1].min() * res), 2),
                                          round(float(-half + (imaged[1].max() + 1) * res), 2)],
                                y_north_m=[round(float(half - (imaged[0].max() + 1) * res), 2),
                                           round(float(half - imaged[0].min() * res), 2)]),
        altitude_seabed_m=alt_stats(on1),
        share_of_line_time_above_2_5m_altitude=round(float((alt[on1] > 2.5).mean()), 3),
        camera_coverage=dict(seen=round(float((cov[svm] > 0).mean()), 4), seen_twice=round(float((cov[svm] > 1).mean()), 4))),
    min_clearance_above_dem_full_m=round(float(alt_full.min()), 2),
    fls=dict(model=dict(hfov_deg=a.fls_hfov, vfov_deg=a.fls_vfov, tilt_deg=a.fls_tilt, range_m=a.fls_range,
                        shadowing="not modelled", surface="dem_full (top of kelp/objects), 0.5 m"),
             seen_pass1_NS=round(float(fls1.mean()), 4), seen_pass2_EW=round(float(fls2.mean()), 4),
             seen_both_directions=round(float((fls1 & fls2).mean()), 4)),
)
if sonar:
    on2 = (PID == 2) & (LID >= 0)
    stats["pass2_sonar"] = dict(**sonar, length_m=round(float(np.ptp(d[pid == 2])), 1), extent=ext(PID == 2),
                                altitude_seabed_m=alt_stats(on2))
    stats["transition_length_m"] = round(float(np.ptp(d[pid == 0])), 1)
(out / "trajectory.yaml").write_text(yaml.safe_dump(dict(
    params={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()}, camera=CAMERA, stats=stats,
    frames="ENU: x east, y north, z up (water surface 0), yaw from east CCW; NED: north, east, down, yaw from north CW "
           "(same origin = scene centre). Vehicle level (roll = pitch = 0), camera straight down, "
           "FLS forward tilted down by fls_tilt.",
    rule="z >= max(seabed(1 m mean) + altitude, seabed/objects within obstacle_radius + obstacle_clearance, "
         "kelp tops under footprint + (kelp_clearance if kelp cover >= canopy_cover else plant_clearance)); "
         "then the lowest along-track profile above it with |dz/ds| <= max_climb"),
    sort_keys=False))

# ---- figure
names = [v for k, v in sorted(yaml.safe_load((a.layers / "scene_resolved.yaml").read_text())["summary"]["classes"].items(),
                              key=lambda kv: int(kv[0]))]
hab = rasterio.open(a.layers / "habitat.tif").read(1)
ls = LightSource(azdeg=315, altdeg=45)
s = 2
extent = (-half, half, -half, half)
fig = plt.figure(figsize=(30, 15))
gs = fig.add_gridspec(2, 4, height_ratios=[2.2, 1])
ax0, ax1, ax3, ax2 = (fig.add_subplot(gs[0, i]) for i in range(4))
cmap = ListedColormap([HABITAT_COLORS.get(nm, "#999999") for nm in names])
for axx in (ax0, ax2):
    axx.imshow(hab[::s, ::s], extent=extent, cmap=cmap, vmin=-0.5, vmax=len(names) - 0.5, interpolation="nearest")
    axx.imshow(ls.hillshade(final[::s, ::s], vert_exag=2, dx=0.2, dy=0.2), extent=extent, cmap="gray", alpha=0.45)
vmax = max(a.altitude + 3, float(np.percentile(alt, 99)))
sc = ax0.scatter(X[PID == 1], Y[PID == 1], c=alt[PID == 1], s=1.2, cmap="turbo", vmin=a.altitude, vmax=vmax)
if sonar:
    ax0.plot(X[PID == 0], Y[PID == 0], color="w", lw=1.2, ls=":")
    ax0.scatter(X[PID == 2], Y[PID == 2], c=alt[PID == 2], s=5, cmap="turbo", vmin=a.altitude, vmax=vmax,
                edgecolors="k", linewidths=0.2)
fig.colorbar(sc, ax=ax0, shrink=0.7, label="altitude above seabed (m)")
ax0.plot(X[0], Y[0], "w^", ms=10, mec="k")
ax0.plot(X[-1], Y[-1], "ws", ms=9, mec="k")
ax0.legend(handles=[Patch(color=HABITAT_COLORS.get(nm, "#999"), label=nm) for nm in names], loc="lower left",
           fontsize=8, framealpha=0.85)
t2 = (f"; pass 2: {sonar['lines']} lines {sonar['spacing_m']:g} m apart (large dots), transition dotted" if sonar else "")
ax0.set_title(f"track: pass 1 {stats['pass1_camera']['lines']} lines {spacing:.2f} m apart{t2}\n"
              f"{stats['length_m']:.0f} m, {stats['duration_min']:.0f} min at {a.speed:g} m/s; triangle = start, square = end",
              fontsize=10)
e = stats["extent_all"]
pad = 3
ax0.set_xlim(e["x_east_m"][0] - pad, e["x_east_m"][1] + pad)
ax0.set_ylim(e["y_north_m"][0] - pad, e["y_north_m"][1] + pad)
im = ax1.imshow(np.where(cov > 0, cov, np.nan)[k0:k1, k0:k1], extent=(-half_sv, half_sv, -half_sv, half_sv),
                cmap="viridis", vmin=1, vmax=max(2, np.percentile(cov[svm], 99)))
fig.colorbar(im, ax=ax1, shrink=0.7, label="pass-1 images covering the cell")
cc_ = stats["pass1_camera"]["camera_coverage"]
ax1.set_title(f"camera coverage (pass 1): {cc_['seen'] * 100:.1f} % seen, {cc_['seen_twice'] * 100:.1f} % at least twice",
              fontsize=10)
ax1.set_facecolor("#ffdddd")
cat = (fls1.astype(int) + 2 * fls2.astype(int)).reshape(top.shape)
ax3.imshow(cat, extent=(-half_sv, half_sv, -half_sv, half_sv), interpolation="nearest",
           cmap=ListedColormap(["#d62728", "#ff9896", "#aec7e8", "#2ca02c"]), vmin=-0.5, vmax=3.5)
ax3.legend(handles=[Patch(color=c_, label=l_) for c_, l_ in
                    [("#2ca02c", "seen heading N/S and E/W"), ("#ff9896", "only N/S (pass 1)"),
                     ("#aec7e8", "only E/W (pass 2)"), ("#d62728", "not seen")]], loc="lower left", fontsize=8)
fz = stats["fls"]
ax3.set_title(f"FLS coverage of the survey area (no shadowing): pass 1 {fz['seen_pass1_NS'] * 100:.1f} %, "
              f"pass 2 {fz['seen_pass2_EW'] * 100:.1f} %, both {fz['seen_both_directions'] * 100:.1f} %", fontsize=10)
zz = 12
ax2.scatter(X[PID == 1], Y[PID == 1], c=alt[PID == 1], s=4, cmap="turbo", vmin=a.altitude, vmax=a.altitude + 3)
i3 = np.nonzero(PID == 1)[0][(PID == 1).sum() // 3]
ax2.set_xlim(X[i3] - zz, X[i3] + zz)
ax2.set_ylim(Y[i3] - zz, Y[i3] + zz)
ax2.set_title("close-up of pass 1", fontsize=10)
for axx in (ax0, ax1, ax3, ax2):
    axx.add_patch(Rectangle((-half_sv, -half_sv), 2 * half_sv, 2 * half_sv, fill=False, ec="white", lw=1, ls="--"))
    axx.set_xlabel("x east (m)")
    axx.set_ylabel("y north (m)")
axp = fig.add_subplot(gs[1, :])
k = np.nonzero((LID == LID[i3]) & (PID == 1))[0]
dd = np.hypot(np.diff(X[k], prepend=X[k[0]]), np.diff(Y[k], prepend=Y[k[0]])).cumsum()
axp.fill_between(dd, sample(final, X[k], Y[k]) - 1, sample(final, X[k], Y[k]), color="#8d6e4a", label="seabed (dem_final)")
axp.plot(dd, sample(full, X[k], Y[k]), color="green", lw=0.8, label="top of everything (dem_full: kelp, objects)")
axp.plot(dd, Z[k], color="k", lw=1.5, label="vehicle / camera")
axp.set_xlabel(f"distance along pass-1 line {LID[i3]} (m)")
axp.set_ylabel("elevation (m)")
axp.legend(loc="upper right", fontsize=9)
axp.set_title("depth profile along one pass-1 line")
fig.suptitle(f"{a.build}: survey trajectory (altitude {a.altitude:g} m, obstacles +{a.obstacle_clearance:g} m, "
             f"kelp canopy +{a.kelp_clearance:g} m, single plants +{a.plant_clearance:g} m; FLS {a.fls_hfov:g} x "
             f"{a.fls_vfov:g} deg, {a.fls_tilt:g} deg down, {a.fls_range:g} m)", fontsize=13)
fig.tight_layout()
fig.savefig(out / "trajectory.png", dpi=80)
print(yaml.safe_dump(stats, sort_keys=False))
print(out / "trajectory.png")
