"""ADT census: how often Aria Digital Twin's movable things are moved, gone or covered while the
camera is not looking, counted from its ground truth.

Design: docs/survey/real-label-audit.md ("The ADT count"). The definitions are the
audit's (experiments/label_audit_adt.py, revised after its Codex round): its thresholds, its
3x3x3 box grid and its per-frame states. What is new here is the event logic over whole sequences
and the use of ground-truth files only, so that the census needs neither the raw recording nor
projectaria-tools:

Inputs per sequence (ADT's `main_groundtruth` and `mps_slam_calibration` groups):
  aria_trajectory.csv          the device's pose per RGB frame (30 a second)
  scene_objects.csv            every object's pose; movable ("dynamic") ones per frame
  3d_bounding_box.csv          each object's box in its own frame
  instances.json, metadata.json
  2d_bounding_box(_with_skeleton).csv   visible fraction per object and RGB frame (stream 214-1),
                               without and with the people's body meshes; no row = nothing visible
  Skeleton_*.json, skeleton_aria_association.json   (where present) body joints at 120 a second
  online_calibration.jsonl     the RGB camera's model (FisheyeRadTanThinPrism, full resolution)
The RGB camera is the factory calibration's, rescaled to the recorded 1408 x 1408 the way
projectaria-tools does it (focal x 0.5, principal point x 0.5 - 16.25): on the published sample
this reproduces the factory calibration read from its raw recording to 1e-6 px, and the online
file's RGB model and extrinsics equal the factory ones there (see `calibration`).

States per movable thing and frame (the audit's; all privileged, none what a viewer could tell):
  out_of_view  no grid point in the image and no visibility row;
  edge         under half of the grid in the image (or none, but a row);
  seen         half or more of the grid in the image and visible fraction >= SEEN;
  covered      half or more in the image, visible fraction < HIDDEN or no row;
  person       as covered, but visible >= SEEN when the bodies are left out (covered by a person);
  partly       the rest; no_pose: motion capture has no pose for it.

Places: a thing is at rest when its centre stays within REST_M of where the rest began for at least
MIN_REST_FRAMES frames; a rest's place is its box at the frame the thing was last seen there.

Events, counted from the camera's point of view. An *unseen stretch* runs from a frame where the
thing is seen to the next frame where it is seen again (or the end), lasting at least GAP_MIN_S:
  moved_unseen  the thing was last seen at rest at place P, then went at least MOVED_M from P during
                the stretch, and no frame of its motion -- from leaving P until it comes to rest
                MOVED_M or more from P, or the stretch ends -- had a visible fraction of HIDDEN or
                more (the strict test: the camera saw no part of it move). `moved_partly_seen` is
                the same with some frame of the motion visible at HIDDEN or more but none seen.
                Outcomes: next seen elsewhere (MOVED_M or more from P: "returned elsewhere"), next
                seen back at P ("moved away and back", the confuser a label made from later footage
                gets wrong), or not seen again; and whether P's box grid was half or more in the
                image while the thing was MOVED_M or more away, before it was seen again ("old place
                in view while vacant", the candidate for "old place empty"; whether nothing hid the
                place needs depth, which this pass does not read).
  seen_leaving  the thing was last seen while moving (the camera saw it go) -- the easy case.
  stayed        the thing stayed within MOVED_M of P: the unchanged control. Within it,
                `covered` when it was in the image and invisible on at least COVER_MIN_FRAMES frames of
                the stretch, not necessarily in a row
                (the occluder named by casting the ray from the camera to its centre through every
                other object's box), `covered by a person` likewise for the person state, and
                `out of view` when out of view for at least GAP_MIN_S and then seen again in place.
Moves are checked for motion-capture jumps (a step over JUMP_M between frames), and the person who
moved a thing is the skeleton with a joint within TOUCH_M of it as it leaves its place, where the
sequence has skeletons.

Usage:
  python adt_census.py seq <sequence_dir> <out.json> [--all-objects]
  python adt_census.py total <split.json> <results_dir> <out_dir>
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

SEEN = 0.5            # visible fraction at or above which a thing counts as seen
HIDDEN = 0.05         # below which (or no row) a thing in the image counts as covered
IN_IMAGE = 0.5        # share of the box grid in the image for a thing (or a place) to count as in view
MOVED_M = 0.10        # displacement that counts as a change of place
REST_M = 0.02         # still within this of where the rest began = at rest
MIN_REST_FRAMES = 15  # at rest for at least this many frames (0.5 s)
FPS = 30.0
GAP_MIN_S = 1.0       # an unseen stretch shorter than this is not an event
COVER_MIN_FRAMES = 15  # covered for at least 0.5 s
JUMP_M = 0.30         # a step over this between frames (9 m/s) is a motion-capture jump, not a move
TOUCH_M = 0.30        # a joint within this of the thing as it leaves its place: that person moved it
KEEP_FRAMES = False   # set by adt_census_depth: events keep their frame lists (keys starting "_")
W = H = 1408
# projectaria-tools refuses a projection further than this from the principal point (the lens's
# valid circle, 1415 px at full resolution): measured on the sample, its largest accepted radius
# was 707.5 px and the smallest refused 707.6
VALID_RADIUS = 707.5
STATES = ("out_of_view", "edge", "seen", "covered", "person", "partly", "no_pose")
S = {s: k for k, s in enumerate(STATES)}
G = np.array([[x, y, z] for x in (0, .5, 1) for y in (0, .5, 1) for z in (0, .5, 1)])


# ---------------------------------------------------------------------------------------------
# geometry

def quat_R(w, x, y, z):
    """Rotation matrices [N,3,3] from unit quaternions."""
    w, x, y, z = (np.asarray(a, float) for a in (w, x, y, z))
    n = np.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def fisheye624_project(pc, P):
    """Pixels [N,2] of camera-frame points [N,3] under Aria's FisheyeRadTanThinPrism model with one
    focal length: P = [f, cx, cy, k0..k5, p0, p1, s0..s3]."""
    pc = np.asarray(pc, float)
    f, cx, cy = P[0], P[1], P[2]
    k = P[3:9]
    p0, p1 = P[9], P[10]
    s0, s1, s2, s3 = P[11:15]
    z = np.where(np.abs(pc[..., 2]) < 1e-9, 1e-9, pc[..., 2])
    a, b = pc[..., 0] / z, pc[..., 1] / z
    r = np.hypot(a, b)
    th = np.arctan(r)
    t2 = th * th
    poly = 1 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * (k[3] + t2 * (k[4] + t2 * k[5])))))
    scale = np.where(r > 1e-12, th * poly / np.maximum(r, 1e-12), 1.0)
    xr, yr = scale * a, scale * b
    r2 = xr * xr + yr * yr
    t = 2 * (xr * p0 + yr * p1)
    ud = xr + t * xr + r2 * p0 + s0 * r2 + s1 * r2 * r2
    vd = yr + t * yr + r2 * p1 + s2 * r2 + s3 * r2 * r2
    return np.stack([f * ud + cx, f * vd + cy], -1)


def in_image(pc, P):
    """Whether camera-frame points [...,3] project into the image (in front, within 80 degrees of
    the axis, where the model is monotonic, and inside the 1408 x 1408 frame)."""
    uv = fisheye624_project(pc, P)
    z = pc[..., 2]
    ang_ok = (z > 0.05) & (np.arctan2(np.hypot(pc[..., 0], pc[..., 1]), z) < np.radians(80))
    circle = np.hypot(uv[..., 0] - P[1], uv[..., 1] - P[2]) <= VALID_RADIUS
    return ang_ok & circle & (uv[..., 0] >= 0) & (uv[..., 0] < W) & (uv[..., 1] >= 0) & (uv[..., 1] < H)


def calibration(seq: Path):
    """The RGB camera from the online-calibration file: params at 1408 px and T_device_camera, and
    how much the records differ from each other (max abs over params, px-scale)."""
    path = next(iter(sorted(seq.rglob("online_calibration.jsonl"))), None)
    if path is None:
        raise FileNotFoundError(f"no online_calibration.jsonl under {seq}")
    params, Ts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            for c in rec["CameraCalibrations"]:
                if c["Label"] == "camera-rgb":
                    params.append(c["Projection"]["Params"])
                    q = c["T_Device_Camera"]["UnitQuaternion"]
                    R = quat_R(q[0], *q[1])
                    T = np.eye(4)
                    T[:3, :3] = R
                    T[:3, 3] = c["T_Device_Camera"]["Translation"]
                    Ts.append(T)
    params, Ts = np.array(params), np.array(Ts)
    full = np.median(params, 0)
    T = Ts[len(Ts) // 2]
    P = full.copy()
    P[0] = full[0] * 0.5
    P[1] = full[1] * 0.5 - 16.25
    P[2] = full[2] * 0.5 - 16.25
    spread = {"records": len(params), "params_max_abs_dev": float(np.abs(params - full).max()),
              "T_max_abs_dev": float(np.abs(Ts - T).max())}
    return P, T, spread


# ---------------------------------------------------------------------------------------------
# loading

def load(seq: Path, all_objects: bool = False) -> dict:
    inst = json.loads((seq / "instances.json").read_text())
    meta = json.loads((seq / "metadata.json").read_text())
    objects = {int(k): v for k, v in inst.items() if v.get("instance_type") == "object"}
    dyn = sorted(k for k, v in objects.items() if v.get("motion_type") == "dynamic")
    static = sorted(k for k in objects if k not in set(dyn))
    tracked = sorted(objects) if all_objects else dyn

    tr = pd.read_csv(seq / "aria_trajectory.csv")
    tr = tr.sort_values("tracking_timestamp_us")
    ts = tr["tracking_timestamp_us"].to_numpy(np.int64) * 1000
    R_wd = quat_R(tr["qw_world_device"], tr["qx_world_device"], tr["qy_world_device"], tr["qz_world_device"])
    t_wd = tr[["tx_world_device", "ty_world_device", "tz_world_device"]].to_numpy(float)
    P, T_dc, spread = calibration(seq)
    R_wc = R_wd @ T_dc[:3, :3]
    t_wc = t_wd + R_wd @ T_dc[:3, 3]
    R_cw = np.transpose(R_wc, (0, 2, 1))
    t_cw = -np.einsum("fij,fj->fi", R_cw, t_wc)
    F = len(ts)

    def frame_of(t):
        t = np.asarray(t, np.int64)
        i = np.searchsorted(ts, t).clip(1, F - 1)
        i = np.where(np.abs(ts[i - 1] - t) <= np.abs(ts[i] - t), i - 1, i)
        return i, np.abs(ts[i] - t)

    bb3 = pd.read_csv(seq / "3d_bounding_box.csv")
    aabb = {}
    for r in bb3.itertuples(index=False):
        aabb[int(r[0])] = np.array([r[2], r[3], r[4], r[5], r[6], r[7]], float)

    so = pd.read_csv(seq / "scene_objects.csv")
    so.columns = ["uid", "ts", "tx", "ty", "tz", "qw", "qx", "qy", "qz"]
    st = so[so.ts == -1]
    stat_pose = {}
    if len(st):
        Rs = quat_R(st.qw, st.qx, st.qy, st.qz)
        for k, u in enumerate(st.uid.to_numpy()):
            stat_pose[int(u)] = (Rs[k], st[["tx", "ty", "tz"]].to_numpy(float)[k])
    dy = so[so.ts != -1]
    idx = {u: k for k, u in enumerate(tracked)}
    n = len(tracked)
    Rd = np.full((n, F, 3, 3), np.nan)
    td = np.full((n, F, 3), np.nan)
    for k, u in enumerate(tracked):     # static things tracked (all_objects): pose at every frame
        if u in stat_pose:
            Rd[k, :] = stat_pose[u][0]
            td[k, :] = stat_pose[u][1]
    dy = dy[dy.uid.isin(idx)]
    fi, dt = frame_of(dy.ts.to_numpy())
    ok = dt <= 1_000_000
    pose_unmatched = int((~ok).sum())
    dy, fi = dy[ok], fi[ok]
    oi = dy.uid.map(idx).to_numpy()
    Rd[oi, fi] = quat_R(dy.qw, dy.qx, dy.qy, dy.qz)
    td[oi, fi] = dy[["tx", "ty", "tz"]].to_numpy(float)

    def vis(name):
        v = np.full((F, n), np.nan)
        p = seq / name
        if not p.exists():
            return v, None
        b = pd.read_csv(p, dtype={"stream_id": str})
        b = b[b.stream_id == "214-1"]
        b = b[b.object_uid.isin(idx)]
        f2, d2 = frame_of(b["timestamp[ns]"].to_numpy())
        okk = d2 <= 1_000_000
        v[f2[okk], b.object_uid[okk].map(idx).to_numpy()] = b["visibility_ratio[%]"].to_numpy(float)[okk]
        return v, {"rows": int(len(b)), "unmatched": int((~okk).sum()),
                   "max_x": float(b["x_max[pixel]"].max()) if len(b) else None,
                   "max_y": float(b["y_max[pixel]"].max()) if len(b) else None}

    vis_plain, vp_info = vis("2d_bounding_box.csv")
    vis_skel, vs_info = vis("2d_bounding_box_with_skeleton.csv")
    if vs_info is None:
        vis_skel = vis_plain

    skeletons = {}
    for p in sorted(seq.glob("Skeleton_*.json")):
        try:
            d = json.loads(p.read_text())
            fr = d.get("frames", [])
            sts = np.array([f["timestamp_ns"] for f in fr], np.int64)
            J = np.array([f["joints"] for f in fr], float)
            if len(sts) and J.ndim == 3:
                skeletons[p.stem] = (sts, J)
        except (ValueError, KeyError):
            continue
    wearer = None
    assoc = seq / "skeleton_aria_association.json"
    if assoc.exists():
        try:
            for m in json.loads(assoc.read_text()).get("SkeletonMetadata", []):
                if m.get("AssociatedDeviceSerial") == meta.get("serial"):
                    wearer = m.get("SkeletonName")
        except ValueError:
            pass

    return {"seq": seq, "meta": meta, "objects": objects, "dyn": dyn, "static": static, "tracked": tracked,
            "ts": ts, "F": F, "P": P, "spread": spread, "R_cw": R_cw, "t_cw": t_cw, "cam": t_wc,
            "aabb": aabb, "Rd": Rd, "td": td, "stat_pose": stat_pose, "vis_plain": vis_plain,
            "vis_skel": vis_skel, "skeletons": skeletons, "wearer": wearer,
            "info": {"pose_rows_unmatched": pose_unmatched, "vis_plain": vp_info, "vis_skel": vs_info,
                     "has_skeleton_vis": vs_info is not None}}


def grid_world(aabb, R, t):
    """The 27 grid points of a box [27,3], or [F,27,3] for poses [F,3,3], [F,3]."""
    lo, hi = aabb[[0, 2, 4]], aabb[[1, 3, 5]]
    loc = lo + G * (hi - lo)
    if R.ndim == 2:
        return loc @ R.T + t
    return np.einsum("fij,gj->fgi", R, loc) + t[:, None, :]


def share_in_image(d, pts_w, frames=None):
    """Share of world points in the image per frame: pts_w [27,3] (fixed) or [F,27,3]."""
    R, t = d["R_cw"], d["t_cw"]
    if frames is not None:
        R, t = R[frames], t[frames]
    if pts_w.ndim == 2:
        pc = np.einsum("fij,gj->fgi", R, pts_w) + t[:, None, :]
    else:
        pc = np.einsum("fij,fgj->fgi", R, pts_w) + t[:, None, :]
    return in_image(pc, d["P"]).mean(1)


# ---------------------------------------------------------------------------------------------
# states, rests, events

def states(d):
    n, F = len(d["tracked"]), d["F"]
    st = np.zeros((n, F), np.int8)
    share = np.zeros((n, F))
    centre = np.full((n, F, 3), np.nan)
    for k, u in enumerate(d["tracked"]):
        valid = ~np.isnan(d["td"][k, :, 0])
        if u not in d["aabb"]:
            st[k] = S["no_pose"]
            continue
        a = d["aabb"][u]
        if valid.any():
            gw = grid_world(a, d["Rd"][k, valid], d["td"][k, valid])
            share[k, valid] = share_in_image(d, gw, np.flatnonzero(valid))
            centre[k, valid] = gw[:, 13]
        vs, vp = d["vis_skel"][:, k], d["vis_plain"][:, k]
        sh = share[k]
        s = np.full(F, S["partly"], np.int8)
        nov = np.isnan(vs) & np.isnan(vp)
        s[(sh == 0) & nov] = S["out_of_view"]
        edge = (sh < IN_IMAGE) & ~((sh == 0) & nov)
        s[edge] = S["edge"]
        inimg = sh >= IN_IMAGE
        hid = np.isnan(vs) | (vs < HIDDEN)
        person = inimg & hid & ~np.isnan(vp) & (vp >= SEEN)
        seen = inimg & ~np.isnan(vs) & (vs >= SEEN)
        cov = inimg & hid & ~person
        s[seen] = S["seen"]
        s[cov] = S["covered"]
        s[person] = S["person"]
        s[~valid] = S["no_pose"]
        st[k] = s
    return st, share, centre


def rests(c):
    """Rest segmentation of one centre track [F,3] (NaN = no pose, bridged). Returns rest id per
    frame (-1 = moving or unknown) and the rests as (first, last) frames."""
    F = len(c)
    rid = -np.ones(F, int)
    out = []
    v = np.flatnonzero(~np.isnan(c[:, 0]))
    if len(v) == 0:
        return rid, out
    cv = c[v]
    i = 0
    while i < len(v):
        step = 256
        j = i
        while True:
            hi = min(len(v), j + step)
            far = np.linalg.norm(cv[j:hi] - cv[i], axis=1) >= REST_M
            if far.any():
                j = j + int(np.argmax(far))
                break
            j = hi
            if hi == len(v):
                break
            step *= 2
        # frames v[i] .. v[j-1] are within REST_M of v[i]
        if v[j - 1] - v[i] + 1 >= MIN_REST_FRAMES and j > i:
            out.append((int(v[i]), int(v[j - 1])))
            rid[v[i]:v[j - 1] + 1] = len(out) - 1
            i = j
        else:
            i += 1
    return rid, out


def ray_occluder(d, t, k_target, centre):
    """What lies between the camera and a thing's centre at frame t: ('inside', uid) when its centre
    is inside another object's box, else ('behind', uid) for the nearest box the ray enters first,
    else ('none', None)."""
    cam = d["cam"][t]
    best, inside = None, None
    uids, Rs, ts_, boxes = [], [], [], []
    for u in d["objects"]:
        if u == d["tracked"][k_target] or u not in d["aabb"]:
            continue
        if u in d["stat_pose"]:
            R, tt = d["stat_pose"][u]
        elif u in d["dyn_index"]:
            kk = d["dyn_index"][u]
            if np.isnan(d["td"][kk, t, 0]):
                continue
            R, tt = d["Rd"][kk, t], d["td"][kk, t]
        else:
            continue
        uids.append(u)
        Rs.append(R)
        ts_.append(tt)
        boxes.append(d["aabb"][u])
    if not uids:
        return "none", None
    Rs, ts_, boxes = np.array(Rs), np.array(ts_), np.array(boxes)
    p0 = np.einsum("nji,nj->ni", Rs, cam - ts_)
    p1 = np.einsum("nji,nj->ni", Rs, centre - ts_)
    lo, hi = boxes[:, [0, 2, 4]], boxes[:, [1, 3, 5]]
    # a box the camera stands in (a room-sized structure) neither holds nor hides anything
    cam_in = np.all((p0 >= lo) & (p0 <= hi), 1)
    ins = np.all((p1 >= lo) & (p1 <= hi), 1) & ~cam_in
    dvec = p1 - p0
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - p0) / dvec
        t2 = (hi - p0) / dvec
    tmin = np.nanmax(np.where(np.isnan(t1), -np.inf, np.minimum(t1, t2)), 1)
    tmax = np.nanmin(np.where(np.isnan(t1), np.inf, np.maximum(t1, t2)), 1)
    par = np.abs(dvec) < 1e-12
    outside_slab = np.any(par & ((p0 < lo) | (p0 > hi)), 1)
    hit = (tmin <= tmax) & (tmax > 0) & (tmin < 0.98) & ~outside_slab & ~ins & ~cam_in
    if ins.any():
        vols = np.prod(hi - lo, 1)
        j = np.flatnonzero(ins)[np.argmin(vols[ins])]
        inside = uids[j]
    if hit.any():
        j = np.flatnonzero(hit)[np.argmin(np.maximum(tmin[hit], 0))]
        best = uids[j]
    if inside is not None:
        return "inside", inside
    if best is not None:
        return "behind", best
    return "none", None


def mover(d, t, centre):
    """Which skeleton had a joint within TOUCH_M of the thing at frame t: 'wearer', 'other', or
    None; and the nearest joint's distance per skeleton."""
    best, who, dists = np.inf, None, {}
    for name, (sts, J) in d["skeletons"].items():
        i = int(np.clip(np.searchsorted(sts, d["ts"][t]), 0, len(sts) - 1))
        if abs(int(sts[i]) - int(d["ts"][t])) > 50_000_000:
            continue
        lo, hi = max(0, i - 6), min(len(sts), i + 7)       # +-50 ms at 120 Hz
        dist = float(np.nanmin(np.linalg.norm(J[lo:hi] - centre, axis=2)))
        dists[name] = round(dist, 3)
        if dist < best:
            best, who = dist, name
    if who is None or best > TOUCH_M:
        return None, dists
    return ("wearer" if who == d["wearer"] else "other"), dists


def events(d, st, share, centre):
    F = d["F"]
    gap_min = int(round(GAP_MIN_S * FPS))
    out = []
    moves = []
    jumps_total = 0
    d["dyn_index"] = {u: k for k, u in enumerate(d["tracked"])}
    dyn_set = set(d["dyn"])
    for k, u in enumerate(d["tracked"]):
        if u not in dyn_set:
            continue
        c = centre[k]
        valid = ~np.isnan(c[:, 0])
        vv = np.flatnonzero(valid)
        if len(vv) > 1:
            steps = np.linalg.norm(np.diff(c[vv], axis=0), axis=1)
            consecutive = np.diff(vv) == 1
            jumps_total += int(((steps > JUMP_M) & consecutive).sum())
        rid, rs = rests(c)
        name = d["objects"][u].get("instance_name")
        cat = d["objects"][u].get("category")
        # relocations: consecutive rests whose places differ by MOVED_M or more
        for r0, r1 in zip(rs, rs[1:]):
            p0 = np.nanmedian(c[r0[0]:r0[1] + 1], 0)
            p1 = np.nanmedian(c[r1[0]:r1[1] + 1], 0)
            if np.linalg.norm(p1 - p0) >= MOVED_M:
                seg = slice(r0[1] + 1, r1[0])
                vmax = np.nanmax(np.r_[d["vis_skel"][seg, k], 0.0])
                mv = {"object": name, "dist_m": round(float(np.linalg.norm(p1 - p0)), 3),
                      "max_vis_during": round(float(vmax), 3),
                      "known": bool((st[k, r0[0]:r0[1] + 1] == S["seen"]).any())}
                # the old place in view while the thing is away, until it comes back (any removal,
                # seen or not: the pool an in-frame cue such as route 8's reads)
                e0 = r0[1]
                after = np.arange(e0 + 1, F)
                if len(after) and not np.isnan(d["td"][k, e0, 0]):
                    oc = c[e0]
                    dd = np.linalg.norm(c[after] - oc, axis=1)
                    left = np.flatnonzero(dd >= MOVED_M)
                    if len(left):
                        back = np.flatnonzero((dd < MOVED_M) & (np.arange(len(after)) > left[0]))
                        stop = back[0] if len(back) else len(after)
                        away = after[left[0]:stop]
                        away = away[dd[left[0]:stop] >= MOVED_M]
                        og = grid_world(d["aabb"][u], d["Rd"][k, e0], d["td"][k, e0])
                        vac = away[share_in_image(d, og, away) >= IN_IMAGE] if len(away) else away
                        nxt = np.flatnonzero(st[k, e0 + 1:] == S["seen"])
                        nxt = e0 + 1 + nxt[0] if len(nxt) else F
                        mv["vacant_frames"] = int(len(vac))
                        mv["vacant_before_next_seen"] = int((vac < nxt).sum())
                        mv["vacant_runs"] = int(1 + (np.diff(vac) > 1).sum()) if len(vac) else 0
                        if KEEP_FRAMES:
                            ctl = np.arange(r0[0], r0[1] + 1)
                            mv["_vacant"], mv["_grid"], mv["_uid"] = vac.tolist(), og.tolist(), int(u)
                            mv["_control"] = ctl[share[k, ctl] >= IN_IMAGE].tolist()
                            mv["_next_seen"] = int(nxt)
                moves.append(mv)
        seen_idx = np.flatnonzero(st[k] == S["seen"])
        for j, a in enumerate(seen_idx):
            b = int(seen_idx[j + 1]) if j + 1 < len(seen_idx) else None
            end = b if b is not None else F
            if end - a - 1 < gap_min:
                continue
            ev = {"object": name, "uid": int(u), "category": cat, "last_seen_s": round(a / FPS, 2),
                  "unseen_s": round((end - a - 1) / FPS, 2), "next_seen": b is not None,
                  "states": {STATES[s]: int(n) for s, n in Counter(st[k, a + 1:end].tolist()).items()}}
            gap = np.arange(a + 1, end)
            if rid[a] < 0:
                ev["type"] = "seen_leaving"
                if b is not None:
                    ev["next_seen_moved_m"] = round(float(np.linalg.norm(c[b] - c[a])), 3)
                out.append(ev)
                continue
            Pc = c[a]
            Pgrid = grid_world(d["aabb"][u], d["Rd"][k, a], d["td"][k, a])
            disp = np.linalg.norm(c[gap] - Pc, axis=1)
            if not np.any(disp >= MOVED_M):
                ev["type"] = "stayed"
                ev["back_in_place"] = b is not None and float(np.linalg.norm(c[b] - Pc)) < MOVED_M
                ncov = int((st[k, gap] == S["covered"]).sum())
                nper = int((st[k, gap] == S["person"]).sum())
                noov = int((st[k, gap] == S["out_of_view"]).sum())
                ev["covered_frames"], ev["person_frames"], ev["out_of_view_frames"] = ncov, nper, noov
                if ncov >= COVER_MIN_FRAMES:
                    cf = gap[st[k, gap] == S["covered"]]
                    tm = int(cf[len(cf) // 2])
                    if KEEP_FRAMES:
                        ev["_covered"], ev["_k"] = cf.tolist(), k
                    kind, occ = ray_occluder(d, tm, k, c[tm])
                    ev["occluder"] = {"how": kind,
                                      "category": d["objects"].get(occ, {}).get("category") if occ else None,
                                      "movable": bool(occ in dyn_set) if occ else None,
                                      "occluder_moved_in_gap": bool(
                                          occ in dyn_set and np.nanmax(np.linalg.norm(
                                              centre[d["dyn_index"][occ], gap] - centre[d["dyn_index"][occ], a],
                                              axis=1)) >= MOVED_M) if occ else None}
                out.append(ev)
                continue
            t_leave = int(gap[np.argmax(disp >= REST_M)])
            t_away = int(gap[np.argmax(disp >= MOVED_M)])
            t_settle = end
            for t in range(t_away, end):
                if rid[t] >= 0 and np.linalg.norm(c[t] - Pc) >= MOVED_M:
                    t_settle = t
                    break
            mv = np.arange(t_leave, max(t_settle, t_leave + 1))
            vis_move = np.nan_to_num(d["vis_skel"][mv, k], nan=0.0)
            vmax = float(vis_move.max())
            vv2 = mv[valid[mv]]
            step_max = float(np.linalg.norm(np.diff(c[vv2], axis=0), axis=1).max()) if len(vv2) > 1 else 0.0
            ev["type"] = "moved_unseen" if vmax < HIDDEN else "moved_partly_seen"
            ev["max_vis_during_move"] = round(vmax, 3)
            ev["leave_s"] = round(t_leave / FPS, 2)
            ev["move_s"] = round((t_settle - t_leave) / FPS, 2)
            ev["max_disp_m"] = round(float(np.nanmax(disp)), 3)
            ev["jump"] = step_max > JUMP_M
            ev["state_at_leave"] = STATES[st[k, t_leave]]
            who, dists = mover(d, t_leave, c[t_leave])
            ev["mover"] = who
            ev["mover_joint_dist_m"] = dists
            ev["camera_dist_at_leave_m"] = round(float(np.linalg.norm(d["cam"][t_leave] - c[t_leave])), 2)
            if b is None:
                ev["outcome"] = "not_seen_again"
            else:
                db = float(np.linalg.norm(c[b] - Pc))
                ev["outcome"] = "seen_elsewhere" if db >= MOVED_M else "seen_back_in_place"
                ev["next_seen_at_rest"] = bool(rid[b] >= 0)
                ev["next_seen_dist_m"] = round(db, 3)
            away = gap[(gap >= t_away) & (disp >= MOVED_M)]
            if len(away):
                sh = share_in_image(d, Pgrid, away)
                vac = away[sh >= IN_IMAGE]
            else:
                vac = away
            ev["old_place_in_view_vacant_frames"] = int(len(vac))
            if KEEP_FRAMES:
                r0 = rs[rid[a]][0]
                ctl = np.arange(r0, a + 1)
                ev["_vacant"], ev["_grid"], ev["_k"] = vac.tolist(), Pgrid.tolist(), k
                ev["_control"] = ctl[share[k, ctl] >= IN_IMAGE].tolist()
            if len(vac):
                ev["old_place_first_in_view_after_last_seen_s"] = round((vac[0] - a) / FPS, 2)
                ev["old_place_in_view_runs"] = int(1 + (np.diff(vac) > 1).sum())
            out.append(ev)
    return out, moves, jumps_total


def run_seq(seq: Path, all_objects: bool = False) -> dict:
    d = load(seq, all_objects)
    st, share, centre = states(d)
    ev, moves, jumps = events(d, st, share, centre)
    F = d["F"]
    state_counts = {s: int((st == S[s]).sum()) for s in STATES}
    dyn_set = set(d["dyn"])
    dk = [k for k, u in enumerate(d["tracked"]) if u in dyn_set]
    res = {
        "sequence": seq.name, "frames": F, "duration_s": round(F / FPS, 1),
        "meta": {k: d["meta"].get(k) for k in ("scene", "is_multi_person", "num_skeletons", "concurrent_sequence",
                                                "serial", "dataset_version")},
        "calibration": {"P_1408": [float(x) for x in d["P"]], **d["spread"]},
        "info": d["info"], "skeletons": sorted(d["skeletons"]), "wearer_skeleton": d["wearer"],
        "objects": len(d["objects"]), "movable": len(d["dyn"]),
        "movable_ever_seen": int(sum((st[k] == S["seen"]).any() for k in dk)),
        "movable_frames_without_pose": int(sum((st[k] == S["no_pose"]).sum() for k in dk)),
        "pose_jumps": jumps,
        "object_frame_states": state_counts,
        "relocations": moves,
        "events": ev,
    }
    return res


# ---------------------------------------------------------------------------------------------
# totals

def summarise(results, detail: bool) -> dict:
    """Totals over a list of per-sequence results; `detail` adds distributions and breakdowns."""
    c = Counter()
    units = defaultdict(set)
    durations = defaultdict(list)
    breakdown = defaultdict(Counter)
    for r in results:
        unit = r["_unit"]
        grp = "two_person" if r["meta"].get("is_multi_person") else "one_person"
        c["sequences"] += 1
        c[f"sequences_{grp}"] += 1
        c["minutes"] += r["duration_s"] / 60
        c["relocations"] += len(r["relocations"])
        c["relocations_unseen"] += sum(1 for m in r["relocations"] if m["max_vis_during"] < HIDDEN)
        for m in r["relocations"]:
            if m.get("known") and m.get("vacant_frames", 0) > 0:
                kk = "relocations_known/old_place_in_view_vacant"
                for key in (kk, kk + ("/move_unseen" if m["max_vis_during"] < HIDDEN else "/move_seen")):
                    c[key] += 1
                    c[f"{key}@{grp}"] += 1
                    units[key].add(unit)
                if detail:
                    c["frames/relocation_old_place_in_view_vacant"] += m["vacant_frames"]
        c["movable_frames_without_pose"] += r["movable_frames_without_pose"]
        c["pose_jumps"] += r["pose_jumps"]
        for e in r["events"]:
            keys = []
            t = e["type"]
            if t in ("moved_unseen", "moved_partly_seen"):
                tag = t + ("_jump" if e.get("jump") else "")
                keys.append(tag)
                if not e.get("jump"):
                    keys.append(f"{t}/{e['outcome']}")
                    if e["old_place_in_view_vacant_frames"] > 0:
                        keys.append(f"{t}/old_place_in_view_vacant")
                        if e["outcome"] == "seen_elsewhere":
                            keys.append(f"{t}/old_place_in_view_vacant_and_seen_elsewhere")
                    keys.append(f"{t}/mover_{e.get('mover')}")
            elif t == "stayed":
                keys.append("stayed")
                if e.get("back_in_place"):
                    keys.append("stayed/back_in_place")
                if e["covered_frames"] >= COVER_MIN_FRAMES:
                    keys.append("stayed/covered")
                    occ = e.get("occluder") or {}
                    keys.append(f"stayed/covered/{occ.get('how')}")
                    if occ.get("movable"):
                        keys.append("stayed/covered/by_movable")
                    if occ.get("occluder_moved_in_gap"):
                        keys.append("stayed/covered/by_thing_moved_there")
                    if e.get("back_in_place"):
                        keys.append("stayed/covered/then_seen_in_place")
                if e["person_frames"] >= COVER_MIN_FRAMES:
                    keys.append("stayed/covered_by_person")
                if e["out_of_view_frames"] >= GAP_MIN_S * FPS and e.get("back_in_place"):
                    keys.append("stayed/out_of_view_then_seen_in_place")
            else:
                keys.append(t)
            for kk in keys:
                c[kk] += 1
                c[f"{kk}@{grp}"] += 1
                units[kk].add(unit)
            if detail:
                for kk in keys:
                    durations[kk].append(e["unseen_s"])
                    breakdown[kk][r["_activity"]] += 1
        if detail:
            for e in r["events"]:
                if e["type"] == "stayed":
                    c["frames/hidden_in_place_covered"] += e["covered_frames"]
                if e["type"] in ("moved_unseen", "moved_partly_seen") and not e.get("jump"):
                    c["frames/old_place_in_view_vacant"] += e["old_place_in_view_vacant_frames"]
    out = {"totals": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in sorted(c.items())},
           "units_with": {k: len(v) for k, v in sorted(units.items())}}
    if detail:
        out["unseen_s_quantiles_10_50_90"] = {k: [round(float(q), 1) for q in np.quantile(v, [.1, .5, .9])]
                                              for k, v in sorted(durations.items()) if v}
        out["by_activity"] = {k: dict(v) for k, v in sorted(breakdown.items())}
    return out


def total(split_path, results_dir, out_dir):
    split = json.load(open(split_path, encoding="utf-8"))["sequences"]
    import re
    pat = re.compile(r"[A-Za-z]+_release_(.+)_seq\d+")
    shares = defaultdict(list)
    missing = []
    for name, v in split.items():
        p = Path(results_dir) / f"{name}.json"
        if not p.exists():
            missing.append(name)
            continue
        r = json.load(open(p, encoding="utf-8"))
        r["_unit"] = v["unit"]
        m = pat.match(name)
        r["_activity"] = m.group(1) if m else "?"
        shares[v["share"]].append(r)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    dev = summarise(shares["development"], detail=True)
    dev["missing"] = [n for n in missing if split[n]["share"] == "development"]
    rd = summarise(shares["reading"], detail=False)
    rd["missing"] = sum(1 for n in missing if split[n]["share"] == "reading")
    (Path(out_dir) / "development_totals.json").write_text(json.dumps(dev, indent=1))
    (Path(out_dir) / "reading_totals.json").write_text(json.dumps(rd, indent=1))
    return dev, rd


def main():
    if sys.argv[1] == "seq":
        res = run_seq(Path(sys.argv[2]), all_objects="--all-objects" in sys.argv)
        Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
        Path(sys.argv[3]).write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps({k: res[k] for k in ("sequence", "frames", "movable", "movable_ever_seen",
                                              "object_frame_states", "pose_jumps")}, default=float))
    elif sys.argv[1] == "total":
        total(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
