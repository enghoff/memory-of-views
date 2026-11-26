"""Route 8 on real video (docs/route-support-real.md): the machine-side extraction pass over Aria
Digital Twin's *development* share -- which frames the study reads, their labels from ADT's rendered
twin, and the frames themselves rectified to a pinhole camera.

Runs on a rented AWS machine with projectaria-tools 2.4.0, started by the project's machine driver
(not shipped), never on the held-out share (the driver refuses any sequence the
split does not put in development):
  python -I support_real_extract.py <code_dir> <work_dir> <urls.json> <split.json> <workers>

Per development sequence, fetched from Meta's addresses and deleted once read: the ground truth,
the online calibration, the rendered depth and instance masks (the versions with the people's
bodies where the sequence has them) and the raw recording's RGB stream.

**Units.** Two kinds of event, from the census's own definitions (experiments/adt_census.py):

- *removal*: a movable thing seen resting at a place (a rest of the census's: within 2 cm for at
  least half a second, seen at least once), then moved 10 cm or more; its *old place* is its box at
  the rest's last frame. Its *lifting frame* L is the last frame of that rest on which it was seen
  (half or more of its box grid in the image and half or more of it visible). Test frames: the
  frames after it left, before it came back, with the old box grid half or more in the image
  (the census's "old place in view while vacant"); up to N_LABEL of them, evenly spaced, are
  labelled by `place_state`, and of those labelled *empty* up to N_POS are kept as **removed**
  frames, evenly spaced; up to N_NOT_FREE labelled *not free* and N_REPLACED labelled *replaced*
  are kept for reporting. One **visible** frame, the thing still at rest there and seen at least
  VIS_GAP frames before L, is kept for reporting.
- *covered*: a thing seen at rest at frame a (= L), then unseen for at least a second while it
  stayed within 10 cm, and covered (half or more of its box grid in the image, under 5% visible)
  on at least 15 frames of that stretch: up to N_NEG covered frames, evenly spaced, are kept as
  **covered** frames; and the frame it is next seen in place, as **visible**.

**The label of a vacant frame** (`place_state`, on the rendered twin at full fisheye resolution).
The census's test (adt_census_depth.footprint_eval) asked that 80% of the old box's 3x3x3 grid be
free -- the rendered surface no nearer than the point less 3 cm -- and that no pixel of the thing
itself lie inside the box's outline. Its review found the blind spot: a *different* thin or open
thing put on the place reads empty. Here every pixel of a movable thing inside the outline is
lifted to 3D with the rendered depth, and the place is *occupied* when OCC_MIN_PX or more such
points (and at least OCC_SHARE of the outline) lie inside the old box, raised OCC_LIFT_M above its
lowest corner so that the support it stood on (a table, a tray) does not count:
  own       the thing's own pixels inside the outline (the census's veto);
  replaced  another movable thing occupies the old box;
  empty     neither, and the grid 80% free;
  not_free  neither, but something nearer hides the place (a person, a cover, furniture).
The known-broken control (`plant`): on every frame labelled empty, a thin strip of a fake
movable thing is pasted into the rendered masks and depth 1.5 cm above the old box's bottom, inside
its footprint; `place_state` must then say *replaced*, and the census's test is read beside it.

**Frames.** Each frame the units read (L, test and visible frames) is rectified from the fisheye
to a SIZE x SIZE pinhole of focal FOCAL (90 degrees across), turned upright (the RGB sensor is
mounted on its side), by the census's projection (`adt_census.fisheye624_project`): RGB bilinear,
rendered depth nearest (z-depth, unchanged by the rotation about the optical axis), and at L the
thing's own mask nearest. Poses are ADT's ground-truth trajectory, given as camera-to-world for
the rectified camera; the world's up is minus the trajectory's gravity.

Output, one unit folder a sequence under <work_dir>/out/units/<seq>/ (DONE written last):
  frames.npz   idx (n,) frame numbers; c2w (n, 4, 4); rgb (concatenated JPEGs, q95) and rgb_off
               (n + 1,); depth_mm (n, SIZE, SIZE) uint16, 0 where the fisheye has no pixel or no
               depth; mask_key (m, 2) [frame, uid] and mask_bits (m, SIZE * SIZE / 8) packed
  units.json   the units' rows and the sequence's record (renders used, time offsets, counts)
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(sys.argv[1]) if __name__ in ("__main__", "__mp_main__") and len(sys.argv) > 5 else Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import adt_census as A  # noqa: E402

SIZE = 512
FOCAL = 256.0                  # px: 90 degrees across
R_ROT = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # upright ray -> sensor ray (cv2 90 cw)
N_LABEL = 8                    # vacant frames labelled per removal
N_POS = 3                      # removed (empty) frames kept per removal
N_NOT_FREE = 1
N_REPLACED = 2
N_NEG = 3                      # covered frames kept per covered stretch
VIS_GAP = 30                   # frames: a visible control at least this far before L
EMPTY_TOL_M = 0.03             # the census's
EMPTY_SHARE = 0.8              # the census's
OCC_LIFT_M = 0.005             # an occupying point lies this far above the old box's lowest corner
OCC_MARGIN_M = 0.01            # and inside the box widened by this on every side
OCC_MIN_PX = 10
OCC_SHARE = 0.0005
OCC_TOP_M = 0.30
PLANT_LIFT_M = 0.015
PLANT_UID = (1 << 62) + 12345  # a fake movable thing
JPEG_Q = 95
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) research-download/1.0"}
GROUPS = ("main_groundtruth", "mps_slam_calibration", "depth", "segmentation", "main_vrs")
WANTED = (("depth_images_with_skeleton.vrs", "depth_images.vrs"),
          ("segmentations_with_skeleton.vrs", "segmentations.vrs"))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------------------------------------
# cameras

def K_pin() -> np.ndarray:
    c = SIZE / 2.0
    return np.array([[FOCAL, 0.0, c], [0.0, FOCAL, c], [0.0, 0.0, 1.0]])


def rect_map(P) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each pinhole pixel (centre at index + 0.5), the fisheye pixel it reads (map_x, map_y,
    float32, cv2's convention) and whether the fisheye holds it (the census's `in_image`)."""
    K = K_pin()
    j, i = np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5)
    d = np.stack([(j - K[0, 2]) / K[0, 0], (i - K[1, 2]) / K[1, 1], np.ones_like(j)], -1)
    da = d @ R_ROT.T
    uv = A.fisheye624_project(da.reshape(-1, 3), P).reshape(SIZE, SIZE, 2)
    ok = A.in_image(da.reshape(-1, 3), P).reshape(SIZE, SIZE)
    return uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32), ok


def c2w_pin(d, t: int) -> np.ndarray:
    """Camera-to-world of the upright pinhole at frame t (ADT's ground-truth trajectory)."""
    R_wc = d["R_cw"][t].T
    out = np.eye(4)
    out[:3, :3] = R_wc @ R_ROT
    out[:3, 3] = d["cam"][t]
    return out


def fisheye_unproject(uv: np.ndarray, P, iters: int = 12) -> np.ndarray:
    """Rays (N, 3) with z = 1 whose projection is `uv` (N, 2), by Gauss-Newton on the census's
    model from the equidistant guess."""
    uv = np.asarray(uv, float)
    f, cx, cy = P[0], P[1], P[2]
    du, dv = uv[:, 0] - cx, uv[:, 1] - cy
    rd = np.hypot(du, dv)
    th = rd / f
    s = np.where(rd > 1e-9, np.tan(np.clip(th, 0, 1.45)) / np.maximum(rd, 1e-9), 1.0 / f)
    ab = np.stack([du * s, dv * s], 1)
    eps = 1e-6
    for _ in range(iters):
        p = A.fisheye624_project(np.c_[ab, np.ones(len(ab))], P)
        r = p - uv
        Ja = (A.fisheye624_project(np.c_[ab + [eps, 0], np.ones(len(ab))], P) - p) / eps
        Jb = (A.fisheye624_project(np.c_[ab + [0, eps], np.ones(len(ab))], P) - p) / eps
        det = Ja[:, 0] * Jb[:, 1] - Jb[:, 0] * Ja[:, 1]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        da = (Jb[:, 1] * r[:, 0] - Jb[:, 0] * r[:, 1]) / det
        db = (-Ja[:, 1] * r[:, 0] + Ja[:, 0] * r[:, 1]) / det
        ab = ab - np.stack([da, db], 1)
    return np.c_[ab, np.ones(len(ab))]


# ---------------------------------------------------------------------------------------------
# the label of a vacant frame

def outline(d, t, grid) -> tuple | None:
    """The old box grid at frame t: (in-image pixel u, v, camera z of those grid points, and the
    filled outline (H, W) bool), or None when under half of it projects into the image."""
    import cv2
    pc = (d["R_cw"][t] @ np.asarray(grid).T).T + d["t_cw"][t]
    ok = A.in_image(pc, d["P"])
    if ok.sum() < A.IN_IMAGE * len(pc):
        return None
    uv = A.fisheye624_project(pc[ok], d["P"])
    u = np.clip(uv[:, 0].astype(int), 0, A.W - 1)
    v = np.clip(uv[:, 1].astype(int), 0, A.H - 1)
    mask = np.zeros((A.H, A.W), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.stack([u, v], 1).astype(np.int32)), 1)
    return u, v, pc[ok, 2], mask.astype(bool)


def box_local(pts_w, R, t):
    return (np.asarray(pts_w) - t) @ R


def _world(d, t, pix_v, pix_u, depth_m):
    rays = fisheye_unproject(np.stack([pix_u + 0.5, pix_v + 0.5], 1), d["P"])
    pc = rays * depth_m[:, None]
    return (pc - d["t_cw"][t]) @ d["R_cw"][t]          # camera -> world: R_cw^T (pc - t_cw)


class Column:
    """The column over the old box's horizontal footprint (widened OCC_MARGIN_M), and the support's
    height at the place: the lower quartile of the heights of the rendered *support* inside the
    column within 3 cm of the box's lowest corner, measured on the frame (the box's own bottom is a
    fit to the thing and may sit a centimetre or two off the surface it rested on). Support pixels
    are those of fixed structure and of the thing's own supporter (a tray it stood on), never those
    of another movable thing, so that something put on the place cannot become its own support;
    the box's lowest corner where fewer than 10 such points show."""

    def __init__(self, d, t, box, mask, dep, up, seg=None, movable=(), supporter=None):
        import cv2
        aabb, R, tb = box
        self.up = up
        corners = A.grid_world(aabb, R, tb)
        hc = corners @ up
        self.h0 = float(hc.min())
        self.top_rel = max(OCC_TOP_M, float(np.ptp(hc)) + 0.02)
        e1 = np.cross(up, [1.0, 0.0, 0.0] if abs(up[0]) < 0.9 else [0.0, 0.0, 1.0])
        self.E = np.stack([e1 / np.linalg.norm(e1), np.cross(up, e1 / np.linalg.norm(e1))], 1)
        self.hull = cv2.convexHull((corners @ self.E).astype(np.float32))
        vv, uu = np.nonzero(mask)
        step = max(1, len(vv) // 4000)
        vv, uu = vv[::step], uu[::step]
        dm = dep[vv, uu] / 1000.0
        ok = dm > 0
        if seg is not None:
            ids = seg[vv, uu].astype(np.uint64)
            other = np.isin(ids, np.array(sorted(movable), dtype=np.uint64))
            if supporter is not None:
                other &= ids != np.uint64(supporter)
            ok &= ~other
        hs = self.h0
        if ok.sum():
            pw = _world(d, t, vv[ok], uu[ok], dm[ok])
            h = pw @ up
            sel = self.inside_xy(pw) & (np.abs(h - self.h0) <= 0.03)
            if sel.sum() >= 10:
                hs = float(np.percentile(h[sel], 25))     # the lower quartile: a thin thing on the place cannot lift it
        self.hs = hs

    def inside_xy(self, pw) -> np.ndarray:
        import cv2
        xy = pw @ self.E
        return np.array([cv2.pointPolygonTest(self.hull, (float(x), float(y)), True) >= -OCC_MARGIN_M
                         for x, y in xy], bool)

    def occupied(self, pw) -> np.ndarray:
        h = pw @ self.up
        return self.inside_xy(pw) & (h > self.hs + OCC_LIFT_M) & (h < self.hs + self.top_rel)


def place_state(d, t, grid, box, uid, dep, seg, movable: set, up, supporter=None) -> dict:
    """The vacant frame's label (module docstring) from rendered depth `dep` (mm) and masks `seg`:
    a movable thing's pixel inside the old outline occupies the place when its surface point lies in
    the column over the old footprint, more than OCC_LIFT_M above the support's measured height and
    under OCC_TOP_M (or the old box's height) above it. A column, not the old box: what is put on a
    place need not fit the old thing's box, and a box tilted on its support or fitted loosely has
    its bottom off the surface (the box version missed the planted thin thing on 17% of development
    frames, mostly plates, pans and large carts). The thing's own supporter (a tray it stood on,
    `supporter`) neither occupies the place nor is excluded from its support."""
    ol = outline(d, t, grid)
    if ol is None:
        return {"state": "out_of_view"}
    u, v, z, mask = ol
    free = (dep[v, u] / 1000.0 >= z - EMPTY_TOL_M) & (seg[v, u].astype(np.uint64) != np.uint64(uid))
    free_share = float(free.mean())
    vv, uu = np.nonzero(mask)
    ids = seg[vv, uu].astype(np.uint64)
    n_out = int(len(vv))
    own = int((ids == np.uint64(uid)).sum())
    mov = np.isin(ids, np.array(sorted(movable), dtype=np.uint64)) & (ids != np.uint64(uid))
    if supporter is not None:
        mov &= ids != np.uint64(supporter)
    other = 0
    col = Column(d, t, box, mask, dep, up, seg, movable, supporter)
    if mov.any():
        dm = dep[vv[mov], uu[mov]] / 1000.0
        okd = dm > 0
        if okd.any():
            other = int(col.occupied(_world(d, t, vv[mov][okd], uu[mov][okd], dm[okd])).sum())
    if own > 0:
        state = "own"
    elif other >= max(OCC_MIN_PX, OCC_SHARE * n_out):
        state = "replaced"
    elif free_share >= EMPTY_SHARE:
        state = "empty"
    else:
        state = "not_free"
    return {"state": state, "free_share": round(free_share, 3), "own_px": own, "other_px": other,
            "outline_px": n_out, "support_dh": round(col.hs - col.h0, 4)}


def census_state(d, t, grid, uid, dep, seg) -> str:
    """The census's own test (adt_census_depth.footprint_eval), for comparison."""
    ol = outline(d, t, grid)
    if ol is None:
        return "out_of_view"
    u, v, z, mask = ol
    free = (dep[v, u] / 1000.0 >= z - EMPTY_TOL_M) & (seg[v, u].astype(np.uint64) != np.uint64(uid))
    own = int((seg[mask].astype(np.uint64) == np.uint64(uid)).sum())
    return "empty" if free.mean() >= EMPTY_SHARE and own == 0 else "occupied_or_covered"


def plant(d, t, grid, box, dep, seg, up, movable=(), supporter=None):
    """The known-broken control: (depth, masks, pixels planted) with a thin flat thing of a fake
    movable id -- 1 cm wide, 60% of the old box's longer horizontal side long, lying PLANT_LIFT_M
    above the box's bottom through its footprint's centre, like a fork or a pen put on the place --
    projected into the rendered depth and masks wherever it would be in front of what is rendered
    (its height above the support's measured height, `Column`);
    None when fewer than 2 * OCC_MIN_PX pixels could be planted."""
    ol = outline(d, t, grid)
    if ol is None:
        return None
    aabb, R, tb = box
    pts = A.grid_world(aabb, R, tb)
    h0 = Column(d, t, box, ol[3], dep, up, seg, movable, supporter).hs     # the support's measured height
    ext = (aabb[[1, 3, 5]] - aabb[[0, 2, 4]]) / 2.0
    axes = [R[:, i] for i in range(3)]
    horiz = sorted(range(3), key=lambda i: abs(float(axes[i] @ up)))[:2]
    hl = []
    for i in horiz:
        a = axes[i] - (axes[i] @ up) * up
        n = float(np.linalg.norm(a))
        hl.append((a / max(n, 1e-9), ext[i] * n))
    (a1, e1), (a2, _) = sorted(hl, key=lambda x: -x[1])
    c = pts.mean(0)
    c = c + (h0 + PLANT_LIFT_M - float(c @ up)) * up
    s, w = np.meshgrid(np.linspace(-0.6 * e1, 0.6 * e1, 240), np.linspace(-0.005, 0.005, 9))
    pw = c + s.reshape(-1, 1) * a1 + w.reshape(-1, 1) * a2
    pc = (d["R_cw"][t] @ pw.T).T + d["t_cw"][t]
    okp = A.in_image(pc, d["P"])
    uv = A.fisheye624_project(pc[okp], d["P"])
    u = np.clip(uv[:, 0].astype(int), 0, A.W - 1)
    v = np.clip(uv[:, 1].astype(int), 0, A.H - 1)
    z = pc[okp, 2]
    order = np.argsort(-z)                  # the nearest point last, so it wins its pixel
    dep2, seg2 = dep.copy(), seg.copy()
    cur = dep[v, u] / 1000.0
    front = (cur <= 0) | (z < cur - 0.002)
    u, v, z, front = u[order], v[order], z[order], front[order]
    dep2[v[front], u[front]] = np.round(z[front] * 1000.0).astype(dep.dtype)
    seg2[v[front], u[front]] = PLANT_UID
    n = int(len({(a, b) for a, b in zip(u[front].tolist(), v[front].tolist())}))
    if n < 2 * OCC_MIN_PX:
        return None
    return dep2, seg2, n


# ---------------------------------------------------------------------------------------------
# reading the recordings

class Streams:
    """The raw recording's RGB and the rendered depth and masks, read by device time."""

    def __init__(self, seq_dir: Path, rgb: bool = True):
        from projectaria_tools.core import data_provider
        from projectaria_tools.core.stream_id import StreamId
        self.which, self.p = {}, {}
        if rgb:
            vrs = sorted(seq_dir.glob("*main_recording.vrs")) or sorted(seq_dir.glob("video.vrs"))
            if not vrs:
                raise FileNotFoundError("no raw recording")
            self.which["rgb"] = vrs[0].name
            self.p["rgb"] = (data_provider.create_vrs_data_provider(str(vrs[0])), StreamId("214-1"))
        for kind, names, sid in (("depth", WANTED[0], "345-1"), ("seg", WANTED[1], "400-1")):
            path = next((seq_dir / n for n in names if (seq_dir / n).exists()), None)
            if path is None:
                raise FileNotFoundError(f"no {kind} recording")
            self.which[kind] = path.name
            self.p[kind] = (data_provider.create_vrs_data_provider(str(path)), StreamId(sid))
        self.max_dt = {"rgb": 0, "depth": 0, "seg": 0}

    def at(self, kind, ts_ns):
        from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
        prov, sid = self.p[kind]
        img, rec = prov.get_image_data_by_time_ns(sid, int(ts_ns), TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
        dt = abs(int(rec.capture_timestamp_ns) - int(ts_ns))
        self.max_dt[kind] = max(self.max_dt[kind], dt)
        return img.to_numpy_array(), dt


# ---------------------------------------------------------------------------------------------
# units

def even(frames, n):
    frames = list(frames)
    if len(frames) <= n:
        return frames
    return [frames[int(round(i))] for i in np.linspace(0, len(frames) - 1, n)]


def unit_events(d, st, share, centre) -> tuple[list, list]:
    """(removals, covered) with their frames (module docstring), from the census's rests."""
    F = d["F"]
    S = A.S
    removals, covered = [], []
    dyn = set(d["dyn"])
    gap_min = int(round(A.GAP_MIN_S * A.FPS))
    for k, u in enumerate(d["tracked"]):
        if u not in dyn or u not in d["aabb"]:
            continue
        c = centre[k]
        rid, rs = A.rests(c)
        name = d["objects"][u].get("instance_name")
        cat = d["objects"][u].get("category")
        for r0, r1 in zip(rs, rs[1:]):
            p0 = np.nanmedian(c[r0[0]:r0[1] + 1], 0)
            p1 = np.nanmedian(c[r1[0]:r1[1] + 1], 0)
            if np.linalg.norm(p1 - p0) < A.MOVED_M:
                continue
            rest = np.arange(r0[0], r0[1] + 1)
            seen = rest[st[k, rest] == S["seen"]]
            if not len(seen):
                continue
            L = int(seen[-1])
            e0 = r0[1]
            if np.isnan(d["td"][k, e0, 0]):
                continue
            after = np.arange(e0 + 1, F)
            oc = c[e0]
            dd = np.linalg.norm(c[after] - oc, axis=1)
            left = np.flatnonzero(dd >= A.MOVED_M)
            if not len(left):
                continue
            back = np.flatnonzero((dd < A.MOVED_M) & (np.arange(len(after)) > left[0]))
            stop = back[0] if len(back) else len(after)
            away = after[left[0]:stop]
            away = away[dd[left[0]:stop] >= A.MOVED_M]
            og = A.grid_world(d["aabb"][u], d["Rd"][k, e0], d["td"][k, e0])
            vac = away[A.share_in_image(d, og, away) >= A.IN_IMAGE] if len(away) else away
            if not len(vac):
                continue
            vis_c = seen[(seen <= L - VIS_GAP) & (share[k, seen] >= A.IN_IMAGE)]
            removals.append({"uid": int(u), "k": k, "object": name, "category": cat, "L": L, "e0": int(e0),
                             "grid": og, "box": (d["aabb"][u], d["Rd"][k, e0], d["td"][k, e0]),
                             "vacant": vac.tolist(), "visible": [int(vis_c[len(vis_c) // 2])] if len(vis_c) else [],
                             "dist_m": round(float(np.linalg.norm(p1 - p0)), 3),
                             "max_vis_during": round(float(np.nanmax(np.r_[d["vis_skel"][r0[1] + 1:r1[0], k], 0.0])), 3)})
        seen_idx = np.flatnonzero(st[k] == S["seen"])
        for j, a in enumerate(seen_idx):
            b = int(seen_idx[j + 1]) if j + 1 < len(seen_idx) else None
            end = b if b is not None else F
            if end - a - 1 < gap_min or rid[a] < 0:
                continue
            gap = np.arange(a + 1, end)
            disp = np.linalg.norm(c[gap] - c[a], axis=1)
            if np.any(disp >= A.MOVED_M):
                continue
            cf = gap[st[k, gap] == S["covered"]]
            if len(cf) < A.COVER_MIN_FRAMES or np.isnan(d["td"][k, a, 0]):
                continue
            back_in_place = b is not None and float(np.linalg.norm(c[b] - c[a])) < A.MOVED_M
            covered.append({"uid": int(u), "k": k, "object": name, "category": cat, "L": int(a),
                            "grid": A.grid_world(d["aabb"][u], d["Rd"][k, a], d["td"][k, a]),
                            "box": (d["aabb"][u], d["Rd"][k, a], d["td"][k, a]),
                            "covered": even(cf.tolist(), N_NEG),
                            "visible": [b] if back_in_place else []})
    return removals, covered


def body_height(box, up) -> float:
    pts = A.grid_world(*box)
    return float(np.ptp(pts @ up))


def supporter(d, box, uid, f, up) -> dict:
    """What the thing rests on at frame f, from the twin's boxes: a probe 1 cm and 3 cm below the
    centre of its box's bottom lies inside another object's box (static, or movable at its pose at
    f), the smallest such box naming it; or the bottom is within 3 cm of the floor (the lowest
    static box's bottom). {"on": category or "floor" or None, "uid", "height_m" (the bottom above
    the floor)}. None: held in a hand or hung, not resting on a support."""
    pts = A.grid_world(*box)
    h0 = float((pts @ up).min())
    c = pts.mean(0)
    b = c + (h0 - float(c @ up)) * up
    probes = np.stack([b - 0.01 * up, b - 0.03 * up])
    floor = min(float((A.grid_world(d["aabb"][u], *d["stat_pose"][u]) @ up).min())
                for u in d["stat_pose"] if u in d["aabb"])
    best, best_vol = None, np.inf
    dyn_k = {u: k for k, u in enumerate(d["tracked"])}
    for u, ob in d["objects"].items():
        if u == uid or u not in d["aabb"]:
            continue
        if u in d["stat_pose"]:
            R, t = d["stat_pose"][u]
        elif u in dyn_k and not np.isnan(d["td"][dyn_k[u], f, 0]):
            R, t = d["Rd"][dyn_k[u], f], d["td"][dyn_k[u], f]
        else:
            continue
        a = d["aabb"][u]
        cl = box_local(d["cam"][f][None], R, t)[0]
        if np.all((cl >= a[[0, 2, 4]]) & (cl <= a[[1, 3, 5]])):      # a room-sized box holds the eye too
            continue
        loc = box_local(probes, R, t)
        if np.any(np.all((loc >= a[[0, 2, 4]]) & (loc <= a[[1, 3, 5]]), 1)):
            vol = float(np.prod(a[[1, 3, 5]] - a[[0, 2, 4]]))
            if vol < best_vol:
                best, best_vol = u, vol
    height = round(h0 - floor, 3)
    if best is not None:
        return {"on": d["objects"][best].get("category"), "uid": int(best), "height_m": height}
    if h0 - floor < 0.03:
        return {"on": "floor", "uid": None, "height_m": height}
    return {"on": None, "uid": None, "height_m": height}


def run_seq(seq_dir: Path, seq: str, session_unit: str, out_dir: Path) -> dict:
    import cv2
    t0 = time.time()
    A.KEEP_FRAMES = True
    d = A.load(seq_dir)
    st, share, centre = A.states(d)
    tr = __import__("pandas").read_csv(seq_dir / "aria_trajectory.csv")
    g = tr[["gravity_x_world", "gravity_y_world", "gravity_z_world"]].to_numpy(float)
    g = np.nanmedian(g, 0)
    up = -g / np.linalg.norm(g)
    removals, covered = unit_events(d, st, share, centre)
    S = Streams(seq_dir)
    movable = set(d["dyn"]) | {PLANT_UID}
    rows = []
    need: dict = {}          # frame -> set of uids whose mask is wanted (empty set: the frame only)

    def want(f, uid=None):
        need.setdefault(int(f), set())
        if uid is not None:
            need[int(f)].add(int(uid))

    def cam_rows(f):
        return {"frame": int(f)}

    # removals: label the vacant frames first (rendered depth and masks at full resolution)
    labelled = {"tested": 0, "empty": 0, "own": 0, "replaced": 0, "not_free": 0,
                "plant_tested": 0, "plant_replaced": 0, "plant_census_empty": 0, "census_empty_on_empty": 0}
    for ri, r in enumerate(removals):
        tests = []
        sup = supporter(d, r["box"], r["uid"], r["L"], up)
        for f in even(r["vacant"], N_LABEL):
            dep, _ = S.at("depth", d["ts"][f])
            seg, _ = S.at("seg", d["ts"][f])
            ps = place_state(d, f, r["grid"], r["box"], r["uid"], dep, seg, movable, up, sup["uid"])
            if ps["state"] == "out_of_view":
                continue
            labelled["tested"] += 1
            labelled[ps["state"]] += 1
            ps["census"] = census_state(d, f, r["grid"], r["uid"], dep, seg)
            if ps["state"] == "empty":
                labelled["census_empty_on_empty"] += int(ps["census"] == "empty")
                pl = plant(d, f, r["grid"], r["box"], dep, seg, up, movable, sup["uid"])
                if pl is not None:
                    dep2, seg2, n_pl = pl
                    labelled["plant_tested"] += 1
                    ps2 = place_state(d, f, r["grid"], r["box"], r["uid"], dep2, seg2, movable, up, sup["uid"])
                    ps["plant"] = {"px": n_pl, "state": ps2["state"],
                                   "census": census_state(d, f, r["grid"], r["uid"], dep2, seg2)}
                    labelled["plant_replaced"] += int(ps2["state"] == "replaced")
                    labelled["plant_census_empty"] += int(ps["plant"]["census"] == "empty")
            tests.append((f, ps))
        keep = []
        for state, n, lab in (("empty", N_POS, "removed"), ("not_free", N_NOT_FREE, "not_free"),
                              ("replaced", N_REPLACED, "replaced")):
            fs = [f for f, ps in tests if ps["state"] == state]
            for f in even(fs, n):
                keep.append((f, lab, dict(next(ps for ff, ps in tests if ff == f))))
        for f in r["visible"]:
            keep.append((f, "visible", {}))
        if not keep:
            continue
        want(r["L"], r["uid"])
        aabb, R, tb = r["box"]
        for f, lab, ps in keep:
            want(f)
            rows.append({"seq": seq, "session_unit": session_unit, "event": f"r{ri}", "kind": "removal",
                         "label": lab, "uid": r["uid"], "object": r["object"], "category": r["category"],
                         "L": r["L"], "t": int(f), "box_aabb": aabb.tolist(), "box_R": R.tolist(), "box_t": tb.tolist(),
                         "height_m": round(body_height(r["box"], up), 3), "dist_m": r["dist_m"],
                         "max_vis_during": r["max_vis_during"], "vis_at_t": None if np.isnan(d["vis_skel"][f, r["k"]])
                         else float(d["vis_skel"][f, r["k"]]), "support": sup, "label_detail": ps})
    for ci, c in enumerate(covered):
        want(c["L"], c["uid"])
        aabb, R, tb = c["box"]
        sup = supporter(d, c["box"], c["uid"], c["L"], up)
        for f, lab in [(f, "covered") for f in c["covered"]] + [(f, "visible") for f in c["visible"]]:
            want(f)
            rows.append({"seq": seq, "session_unit": session_unit, "event": f"c{ci}", "kind": "covered",
                         "label": lab, "uid": c["uid"], "object": c["object"], "category": c["category"],
                         "L": c["L"], "t": int(f), "box_aabb": aabb.tolist(), "box_R": R.tolist(), "box_t": tb.tolist(),
                         "height_m": round(body_height(c["box"], up), 3),
                         "vis_at_t": None if np.isnan(d["vis_skel"][f, c["k"]]) else float(d["vis_skel"][f, c["k"]]),
                         "state_at_t": A.STATES[int(st[c["k"], f])], "support": sup, "label_detail": {}})
    # the frames, rectified
    mx, my, okmap = rect_map(d["P"])
    idx = sorted(need)
    c2w = np.stack([c2w_pin(d, f) for f in idx]) if idx else np.zeros((0, 4, 4))
    jpgs, offs = [], [0]
    depth = np.zeros((len(idx), SIZE, SIZE), np.uint16)
    mkeys, mbits = [], []
    ui, vi = np.clip(np.round(mx).astype(int), 0, A.W - 1), np.clip(np.round(my).astype(int), 0, A.H - 1)
    for n, f in enumerate(idx):
        rgb, _ = S.at("rgb", d["ts"][f])
        rr = cv2.remap(np.ascontiguousarray(rgb), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        rr[~okmap] = 0
        okj, buf = cv2.imencode(".jpg", cv2.cvtColor(rr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, JPEG_Q])
        jpgs.append(buf.tobytes())
        offs.append(offs[-1] + len(jpgs[-1]))
        dep, _ = S.at("depth", d["ts"][f])
        dr = dep[vi, ui].astype(np.uint16)
        dr[~okmap] = 0
        depth[n] = dr
        if need[f]:
            seg, _ = S.at("seg", d["ts"][f])
            sr = seg[vi, ui]
            for uid in sorted(need[f]):
                m = (sr.astype(np.uint64) == np.uint64(uid)) & okmap
                mkeys.append([f, uid])
                mbits.append(np.packbits(m.ravel()))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "frames.tmp.npz", idx=np.array(idx, np.int64), c2w=c2w,
                        rgb=np.frombuffer(b"".join(jpgs), np.uint8) if jpgs else np.zeros(0, np.uint8),
                        rgb_off=np.array(offs, np.int64), depth_mm=depth,
                        mask_key=np.array(mkeys, np.int64).reshape(-1, 2),
                        mask_bits=np.stack(mbits) if mbits else np.zeros((0, SIZE * SIZE // 8), np.uint8))
    (out_dir / "frames.tmp.npz").replace(out_dir / "frames.npz")
    rec = {"sequence": seq, "session_unit": session_unit, "share": os.environ.get("SUPPORT_REAL_SHARE", "development"),
           "frozen": os.environ.get("SUPPORT_REAL_FROZEN"), "renders": S.which, "max_dt_ns": S.max_dt,
           "up": up.tolist(), "K": K_pin().tolist(), "size": SIZE, "frames": len(idx),
           "removal_events": len(removals), "covered_events": len(covered), "labelled": labelled,
           "seconds": round(time.time() - t0), "fisheye_P": [float(x) for x in d["P"]],
           "is_multi_person": bool(d["meta"].get("is_multi_person"))}
    (out_dir / "units.json").write_text(json.dumps({"record": rec, "rows": rows}, default=float))
    return rec


# ---------------------------------------------------------------------------------------------
# the machine-side driver

def fetch(item, dest_dir: Path):
    import urllib.request
    dest = dest_dir / item["filename"]
    for attempt in range(5):
        try:
            h = hashlib.sha1()
            with urllib.request.urlopen(urllib.request.Request(item["url"], headers=UA), timeout=300) as r, \
                    open(dest, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    h.update(b)
                    f.write(b)
            if h.hexdigest() == item["sha1"] and dest.stat().st_size == item["size"]:
                return dest
            log(f"checksum or size mismatch on {item['filename']} (try {attempt + 1})")
        except Exception as e:          # noqa: BLE001
            log(f"fetch failed {item['filename']} (try {attempt + 1}): {type(e).__name__}")
        time.sleep(10 * (attempt + 1))
    dest.unlink(missing_ok=True)
    return None


def relabel_seq(seq_dir: Path, seq: str, units_json: Path, out_dir: Path) -> dict:
    """The label pass again on the frames an earlier extraction kept, with the current
    `place_state` (no raw recording needed: the frames themselves do not change): for every removal
    row (removed, not free, replaced, visible) its state at its test frame; on frames now labelled
    empty, the planted thin thing; on visible rows the census's control (the thing still there
    must not read empty). Writes relabel.json."""
    t0 = time.time()
    A.KEEP_FRAMES = True
    d = A.load(seq_dir)
    tr = __import__("pandas").read_csv(seq_dir / "aria_trajectory.csv")
    g = np.nanmedian(tr[["gravity_x_world", "gravity_y_world", "gravity_z_world"]].to_numpy(float), 0)
    up = -g / np.linalg.norm(g)
    rows = json.loads(Path(units_json).read_text())["rows"]
    S = Streams(seq_dir, rgb=False)
    movable = set(d["dyn"]) | {PLANT_UID}
    out = []
    tally = {"rows": 0, "changed": 0, "plant_tested": 0, "plant_replaced": 0, "visible_tested": 0, "visible_empty": 0}
    for i, r in enumerate(rows):
        if r["kind"] != "removal":
            continue
        t = int(r["t"])
        box = (np.array(r["box_aabb"]), np.array(r["box_R"]), np.array(r["box_t"]))
        grid = A.grid_world(*box)
        dep, _ = S.at("depth", d["ts"][t])
        seg, _ = S.at("seg", d["ts"][t])
        sup_uid = (r.get("support") or {}).get("uid")
        ps = place_state(d, t, grid, box, int(r["uid"]), dep, seg, movable, up, sup_uid)
        rec = {"row": i, "event": r["event"], "t": t, "label_old": r["label"], "state": ps["state"],
               "detail": ps}
        tally["rows"] += 1
        if r["label"] == "visible":
            tally["visible_tested"] += 1
            tally["visible_empty"] += int(ps["state"] == "empty")
        else:
            old = (r.get("label_detail") or {}).get("state")
            tally["changed"] += int(old != ps["state"])
        if ps["state"] == "empty":
            pl = plant(d, t, grid, box, dep, seg, up, movable, sup_uid)
            if pl is not None:
                dep2, seg2, n_pl = pl
                ps2 = place_state(d, t, grid, box, int(r["uid"]), dep2, seg2, movable, up, sup_uid)
                rec["plant"] = {"px": n_pl, "state": ps2["state"]}
                tally["plant_tested"] += 1
                tally["plant_replaced"] += int(ps2["state"] == "replaced")
                if (r.get("support") or {}).get("on"):                # resting on a support: the eligible rows
                    tally["plant_tested_supported"] = tally.get("plant_tested_supported", 0) + 1
                    tally["plant_replaced_supported"] = tally.get("plant_replaced_supported", 0) + int(ps2["state"] == "replaced")
        out.append(rec)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"sequence": seq, "tally": tally, "seconds": round(time.time() - t0)}
    (out_dir / "relabel.json").write_text(json.dumps({"record": summary, "rows": out}, default=float))
    return summary


def one(seq, session_unit, items, work):
    tmp = Path(os.environ.get("ADT_TMP") or (Path(work) / "tmp")) / seq
    unit = Path(work) / "out" / "units" / seq
    try:
        if (unit / "DONE").exists():
            return seq, {"skipped": True}
        tmp.mkdir(parents=True, exist_ok=True)
        for it in items:
            zp = fetch(it, tmp)
            if zp is None:
                return seq, {"error": f"fetch failed: {it['group']}"}
            if zp.suffix == ".zip":
                with zipfile.ZipFile(zp) as z:
                    names = z.namelist()
                    keep = names
                    for pair in WANTED:
                        have = [n for n in names if Path(n).name in pair]
                        if have:
                            best = next(n for want in pair for n in have if Path(n).name == want)
                            keep = [n for n in keep if Path(n).name not in pair or n == best]
                    keep = [n for n in keep if not n.endswith("synthetic_video.vrs")]
                    for n in keep:
                        z.extract(n, tmp)
                zp.unlink()
        hits = sorted(tmp.rglob("instances.json"))
        src = hits[0].parent
        if src != tmp:
            for p in src.iterdir():
                if not (tmp / p.name).exists():
                    shutil.move(str(p), str(tmp / p.name))
        for p in list(tmp.rglob("*.vrs")):
            if p.parent != tmp and not (tmp / p.name).exists():
                shutil.move(str(p), str(tmp / p.name))
        stage = Path(work) / "out" / "stage" / seq
        if os.environ.get("RELABEL_UNITS"):
            rec = relabel_seq(tmp, seq, Path(os.environ["RELABEL_UNITS"]) / seq / "units.json", stage)
        else:
            rec = run_seq(tmp, seq, session_unit, stage)
        unit.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(unit, ignore_errors=True)
        shutil.move(str(stage), str(unit))
        (unit / "DONE").write_text("done")
        return seq, rec
    except Exception:                   # noqa: BLE001
        return seq, {"error": traceback.format_exc(limit=5)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    work, urls, split_path, workers = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
    items = json.loads(urls.read_text())
    split = json.loads(split_path.read_text())["sequences"]
    # The held-out share only by the driver's reading mode (--share reading, which
    # checks the frozen design first and passes its commit); development otherwise.
    share = os.environ.get("SUPPORT_REAL_SHARE", "development")
    if share == "reading" and not os.environ.get("SUPPORT_REAL_FROZEN"):
        raise SystemExit("the held-out share needs the frozen commit (SUPPORT_REAL_FROZEN): refused")
    by_seq = {}
    for it in items:
        if split[it["seq"]]["share"] != share:
            raise SystemExit(f"{it['seq']} is not {share} material: refused")
        if it["group"] in GROUPS and not (os.environ.get("RELABEL_UNITS") and it["group"] == "main_vrs"):
            by_seq.setdefault(it["seq"], []).append(it)
    (work / "out" / "units").mkdir(parents=True, exist_ok=True)
    log(f"{len(by_seq)} {share} sequences, {sum(i['size'] for v in by_seq.values() for i in v) / 1e9:.1f} GB")
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pp:
        futs = {pp.submit(one, s, split[s]["unit"], by_seq[s], str(work)): s for s in sorted(by_seq)}
        for k, f in enumerate(as_completed(futs)):
            seq, r = f.result()
            (work / "out" / f"{seq}.json").write_text(json.dumps(r, default=float))
            log(f"done {k + 1}/{len(futs)} {seq}" + (f" ERROR {r['error'].strip().splitlines()[-1]}" if "error" in r else
                                                       f" {r.get('frames', '-')} frames {r.get('seconds', '-')} s"))
    urls.unlink()
    log("finished; the address list deleted")


if __name__ == "__main__":
    main()
