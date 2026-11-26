"""Route 8 on real video (docs/route-support-real.md): the study's features at each lookup, its
development calibration and instrument checks, and the one reading once frozen.

Material: the rectified Aria Digital Twin frames and labels `support_real_extract.py` made (one unit
folder a sequence: frames.npz, units.json) and Depth Anything V2's relative and metric outputs on
them (`support_real_depth.py`: depth.npz). Development share only; the held-out
share is read once, by `read`.

**Lookups** -- where the remembered footprint is found, from the lifting frame L (the thing last
seen at rest at its place) to the test frame t, both with ADT's ground-truth pose:
  priv   the thing's mask at L (ADT's rendered segmentation) lifted with ADT's rendered depth
  est    the same mask lifted with the metric model's depth times one scale fitted on the
         development share (`scale`), as route 1 divided its model's depth by 1.85
Both lift as K2's module does (`percept.system.loop.lift`, `hidden.view_from_mask`), and the
footprint at t is the stored view's hull at the remembered place (`hidden.hull_extent` + `raster`).
The mask is privileged at both lookups (ADT's, not a tracker's), and so is the pose.

**Scores** per footprint, larger meaning gone (`support_absence`'s arms, unchanged in form):
  DR      the depth rule's free share (`hidden.absent`) on the scaled metric depth at t
  oracle  the depth rule's test on ADT's rendered depth at t
  F       flatness (`support_cue.flatness`) on the relative depth at t, through a logistic model on
          (-F, F missing), its readability conditions included (the arm route 8 confirmed)
  Ftrue   flatness on the rendered depth's inverse; Fmet on the scaled metric depth's inverse
  Fread   1 wherever flatness on the relative depth reads at all, whatever F's value
  View    1 wherever the footprint has a pixel in the image (reads nothing of the frame)
The world's down for the support test comes from the trajectory's gravity (ADT's world is y-up).

**The reading** is per frame, not a loop: hidden-or-gone J = the share of *removed* frames (the old
place seen empty, a thing having been taken from it) called gone, less the share of *covered*
frames (the thing still in place, hidden) called gone; -1 to 1, 0 for View (both classes are in
view by construction). Intervals resample ADT's session units.

    python experiments/support_real.py scale <frames_root> <depth_root> [--out FILE]
    python experiments/support_real.py features <frames_root> <depth_root> <out_root> --scale S [--workers N]
    python experiments/support_real.py calibrate <features_root> [--out runs/support_real/calibration.json]
    python experiments/support_real.py points <calibration.json> <scale.json>
    python experiments/support_real.py read <reading_features_root> --frozen COMMIT [--out FILE]
    python experiments/support_real.py panels <frames_root> --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from experiments import support_cue as SC  # noqa: E402
from percept.system import hidden as HD  # noqa: E402
from percept.system import loop as LP  # noqa: E402

OUT = ROOT / "runs" / "support_real"
SIZE = 512
LOOKUPS = ("priv", "est")
LABELS = {"removed": 0, "covered": 1, "visible": 2, "not_free": 3, "replaced": 4}
WHY = {None: 0, "few": 1, "not support": 2, "faint": 3}
P_MIN = 25                      # px: the lifting mask's least area (route 1's)
IN_PIN = 0.5                    # the old box grid's least share inside the rectified frame at t
U_GRID = (0.10, 0.15, 0.25, 0.35, 0.50)
P_GRID = (0.10, 0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85, 0.90)
TIE = 1e-12
B, SEED = 10_000, 0
MARGIN = 0.10
RAMP_BROKEN = 1.0
# The depth rule retuned on development (DRt): its margin beyond the remembered place is
# A_RAD x the thing's radius + B_SD x 5% of the place's depth (route 1's rule is A 1, B 2), and its
# threshold, chosen together on the development share. Route 1 set the margin for things on a floor
# seen from 0.5-1 m; a thing taken from a table leaves free space beyond its old place of only about
# its own height, so the recorded margin may refuse most removals there.
AB_GRID = tuple((a, b) for a in (0.0, 0.5, 1.0) for b in (0.0, 1.0, 2.0))
U_GRID_T = (0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50)


# -- geometry ------------------------------------------------------------------------------------------------

def grid_world(aabb, R, t):
    G = np.array([[x, y, z] for x in (0, .5, 1) for y in (0, .5, 1) for z in (0, .5, 1)])
    aabb = np.asarray(aabb, float)
    lo, hi = aabb[[0, 2, 4]], aabb[[1, 3, 5]]
    return (lo + G * (hi - lo)) @ np.asarray(R, float).T + np.asarray(t, float)


def project(K, c2w, X):
    w2c = np.linalg.inv(np.asarray(c2w, float))
    Xc = np.asarray(X, float) @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return np.stack([K[0, 0] * Xc[:, 0] / zs + K[0, 2], K[1, 1] * Xc[:, 1] / zs + K[1, 2]], 1), z


def down_dir(place, K, c2w, up) -> tuple:
    """The image direction of the world's down at `place` (route 8's, with ADT's up): toward the
    vertical vanishing point. Kept for comparison only: it is not the direction a horizontal
    plane's inverse depth grows in (`support_dir`), and under a steep downward pitch the two
    oppose low in the image."""
    uv, z = project(K, c2w, np.stack([np.asarray(place, float), np.asarray(place, float) - 0.1 * np.asarray(up)]))
    d = uv[1] - uv[0]
    n = float(np.hypot(*d))
    return (0.0, 1.0) if n < 1e-9 or (z <= 0).any() else (float(d[0] / n), float(d[1] / n))


def support_dir(K, c2w, up) -> tuple:
    """The image direction in which a horizontal plane below the eye grows nearer -- its
    inverse-depth gradient: for the plane n . X = d (n the world's down in camera coordinates,
    d > 0), 1 / Z = n . K^-1 (u, v, 1) / d, whose gradient over (u, v) is (n_x / f_x, n_y / f_y) / d,
    the same at every pixel and at any height (the support-bridge survey, section 3). The flatness
    cue's support test asks the ring's gradient to lie within 45 degrees of it. Route 8's
    simulation used `down_dir`, which agrees with it where the camera is near level."""
    n = np.asarray(c2w, float)[:3, :3].T @ (-np.asarray(up, float))
    g = np.array([n[0] / K[0, 0], n[1] / K[1, 1]])
    m = float(np.hypot(*g))
    return (0.0, 1.0) if m < 1e-12 else (float(g[0] / m), float(g[1] / m))


def box_foot(K, c2w, aabb, R, t):
    """The old box's hull in the rectified frame (H, W) bool and its grid's share inside it."""
    import cv2
    pts = grid_world(aabb, R, t)
    uv, z = project(K, c2w, pts)
    inside = (z > 0.1) & (uv[:, 0] >= 0) & (uv[:, 0] < SIZE) & (uv[:, 1] >= 0) & (uv[:, 1] < SIZE)
    m = np.zeros((SIZE, SIZE), np.uint8)
    ok = z > 0.1
    if ok.sum() >= 3:
        hull = cv2.convexHull(uv[ok].astype(np.float32)).reshape(-1, 2)
        cv2.fillConvexPoly(m, np.round(hull - 0.5).astype(np.int32), 1)
    return m.astype(bool), float(inside.mean())


def inv(D):
    D = np.asarray(D, float)
    return np.where(np.isfinite(D) & (D > 0), 1.0 / np.maximum(D, 1e-9), np.nan)


def ramp(invd, foot, rg, k=RAMP_BROKEN):
    out = np.array(invd, float)
    vr, ur = np.nonzero(rg & np.isfinite(out))
    if len(vr) < SC.N_RING_MIN:
        return out
    coef, _, _ = SC.fit_plane(ur + 0.5, vr + 0.5, out[vr, ur])
    g = float(np.hypot(coef[0], coef[1]))
    if g <= 0:
        return out
    vf, uf = np.nonzero(foot)
    t = ((uf + 0.5) * coef[0] + (vf + 0.5) * coef[1]) / g
    out[vf, uf] += k * g * (t.max() - t)
    return out


def noise_foot(invd, foot, rg, rng):
    out = np.array(invd, float)
    vals = out[rg & np.isfinite(out)]
    if len(vals):
        out[foot] = rng.choice(vals, int(foot.sum()))
    return out


def fl(res: dict) -> tuple:
    return (np.nan if res["F"] is None else float(res["F"])), WHY[res["why"]]


def free_shares(E, cam, D, place, radius) -> np.ndarray:
    """`hidden.absent`'s share for every margin of AB_GRID (normalised as it is)."""
    K, w2c, size = cam
    Em = HD.raster(E, size)
    n_img = int(Em.sum())
    if not n_img:
        return np.zeros(len(AB_GRID))
    z = float(HD._to_camera(K, w2c, np.asarray(place, float)[None])[1][0])
    Dv = np.where(np.isfinite(D), D, -np.inf)[Em]
    out = []
    for a, b in AB_GRID:
        free = Dv > z + a * float(radius) + b * 0.05 * z
        out.append(E.front * free.sum() / max(E.area, n_img))
    return np.asarray(out)


def lift(mask, D, K, c2w):
    """K2's lifting of one whole view: (place, radius, view) or None."""
    got = LP.lift(mask, D, K, c2w, LP.Settings())
    if got is None:
        return None
    place, cov, radius = got
    V = HD.view_from_mask(mask, D, K, c2w, place, radius, float(cov[0, 0]) ** 0.5, HD.Settings())
    return None if V is None else (place, radius, V)


# -- the frames and the features ----------------------------------------------------------------------------

class Seq:
    def __init__(self, frames_dir: Path, depth_dir: Path | None):
        u = json.loads((Path(frames_dir) / "units.json").read_text())
        self.rec, self.rows = u["record"], u["rows"]
        self.K = np.array(self.rec["K"], float)
        self.up = np.array(self.rec["up"], float)
        z = np.load(Path(frames_dir) / "frames.npz")
        self.idx = [int(i) for i in z["idx"]]
        self.pos = {f: n for n, f in enumerate(self.idx)}
        self.c2w = z["c2w"]
        self.depth_mm = z["depth_mm"]
        self.masks = {(int(f), int(uid)): b for (f, uid), b in zip(z["mask_key"], z["mask_bits"])}
        self.rel = self.met = None
        if depth_dir is not None:
            dz = np.load(Path(depth_dir) / "depth.npz")
            if [int(i) for i in dz["idx"]] != self.idx:
                raise SystemExit(f"{frames_dir}: the depth's frames are not the frames'")
            self.rel, self.met = dz["rel"], dz["met"]
            self.depth_ident = json.loads(str(dz["ident"])) if "ident" in dz.files else {}

    def mask(self, f, uid):
        b = self.masks.get((int(f), int(uid)))
        if b is None:
            return None
        return np.unpackbits(b)[:SIZE * SIZE].reshape(SIZE, SIZE).astype(bool)

    def gt(self, f):
        d = self.depth_mm[self.pos[f]].astype(np.float32) / 1000.0
        return d

    def est(self, f, scale):
        return self.met[self.pos[f]].astype(np.float32) * np.float32(scale)


ROW_COLS = ("label", "label_v1", "kind_c", "area_L", "in_pin", "support_h", "height", "dist", "elev", "vis_at_t")
LK_COLS = ("has_E", "has_foot", "n_foot", "u", "u_true", "F_rel", "F_rel_why", "F_true", "F_true_why", "F_met",
           "F_met_why", "grad_down", "slope", "F_true_noise", "F_true_ramp", "place_err", "iou_box", "down_cos")


def seq_features(frames_dir: Path, depth_dir: Path, scale: float) -> dict:
    """Every row's features at both lookups (module docstring), as arrays; the rows' metadata as JSON."""
    S = Seq(frames_dir, depth_dir)
    K, up = S.K, S.up
    rng = np.random.default_rng(int(hashlib.sha1(S.rec["sequence"].encode()).hexdigest()[:8], 16))
    cache = {}
    out = {c: [] for c in ROW_COLS}
    lk = {(c, lu): [] for c in LK_COLS for lu in LOOKUPS}
    meta = []
    for r in S.rows:
        L, t, uid = int(r["L"]), int(r["t"]), int(r["uid"])
        aabb, R, tb = np.array(r["box_aabb"]), np.array(r["box_R"]), np.array(r["box_t"])
        mL = S.mask(L, uid)
        area = int(mL.sum()) if mL is not None else 0
        c2w_L, c2w_t = S.c2w[S.pos[L]], S.c2w[S.pos[t]]
        boxm, in_pin = box_foot(K, c2w_t, aabb, R, tb)
        centre = grid_world(aabb, R, tb).mean(0)
        ray = centre - c2w_t[:3, 3]
        out["label"].append(LABELS.get(r["label"], -1))
        out["label_v1"].append(LABELS.get(r.get("label_v1", r["label"]), -1))
        out["kind_c"].append(0 if r["kind"] == "removal" else 1)
        out["area_L"].append(area)
        out["in_pin"].append(in_pin)
        out["support_h"].append(float((r.get("support") or {}).get("height_m") or np.nan))
        out["height"].append(float(r.get("height_m") or np.nan))
        out["dist"].append(float(np.linalg.norm(ray)))
        out["elev"].append(float(np.degrees(np.arcsin(-(ray @ up) / max(np.linalg.norm(ray), 1e-9)))))
        out["vis_at_t"].append(np.nan if r.get("vis_at_t") is None else float(r["vis_at_t"]))
        meta.append({k: r.get(k) for k in ("seq", "session_unit", "event", "kind", "label", "uid", "object",
                                            "category", "L", "t", "support")})
        D_gt_t, D_est_t, rel_t = S.gt(t), S.est(t, scale), S.rel[S.pos[t]].astype(np.float32)
        inv_gt, inv_est = inv(D_gt_t), inv(D_est_t)
        for lu in LOOKUPS:
            key = (L, uid, lu)
            if key not in cache:
                cache[key] = None
                if mL is not None and area >= P_MIN:
                    D_L = S.gt(L) if lu == "priv" else S.est(L, scale)
                    cache[key] = lift(mL, D_L, K, c2w_L)
            got = cache[key]
            row = dict.fromkeys(LK_COLS, np.nan)
            row.update(has_E=False, has_foot=False, n_foot=0)
            uab = np.full(len(AB_GRID), np.nan)
            uab_t = np.full(len(AB_GRID), np.nan)
            if got is not None:
                place, radius, V = got
                w2c = np.linalg.inv(c2w_t)
                E = HD.hull_extent(V, place, K, w2c, near=0.1)
                row["place_err"] = float(np.linalg.norm(np.asarray(place) - centre))
                if E is not None:
                    foot = HD.raster(E, (SIZE, SIZE))
                    row["has_E"] = True
                    row["has_foot"] = bool(foot.any())
                    row["n_foot"] = int(foot.sum())
                    if row["has_foot"]:
                        cam = (K, w2c, (SIZE, SIZE))
                        row["u"] = HD.absent(E, cam, D_est_t, place, radius, 0.05, 2.0)[0]
                        row["u_true"] = HD.absent(E, cam, D_gt_t, place, radius, 0.05, 2.0)[0]
                        uab = free_shares(E, cam, D_est_t, place, radius)
                        uab_t = free_shares(E, cam, D_gt_t, place, radius)
                        rg = SC.ring(foot)
                        dn = support_dir(K, c2w_t, up)
                        row["down_cos"] = float(np.dot(dn, down_dir(place, K, c2w_t, up)))
                        fr = SC.flatness(rel_t, foot, rg, dn)
                        row["F_rel"], row["F_rel_why"] = fl(fr)
                        row["grad_down"] = np.nan if fr["grad_down"] is None else fr["grad_down"]
                        row["slope"] = np.nan if fr["slope"] is None else fr["slope"]
                        row["F_true"], row["F_true_why"] = fl(SC.flatness(inv_gt, foot, rg, dn))
                        row["F_met"], row["F_met_why"] = fl(SC.flatness(inv_est, foot, rg, dn))
                        row["F_true_noise"] = fl(SC.flatness(noise_foot(inv_gt, foot, rg, rng), foot, rg, dn))[0]
                        row["F_true_ramp"] = fl(SC.flatness(ramp(inv_gt, foot, rg), foot, rg, dn))[0]
                        uni = foot | boxm
                        row["iou_box"] = float((foot & boxm).sum() / max(uni.sum(), 1))
                    else:
                        row["u"] = row["u_true"] = 0.0
                        uab = np.zeros(len(AB_GRID))
                        uab_t = np.zeros(len(AB_GRID))
            for c in LK_COLS:
                lk[(c, lu)].append(row[c])
            lk.setdefault(("u_ab", lu), []).append(uab)
            lk.setdefault(("u_ab_true", lu), []).append(uab_t)
    res = {c: np.asarray(v, float) for c, v in out.items()}
    for (c, lu), v in lk.items():
        res[f"{lu}/{c}"] = np.asarray(v, float).reshape(len(v), -1) if c.startswith("u_ab") else np.asarray(v, float)
    res["meta"] = np.array(json.dumps(meta))
    res["record"] = np.array(json.dumps(S.rec))
    res["provenance"] = np.array(json.dumps({"scale": float(scale), "depth": getattr(S, "depth_ident", {}),
                                             "features_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}))
    return res


def rel_validity(frames_dir: Path, depth_dir: Path, scale: float, step: int = 8) -> list:
    """Per frame: R^2 of the relative output against a / Z + b and against a Z + b (Z the rendered
    z-depth), every `step`-th pixel; and the metric model's median ratio to the rendered depth."""
    S = Seq(frames_dir, depth_dir)
    out = []
    for f in S.idx:
        Z = S.gt(f)[::step, ::step].ravel()
        r = S.rel[S.pos[f]][::step, ::step].ravel().astype(float)
        m = S.met[S.pos[f]][::step, ::step].ravel().astype(float)
        ok = np.isfinite(Z) & (Z > 0.05) & np.isfinite(r)
        if ok.sum() < 100:
            continue
        rec = {"frame": f}
        for name, x in (("inv", 1.0 / Z[ok]), ("lin", Z[ok])):
            A = np.stack([x, np.ones_like(x)], 1)
            coef = np.linalg.lstsq(A, r[ok], rcond=None)[0]
            res = r[ok] - A @ coef
            rec[f"r2_{name}"] = float(1 - res.var() / max(r[ok].var(), 1e-12))
            # the same with the 10% worst-fitting pixels left out and refitted: the rendered twin lacks
            # whatever the real frame shows that it does not model (a body in a recording without one)
            keep = np.abs(res) <= np.percentile(np.abs(res), 90)
            c2 = np.linalg.lstsq(A[keep], r[ok][keep], rcond=None)[0]
            res2 = r[ok][keep] - A[keep] @ c2
            rec[f"r2_{name}_trim"] = float(1 - res2.var() / max(r[ok][keep].var(), 1e-12))
        rec["met_ratio"] = float(np.median(Z[ok] / np.maximum(m[ok], 1e-6)))
        out.append(rec)
    return out


def _features_one(args):
    seq_dir, depth_dir, out_dir, scale = args
    out = Path(out_dir) / Path(seq_dir).name
    if (out / "DONE").exists():
        return Path(seq_dir).name, "skipped"
    try:
        t0 = time.time()
        res = seq_features(Path(seq_dir), Path(depth_dir), scale)
        val = rel_validity(Path(seq_dir), Path(depth_dir), scale)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "features.npz", **res)
        (out / "validity.json").write_text(json.dumps(val))
        (out / "DONE").write_text("done")
        return Path(seq_dir).name, f"{len(res['label'])} rows {time.time() - t0:.0f} s"
    except Exception as e:  # noqa: BLE001 -- reported per sequence
        import traceback
        return Path(seq_dir).name, "ERROR " + traceback.format_exc(limit=4)


def cmd_scale(a) -> None:
    """One scale for the metric model's depth: the median over the development share's lifting
    masks of each mask's median ratio of rendered depth to model depth."""
    ratios = []
    for p in sorted(Path(a.frames_root).glob("*/units.json")):
        seq = p.parent.name
        dd = Path(a.depth_root) / seq
        if not (dd / "depth.npz").exists():
            continue
        S = Seq(p.parent, dd)
        for (f, uid) in S.masks:
            m = S.mask(f, uid)
            if m.sum() < P_MIN:
                continue
            g = S.gt(f)[m]
            e = S.met[S.pos[f]][m].astype(float)
            ok = (g > 0.05) & (e > 0.05)
            if ok.sum() >= P_MIN:
                ratios.append(float(np.median(g[ok] / e[ok])))
    res = {"scale": float(np.median(ratios)), "n_masks": len(ratios),
           "p10_p90": [float(x) for x in np.percentile(ratios, [10, 90])]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def cmd_features(a) -> None:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    seqs = sorted(p.parent for p in Path(a.frames_root).glob("*/frames.npz")
                  if (Path(a.depth_root) / p.parent.name / "depth.npz").exists())
    jobs = [(str(s), str(Path(a.depth_root) / s.name), a.out_root, a.scale) for s in seqs]
    print(f"{len(jobs)} sequences", flush=True)
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pp:
        futs = [pp.submit(_features_one, j) for j in jobs]
        for k, f in enumerate(as_completed(futs)):
            seq, msg = f.result()
            print(f"{k + 1}/{len(jobs)} {seq}: {msg.splitlines()[-1] if msg else ''}", flush=True)
    print("finished", flush=True)


# -- the calibration -----------------------------------------------------------------------------------------

class Table:
    """Every sequence's features, the eligible rows, and their session units."""

    def __init__(self, root: Path):
        cols, metas = {}, []
        for p in sorted(Path(root).glob("*/features.npz")):
            with np.load(p) as z:
                for k in z.files:
                    if k in ("meta", "record", "provenance"):
                        continue
                    cols.setdefault(k, []).append(z[k])
                metas += json.loads(str(z["meta"]))
        self.c = {k: np.concatenate(v) for k, v in cols.items()}
        self.meta = metas
        self.unit_names = sorted({m["session_unit"] for m in metas})
        self.unit = np.array([self.unit_names.index(m["session_unit"]) for m in metas])
        self.event = np.array([f"{m['seq']}:{m['event']}" for m in metas])
        sup = [m.get("support") or {} for m in metas]
        self.support_on = np.array([s.get("on") or "" for s in sup])
        self.eligible = (self.support_on != "") & (self.c["area_L"] >= P_MIN) & (self.c["in_pin"] >= IN_PIN)
        self.label = self.c["label"].astype(int)
        h = np.array([int(hashlib.sha1(u.encode()).hexdigest()[:8], 16) for u in self.unit_names])
        order = np.argsort(h)
        fold_u = np.zeros(len(self.unit_names), int)
        fold_u[order[1::2]] = 1
        self.fold_unit = fold_u
        self.fold = fold_u[self.unit]

    def col(self, lu, name):
        return self.c[f"{lu}/{name}"]


def features_of(T: Table, lu: str, arm: str) -> np.ndarray:
    F = T.col(lu, {"F": "F_rel", "Ftrue": "F_true", "Fmet": "F_met"}[arm])
    m = ~np.isfinite(F)
    return np.stack([np.where(m, 0.0, -F), m], 1).astype(float)


def logistic_fit(X, y) -> dict:
    from sklearn.linear_model import LogisticRegression
    mean, scale = X.mean(0), X.std(0)
    scale = np.where(scale > 1e-12, scale, 1.0)
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000).fit((X - mean) / scale, y)
    return {"w": m.coef_[0].tolist(), "b": float(m.intercept_[0]), "mean": mean.tolist(), "scale": scale.tolist()}


def prob(X, coef) -> np.ndarray:
    x = (X - np.asarray(coef["mean"])) / np.asarray(coef["scale"])
    return 1.0 / (1.0 + np.exp(-(x @ np.asarray(coef["w"]) + coef["b"])))


def score(T: Table, lu: str, arm: str, coef=None) -> np.ndarray:
    has = T.col(lu, "has_foot") > 0
    if arm == "DR":
        s = T.col(lu, "u")
    elif arm == "oracle":
        s = T.col(lu, "u_true")
    elif arm == "DRt":
        s = T.col(lu, "u_ab")[:, coef["ab"]]
    elif arm == "oracleT":
        s = T.col(lu, "u_ab_true")[:, coef["ab"]]
    elif arm == "View":
        s = np.where(has, 1.0, np.nan)
    elif arm == "Fread":
        s = np.where(np.isfinite(T.col(lu, "F_rel")), 1.0, np.nan)
    else:
        s = prob(features_of(T, lu, arm), coef)
        F = T.col(lu, {"F": "F_rel", "Ftrue": "F_true", "Fmet": "F_met"}[arm])
        s = np.where(np.isfinite(F), s, np.nan)        # an abstention is no evidence of absence (route 8's)
    return np.where(has, s, np.nan)


LOGISTIC = ("F", "Ftrue", "Fmet")
PRESENT = (LABELS["covered"], LABELS["visible"])


def j_counts(called, T: Table, sel) -> np.ndarray:
    """(U, 4) per session unit: removed called, removed, covered called, covered."""
    U = len(T.unit_names)
    out = np.zeros((U, 4))
    rem = sel & (T.label == LABELS["removed"])
    cov = sel & (T.label == LABELS["covered"])
    for k, m in enumerate((rem & called, rem, cov & called, cov)):
        out[:, k] = np.bincount(T.unit[m], minlength=U)
    return out


def J_of(cnt) -> float:
    return float(cnt[..., 0].sum(-1) / max(cnt[..., 1].sum(-1), 1) - cnt[..., 2].sum(-1) / max(cnt[..., 3].sum(-1), 1))


def J_boot(cnt, W) -> np.ndarray:
    s = W @ cnt                      # (B, 4)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]


def fit_point(T: Table, lu: str, arm: str, train) -> dict:
    coef = None
    if arm in ("DRt", "oracleT"):
        best = None
        for k in range(len(AB_GRID)):
            s = score(T, lu, arm, {"ab": k})
            for thr in U_GRID_T:
                J = J_of(j_counts(np.isfinite(s) & (s >= thr), T, train & T.eligible))
                if best is None or J > best[0] + TIE:
                    best = (J, k, thr)
        return {"coef": {"ab": best[1], "a_rad": AB_GRID[best[1]][0], "b_sd": AB_GRID[best[1]][1]}, "thr": best[2],
                "train_J": best[0]}
    if arm in LOGISTIC:
        sel = train & T.eligible & np.isin(T.label, (LABELS["removed"],) + PRESENT) & (T.col(lu, "has_foot") > 0)
        coef = logistic_fit(features_of(T, lu, arm)[sel], (T.label[sel] == LABELS["removed"]).astype(int))
    s = score(T, lu, arm, coef)
    grid = U_GRID if arm in ("DR", "oracle") else P_GRID if arm in LOGISTIC else (1.0,)
    Js = {}
    for thr in grid:
        called = np.isfinite(s) & (s >= thr)
        Js[thr] = J_of(j_counts(called, T, train & T.eligible))
    best = max(Js.values())
    thr = min(t for t in grid if Js[t] >= best - TIE)
    return {"coef": coef, "thr": thr, "train_J": {str(k): v for k, v in Js.items()}}


def called_with(T: Table, lu: str, arm: str, pt: dict) -> np.ndarray:
    s = score(T, lu, arm, pt["coef"])
    return np.isfinite(s) & (s >= pt["thr"])


def xfit_called(T: Table, lu: str, arm: str) -> tuple:
    called = np.zeros(len(T.label), bool)
    pts = {}
    for f in (0, 1):
        pt = fit_point(T, lu, arm, T.fold == f)
        pts[f"fit_on_{f}"] = pt
        test = T.fold != f
        called[test] = called_with(T, lu, arm, pt)[test]
    return called, pts


def boot_W(U: int) -> np.ndarray:
    idx = np.random.default_rng(SEED).integers(0, U, size=(B, U))
    W = np.zeros((B, U))
    for r in range(B):
        W[r] = np.bincount(idx[r], minlength=U)
    return W


def interval(x) -> list:
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def auc_units(score_v, T: Table, sel, pos, neg, W) -> dict:
    """Per-footprint AUC (NaN ranked lowest) with a session-unit resampled interval."""
    s = np.where(np.isfinite(score_v), score_v, -np.inf)
    U = len(T.unit_names)
    P = [s[sel & (T.label == pos) & (T.unit == u)] for u in range(U)]
    N = [np.sort(s[sel & np.isin(T.label, neg) & (T.unit == u)]) for u in range(U)]
    M = np.zeros((U, U))
    for b in range(U):
        for a_ in range(U):
            if len(P[a_]) and len(N[b]):
                lo = np.searchsorted(N[b], P[a_], "left")
                hi = np.searchsorted(N[b], P[a_], "right")
                M[a_, b] = lo.sum() + 0.5 * (hi - lo).sum()
    p = np.array([len(x) for x in P], float)
    q = np.array([len(x) for x in N], float)
    pt = float(M.sum() / (p.sum() * q.sum())) if p.sum() and q.sum() else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        bs = np.einsum("ra,ab,rb->r", W, M, W) / ((W @ p) * (W @ q))
    return {"auc": pt, "ci": interval(bs), "n_pos": int(p.sum()), "n_neg": int(q.sum())}


def power(se: float, deltas=(0.10, 0.15, 0.20, 0.25)) -> dict:
    """The chance that a reading of the same precision passes (point >= MARGIN and lower end > 0),
    for true gains `deltas`, normal approximation."""
    from math import erf, sqrt
    need = max(MARGIN, 1.96 * se)
    return {f"{d:.2f}": round(0.5 * (1 - erf((need - d) / (se * sqrt(2)))), 3) for d in deltas}


ARMS = ("DR", "DRt", "oracle", "oracleT", "F", "Ftrue", "Fmet", "Fread", "View")
DECIDING = (("est", "F"), ("est", "DRt"))        # R: F less the retuned depth rule, both at the estimated lookup


def j_counts_weighted(called, T: Table, sel, w) -> np.ndarray:
    U = len(T.unit_names)
    out = np.zeros((U, 4))
    rem = sel & (T.label == LABELS["removed"])
    cov = sel & (T.label == LABELS["covered"])
    for k, m in enumerate((rem & called, rem, cov & called, cov)):
        out[:, k] = np.bincount(T.unit[m], weights=w[m], minlength=U)
    return out


def sensitivity(T: Table, calls: dict, W) -> dict:
    """R (F less DRt at the estimated lookup) and both arms' J two other ways, deciding nothing:
    each event weighted equally (its frames sharing one weight, rather than each frame counting),
    and leaving out every event of which a frame changed label when the corrected label test
    relabelled development's frames (`label_v1`), the events whose frames development chose
    differently from how the reading will."""
    el = T.eligible
    out = {}
    ev = T.event
    keys, inv_ = np.unique(ev, return_inverse=True)
    lab_ev = np.array([f"{e}:{l}" for e, l in zip(ev, T.label)])
    _, li, cnt = np.unique(lab_ev, return_inverse=True, return_counts=True)
    w_event = 1.0 / cnt[li]
    changed = np.zeros(len(ev), bool)
    if "label_v1" in T.c:
        moved = T.c["label_v1"].astype(int) != T.label
        bad_events = set(ev[moved])
        changed = np.array([e in bad_events for e in ev])
    for name, sel, w in (("event_weighted", el, w_event), ("without_relabelled_events", el & ~changed, np.ones(len(ev)))):
        jb = {}
        J = {}
        for arm in ("F", "DRt"):
            c = j_counts_weighted(calls[("est", arm)], T, sel, w)
            J[arm], jb[arm] = J_of(c), J_boot(c, W)
        d = jb["F"] - jb["DRt"]
        out[name] = {"J_F": J["F"], "J_DRt": J["DRt"], "R": J["F"] - J["DRt"], "ci": interval(d),
                     "events_left_out": int(len(set(ev[el & changed]))) if name.startswith("without") else 0}
    return out


def cmd_calibrate(a) -> None:
    T = Table(Path(a.features_root))
    U = len(T.unit_names)
    W = boot_W(U)
    el = T.eligible
    res = {"units": U, "rows": int(len(T.label)), "eligible": int(el.sum()),
           "counts": {name: {"frames": int((el & (T.label == c)).sum()),
                             "events": int(len(set(T.event[el & (T.label == c)]))),
                             "units": int(len(set(T.unit[el & (T.label == c)])))} for name, c in LABELS.items()},
           "ineligible": {"not_on_a_support": int((T.support_on == "").sum()),
                          "small_lifting_mask": int((T.c["area_L"] < P_MIN).sum()),
                          "outside_rectified_frame": int((T.c["in_pin"] < IN_PIN).sum())},
           "support": {s: int((el & (T.support_on == s)).sum()) for s in sorted(set(T.support_on[el]))},
           "folds": {"unit_fold": T.fold_unit.tolist(), "units": T.unit_names}}
    # cross-fitted J per arm and lookup, paired against DR at the estimated lookup
    calls, J = {}, {}
    for lu in LOOKUPS:
        for arm in ARMS:
            called, pts = xfit_called(T, lu, arm)
            calls[(lu, arm)] = called
            cnt = j_counts(called, T, el)
            jb = J_boot(cnt, W)
            rem = el & (T.label == LABELS["removed"])
            cov = el & (T.label == LABELS["covered"])
            J[f"{lu}/{arm}"] = {"J": J_of(cnt), "ci": interval(jb), "se": float(np.nanstd(jb)),
                                "removed_called": float(called[rem].mean()) if rem.any() else None,
                                "covered_called": float(called[cov].mean()) if cov.any() else None,
                                "points": {k: {"thr": v["thr"]} for k, v in pts.items()}}
    jbs = {k: J_boot(j_counts(c, T, el), W) for k, c in calls.items()}

    def diff(ka, kb):
        d = jbs[ka] - jbs[kb]
        return {"diff": J[f"{ka[0]}/{ka[1]}"]["J"] - J[f"{kb[0]}/{kb[1]}"]["J"], "ci": interval(d),
                "se": float(np.nanstd(d))}

    for lu in LOOKUPS:
        for arm in ARMS:
            v = J[f"{lu}/{arm}"]
            v["vs_est_DRt"] = diff((lu, arm), ("est", "DRt"))
            v["vs_est_DR"] = diff((lu, arm), ("est", "DR"))
            v["vs_same_lookup_DRt"] = diff((lu, arm), (lu, "DRt"))
        J[f"{lu}/F"]["vs_Fread"] = diff((lu, "F"), (lu, "Fread"))
    res["J_crossfit"] = J
    dec = diff(*DECIDING)
    res["deciding_dev"] = {"R": dec, "against_recorded_DR": J["est/F"]["vs_est_DR"],
                           "power_if_true_gain": power(dec["se"])}
    full = np.ones(len(T.label), bool)
    res["points_all_dev"] = {f"{lu}/{arm}": fit_point(T, lu, arm, full) for lu in LOOKUPS for arm in ARMS}
    # per-footprint AUCs (removed against each other label), the in-sample scores
    auc = {}
    for lu in LOOKUPS:
        for arm in ("DR", "DRt", "oracle", "F", "Ftrue", "Fread"):
            pt = res["points_all_dev"][f"{lu}/{arm}"]
            s = score(T, lu, arm, pt["coef"]) if arm != "Fread" else score(T, lu, arm)
            if arm in ("F", "Ftrue"):
                s = np.where(np.isfinite(T.col(lu, {"F": "F_rel", "Ftrue": "F_true"}[arm])),
                             -T.col(lu, {"F": "F_rel", "Ftrue": "F_true"}[arm]), np.nan)
            for name, neg in (("covered", (LABELS["covered"],)), ("visible", (LABELS["visible"],)),
                              ("present", PRESENT), ("replaced", (LABELS["replaced"],))):
                auc[f"{lu}/{arm}/vs_{name}"] = auc_units(s, T, el, LABELS["removed"], neg, W)
    res["auc"] = auc
    # instrument checks on the rendered depth at the privileged footprint
    lu = "priv"
    Ft, Fn, Fr = T.col(lu, "F_true"), T.col(lu, "F_true_noise"), T.col(lu, "F_true_ramp")
    read = np.isfinite(Ft)
    rem = el & (T.label == LABELS["removed"])
    res["checks"] = {
        "C2_perfect": {"auc_vs_present": auc_units(np.where(read, -Ft, np.nan), T, el, LABELS["removed"], PRESENT, W),
                       "median_F_removed": float(np.nanmedian(Ft[rem])),
                       "median_F_visible": float(np.nanmedian(Ft[el & (T.label == LABELS["visible"])])),
                       "share_covered_abstaining": float(np.mean(~read[el & (T.label == LABELS["covered"])]))},
        "C3_empty": auc_units(np.where(read & np.isfinite(Fn), -Fn, np.nan), T, el & read, LABELS["removed"], PRESENT, W),
        "C4_broken": {"median_F_removed_ramp": float(np.nanmedian(Fr[rem & read])),
                      "auc_vs_visible_before": auc_units(np.where(read, -Ft, np.nan), T, el & read, LABELS["removed"],
                                                         (LABELS["visible"],), W)["auc"],
                      "auc_vs_visible_ramped": auc_units(np.where(read & rem, -Fr, np.where(read, -Ft, np.nan)), T,
                                                         el & read, LABELS["removed"], (LABELS["visible"],), W)["auc"]},
    }
    # breakdowns by support and distance (removed against covered, the deciding arm's lookup)
    br = {}
    for name, mask in (("floor", T.support_on == "floor"), ("raised", (T.support_on != "floor") & (T.support_on != ""))):
        sel = el & mask
        for arm in ("DR", "DRt", "F", "Fread"):
            br[f"{name}/{arm}"] = {"J": J_of(j_counts(calls[("est", arm)], T, sel)),
                                   "n_removed": int((sel & (T.label == 0)).sum()), "n_covered": int((sel & (T.label == 1)).sum())}
    res["by_support"] = br
    res["called_by_label"] = {f"{lu}/{arm}": {lab: float(calls[(lu, arm)][el & (T.label == c)].mean())
                                               for lab, c in LABELS.items() if (el & (T.label == c)).any()}
                              for lu in LOOKUPS for arm in ARMS}
    pe = {lu: T.col(lu, "place_err")[el] for lu in LOOKUPS}
    res["place_err_m"] = {lu: {"median": float(np.nanmedian(v)), "p90": float(np.nanpercentile(v, 90))} for lu, v in pe.items()}
    res["sensitivity"] = sensitivity(T, calls, W)
    res["iou_box"] = {lu: float(np.nanmedian(T.col(lu, "iou_box")[el])) for lu in LOOKUPS}
    res["readable"] = {f"{lu}/{lab}": float(np.mean(np.isfinite(T.col(lu, "F_rel"))[el & (T.label == c)]))
                       for lu in LOOKUPS for lab, c in LABELS.items() if (el & (T.label == c)).any()}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("units", "rows", "eligible", "counts", "deciding_dev")}, indent=1, default=float))
    for key in sorted(J):
        v = J[key]
        print(f"{key:13s} J {v['J']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]  vs est/DRt {v['vs_est_DRt']['diff']:+.3f} "
              f"[{v['vs_est_DRt']['ci'][0]:+.3f}, {v['vs_est_DRt']['ci'][1]:+.3f}]  removed called {v['removed_called']:.3f}  "
              f"covered called {v['covered_called']:.3f}")


DESIGN = "docs/route-support-real.md"
POINTS = ROOT / "experiments" / "support_real_points.json"
GUARDED = ("experiments/support_real.py", "experiments/support_real_extract.py", "experiments/support_real_depth.py",
           "experiments/support_cue.py", "experiments/support_real_points.json", "experiments/adt_census.py",
           "experiments/adt_census_split.json",
           "percept/system/hidden.py", "percept/system/loop.py")


def cmd_points(a) -> None:
    """The operating points the reading uses, fitted once on all development units (route 8's
    rule), with the metric model's scale: experiments/support_real_points.json."""
    cal = json.loads(Path(a.calibration).read_text())
    scale = json.loads(Path(a.scale).read_text())
    out = {"fitted_on": "ADT development share, all 26 session units", "scale": scale,
           "deciding": {"R": [list(DECIDING[0]), list(DECIDING[1])], "margin": MARGIN},
           "points": cal["points_all_dev"]}
    POINTS.write_text(json.dumps(out, indent=1, default=float))
    print(f"wrote {POINTS}")


def frozen_ok(commit: str) -> None:
    """Refuse unless `commit` holds the design marked FROZEN and every file the reading runs there
    equals the working tree's."""
    import subprocess

    def show(path):
        r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True)
        if r.returncode:
            raise SystemExit(f"{commit}: no {path}")
        return r.stdout.replace(b"\r\n", b"\n")
    if "FROZEN" not in show(DESIGN).decode("utf-8").splitlines()[2]:
        raise SystemExit(f"{commit}: the design is not marked FROZEN")
    for p in GUARDED:
        if show(p) != (ROOT / p).read_bytes().replace(b"\r\n", b"\n"):
            raise SystemExit(f"{p} differs from the frozen commit {commit}")


def outcome(r: dict) -> str:
    pt, lo = r["diff"], r["ci"][0]
    if pt >= MARGIN and lo > 0:
        return "confirmed on real video"
    if lo > 0:
        return "beats the depth rule, by less than the margin"
    if pt >= MARGIN:
        return "unresolved"
    return "not reproduced"


def read_with_points(T: Table, points: dict) -> dict:
    """Every arm at both lookups with the frozen points, R and the reported comparisons, intervals
    over T's session units."""
    W = boot_W(len(T.unit_names))
    el = T.eligible
    calls = {(lu, arm): called_with(T, lu, arm, points[f"{lu}/{arm}"]) for lu in LOOKUPS for arm in ARMS}
    jbs = {k: J_boot(j_counts(c, T, el), W) for k, c in calls.items()}
    Js = {k: J_of(j_counts(c, T, el)) for k, c in calls.items()}

    def diff(ka, kb):
        d = jbs[ka] - jbs[kb]
        return {"diff": Js[ka] - Js[kb], "ci": interval(d), "se": float(np.nanstd(d))}
    res = {"units": len(T.unit_names), "J": {f"{k[0]}/{k[1]}": {"J": Js[k], "ci": interval(jbs[k])} for k in calls},
           "R": diff(*DECIDING)}
    res["outcome"] = outcome(res["R"])
    res["reported"] = {"F_vs_recorded_DR_est": diff(("est", "F"), ("est", "DR")),
                       "F_vs_DRt_priv": diff(("priv", "F"), ("priv", "DRt")),
                       "Fpriv_vs_DRt_est": diff(("priv", "F"), ("est", "DRt")),
                       "F_vs_Fread_est": diff(("est", "F"), ("est", "Fread")),
                       "F_vs_Fread_priv": diff(("priv", "F"), ("priv", "Fread"))}
    res["called_by_label"] = {f"{lu}/{arm}": {lab: float(calls[(lu, arm)][el & (T.label == c)].mean())
                                               for lab, c in LABELS.items() if (el & (T.label == c)).any()}
                              for lu in LOOKUPS for arm in ARMS}
    return res


def reading_complete(root: Path, frozen: str, scale: float) -> list:
    """The reading's features must be the whole held-out share, extracted in reading mode at the
    frozen commit, read with the pinned depth models and the frozen scale: the problems found."""
    import support_real_depth as SD
    split = json.loads((ROOT / "experiments" / "adt_census_split.json").read_text())["sequences"]
    want = {s for s, v in split.items() if v["share"] == "reading"}
    have = {p.parent.name for p in Path(root).glob("*/features.npz")}
    bad = []
    if have != want:
        bad.append(f"{len(want - have)} reading sequences missing, {len(have - want)} not of the held-out share")
    for p in sorted(Path(root).glob("*/features.npz")):
        with np.load(p) as z:
            rec = json.loads(str(z["record"]))
            prov = json.loads(str(z["provenance"])) if "provenance" in z.files else {}
        if rec.get("share") != "reading" or rec.get("frozen") != frozen:
            bad.append(f"{p.parent.name}: extracted as {rec.get('share')} at {rec.get('frozen')}")
        if abs(float(prov.get("scale", -1)) - scale) > 1e-9:
            bad.append(f"{p.parent.name}: scale {prov.get('scale')} is not the frozen {scale}")
        for k, repo in (("rel", SD.REL), ("met", SD.MET)):
            got = (prov.get("depth", {}).get(k) or {}).get("commit")
            if got != SD.REVISION[repo]:
                bad.append(f"{p.parent.name}: {k} depth model {got}, pinned {SD.REVISION[repo]}")
    return bad


def cmd_read(a) -> None:
    """The one reading: the held-out share's features with the frozen points (`--dry-run`: the
    development share posing as the reading, to check the path; nothing is decided by it). Refused
    unless the design is FROZEN at the commit named, the reading's files equal it, and the features
    are the whole held-out share made in reading mode with the pinned models and the frozen scale."""
    frozen = json.loads(POINTS.read_text())
    if not a.dry_run:
        frozen_ok(a.frozen)
        bad = reading_complete(Path(a.features_root), a.frozen, float(frozen["scale"]["scale"]))
        if bad:
            raise SystemExit("refused: " + "; ".join(bad[:8]))
    pts = frozen["points"]
    T = Table(Path(a.features_root))
    res = read_with_points(T, pts)
    res["frozen"] = a.frozen
    res["dry_run"] = bool(a.dry_run)
    out = Path(a.out) if a.out else (ROOT / "runs" / ("support_real" if a.dry_run else "support_real_read")
                                     / ("dryrun_read.json" if a.dry_run else "result.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("units", "R", "outcome", "dry_run")}, indent=1, default=float))


RELABEL = {"empty": "removed", "replaced": "replaced", "not_free": "not_free", "own": "own"}


def cmd_relabel(a) -> None:
    """The development share's labels after the label test was corrected (the column over the old
    footprint, support_real_extract.place_state; run by the project's machine driver with --relabel): each
    removal row's label becomes what the corrected test says of its test frame (empty: removed;
    replaced; not free; the thing's own pixels: own, left out), visible rows stay visible. Rewrites
    each sequence's units.json (the first label kept as `label_v1`) and, where given, its
    features.npz label column."""
    tally = {}
    for p in sorted(Path(a.relabel_root).glob("*/relabel.json")):
        seq = p.parent.name
        rl = json.loads(p.read_text())["rows"]
        uj = Path(a.frames_root) / seq / "units.json"
        u = json.loads(uj.read_text())
        rows = u["rows"]
        for r in rl:
            row = rows[r["row"]]
            if int(row["t"]) != int(r["t"]) or row["event"] != r["event"]:
                raise SystemExit(f"{seq}: relabel row {r['row']} does not match")
            row.setdefault("label_v1", row["label"])
            new = row["label_v1"] if row["label_v1"] == "visible" else RELABEL.get(r["state"], "own")
            key = f"{row['label_v1']}->{new}"
            tally[key] = tally.get(key, 0) + 1
            row["label"] = new
            row["label_detail_v2"] = r["detail"]
        uj.write_text(json.dumps(u, default=float))
        if a.features_root:
            fp = Path(a.features_root) / seq / "features.npz"
            if fp.exists():
                z = dict(np.load(fp))
                meta = json.loads(str(z["meta"]))
                if len(meta) != len(rows):
                    raise SystemExit(f"{seq}: the features' rows are not the units'")
                lab = np.array([LABELS.get(r["label"], -1) for r in rows], float)
                z.setdefault("label_v1", z["label"])
                z["label"] = lab
                for m, r in zip(meta, rows):
                    m["label"] = r["label"]
                z["meta"] = np.array(json.dumps(meta))
                np.savez_compressed(fp, **z)
    print(json.dumps(tally, indent=1))


PANEL_N = {"removed": 40, "covered": 40, "replaced": 15, "not_free": 15, "visible": 10}


def cmd_panels(a) -> None:
    """The readers' check of labels: for a fixed sample of development frames (the first PANEL_N
    of each label by a hash of sequence, event and frame, among frames that pass eligibility), one
    image each -- left the lifting frame with the thing's mask outlined green, right the test frame
    with its old box's outline red, both cropped about the place -- and the answer key apart."""
    import cv2
    pool = []
    for p in sorted(Path(a.frames_root).glob("*/units.json")):
        u = json.loads(p.read_text())
        for r in u["rows"]:
            if not (r.get("support") or {}).get("on"):
                continue
            h = hashlib.sha1(f"{r['seq']}:{r['event']}:{r['t']}".encode()).hexdigest()
            pool.append((h, p.parent, r))
    pool.sort(key=lambda x: x[0])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    key, taken = [], {k: 0 for k in PANEL_N}
    cache = {}
    for h, d, r in pool:
        lab = r["label"]
        if taken.get(lab, 10 ** 9) >= PANEL_N.get(lab, 0):
            continue
        if d not in cache:
            cache.clear()
            cache[d] = Seq(d, None)
        S = cache[d]
        L, t, uid = int(r["L"]), int(r["t"]), int(r["uid"])
        mL = S.mask(L, uid)
        if mL is None or mL.sum() < P_MIN:
            continue
        boxm, in_pin = box_foot(S.K, S.c2w[S.pos[t]], np.array(r["box_aabb"]), np.array(r["box_R"]), np.array(r["box_t"]))
        if in_pin < IN_PIN or not boxm.any():
            continue

        def img(f):
            z = np.load(d / "frames.npz")
            off = z["rgb_off"]
            n = S.pos[f]
            return cv2.imdecode(z["rgb"][off[n]:off[n + 1]], cv2.IMREAD_COLOR)

        def crop(im, m, colour):
            im = im.copy()
            cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(im, cs, -1, colour, 1)
            vv, uu = np.nonzero(m)
            cy, cx = (vv.min() + vv.max()) / 2, (uu.min() + uu.max()) / 2
            side = int(max(140, 3 * max(np.ptp(vv), np.ptp(uu))))
            x0, y0 = int(np.clip(cx - side / 2, 0, max(SIZE - side, 0))), int(np.clip(cy - side / 2, 0, max(SIZE - side, 0)))
            side = min(side, SIZE)
            return cv2.resize(im[y0:y0 + side, x0:x0 + side], (320, 320), interpolation=cv2.INTER_CUBIC)

        left = crop(img(L), mL, (0, 255, 0))
        right = crop(img(t), boxm, (0, 0, 255))
        panel = np.concatenate([left, np.full((320, 8, 3), 255, np.uint8), right], 1)
        name = f"p{len(key):03d}.jpg"
        cv2.imwrite(str(out / name), panel, [cv2.IMWRITE_JPEG_QUALITY, 92])
        key.append({"image": name, "label": lab, "seq": r["seq"], "event": r["event"], "t": t, "object": r["object"],
                    "category": r["category"], "support": (r.get("support") or {}).get("on")})
        taken[lab] += 1
        if all(taken[k] >= PANEL_N[k] for k in PANEL_N):
            break
    (out / "key.json").write_text(json.dumps(key, indent=1))
    print(json.dumps(taken))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("points")
    pt.add_argument("calibration")
    pt.add_argument("scale")
    rd = sub.add_parser("read")
    rd.add_argument("features_root")
    rd.add_argument("--frozen", required=True)
    rd.add_argument("--out", default=None, help="default: runs/support_real_read/result.json (its own folder), or "
                    "runs/support_real/dryrun_read.json for a dry run")
    rd.add_argument("--dry-run", dest="dry_run", action="store_true")
    rl = sub.add_parser("relabel")
    rl.add_argument("relabel_root")
    rl.add_argument("frames_root")
    rl.add_argument("--features-root", dest="features_root", default=None)
    pn = sub.add_parser("panels")
    pn.add_argument("frames_root")
    pn.add_argument("--out", required=True)
    s = sub.add_parser("scale")
    s.add_argument("frames_root")
    s.add_argument("depth_root")
    s.add_argument("--out", default=str(OUT / "scale.json"))
    f = sub.add_parser("features")
    f.add_argument("frames_root")
    f.add_argument("depth_root")
    f.add_argument("out_root")
    f.add_argument("--scale", type=float, required=True)
    f.add_argument("--workers", type=int, default=8)
    c = sub.add_parser("calibrate")
    c.add_argument("features_root")
    c.add_argument("--out", default=str(OUT / "calibration.json"))
    a = ap.parse_args()
    {"scale": cmd_scale, "features": cmd_features, "calibrate": cmd_calibrate, "panels": cmd_panels,
     "points": cmd_points, "read": cmd_read, "relabel": cmd_relabel}[a.cmd](a)


if __name__ == "__main__":
    main()
