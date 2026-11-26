"""Stage 1a's ADT material on the rented machine (docs/lm-stage1a.md): the
draw's frame-level selection from the ground truth, then the frames themselves, rectified as route 8
rectifies them (experiments/support_real_extract.py), development share only.

    python -I lm_stage1a_adt_extract.py select <code_dir> <work_dir> <urls.json> <plan.json> <workers>
    python -I lm_stage1a_adt_extract.py render <code_dir> <work_dir> <urls.json> <selection.json> <workers> [seq,seq]

**select** fetches each development sequence's ground truth and online calibration, re-derives every
candidate stretch of the draw (lm_stage1a_adt_draw.py, plan.json) from the census's own state code
(adt_census.states) and applies the plan's frame-level rules: the query frame, each kind's
eligibility, m1's return, Q1b's frames. Then the plan's sequence rule picks the sequences and the
items (selection.json, with every candidate's eligibility and the reason when not).

**render** fetches, for each selected sequence, the ground truth, calibration, MPS SLAM
trajectories (the open-loop one), rendered depth and masks and the raw recording, all deleted once
read, and writes one unit a sequence under <work_dir>/out/units/<seq>/ (DONE last):
  frames.npz   idx (n,); c2w_gt, c2w_ol (n, 4, 4) camera-to-world of the upright 512 pinhole, from
               ADT's ground-truth trajectory and from MPS's open-loop trajectory (its own odometry
               frame: only motion relative to a frame of the same trajectory means anything); rgb
               (concatenated JPEGs, q95) and rgb_off; depth_idx (m,) and depth_mm (m, 512, 512)
               uint16 rendered z-depth on the frames that need it (lift frames and Q1b frames);
               mask_key (j, 2) [frame, uid] and mask_bits (j, 512 * 512 / 8) rendered masks
  items.json   the selection's stretches of this sequence with, per frame of interest, the twin's
               state (census state, visible fraction, the thing's distance from its old place, the
               place's label by route 8's `place_state` on the full-resolution render), the strips'
               outlines in the rectified frame, the open-loop trajectory's place error (m3), and the
               sequence's record
Nothing else leaves the machine: raw recordings, renders and trajectories are deleted.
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

_HERE = Path(sys.argv[2]) if __name__ in ("__main__", "__mp_main__") and len(sys.argv) > 6 else Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import adt_census as A  # noqa: E402
import support_real_extract as SR  # noqa: E402
import lm_stage1a_readable as Q  # noqa: E402

SIZE, FOCAL = SR.SIZE, SR.FOCAL
FPS = 30
STEP = 3                          # 10 frames a second
IN_VIEW = 0.5
Q_DELAY = 30                      # the query at least a second after the last sighting
MOVED = A.MOVED_M
RET_BOX = 25                      # px at 512
RET_MAX = 60 * FPS                # m1: a return within 60 s
Q1B_CAP = 200
RECT_BACK = 10 * FPS              # how far before the census's last sighting the rectified one is looked for
N_ABS = 6
GEO_CAP = 150                     # readable rule: geometric candidates kept for the image tests (15 s at 10 a second)
READ_TESTS = 60                   # and at most this many tried with images
LAGS = np.arange(1, 121) * 15     # m3: place error every half second up to 60 s
SEL_GROUPS = ("main_groundtruth", "mps_slam_calibration")
RENDER_GROUPS = ("main_groundtruth", "mps_slam_calibration", "mps_slam_trajectories", "depth", "segmentation", "main_vrs")
log = SR.log


# ---------------------------------------------------------------------------------------------
# the rectified camera

class Rect:
    """World-to-camera of the upright pinhole for every frame, from the ground truth."""

    def __init__(self, d):
        self.R = np.einsum("ij,fjk->fik", SR.R_ROT.T, d["R_cw"])
        self.t = -np.einsum("fij,fj->fi", self.R, d["cam"])

    def proj(self, pts, frames):
        """pts [27,3] or [n,27,3] world; frames (n,): (uv [n,27,2], ok [n,27])."""
        frames = np.asarray(frames, int)
        if pts.ndim == 2:
            pc = np.einsum("fij,gj->fgi", self.R[frames], pts) + self.t[frames][:, None]
        else:
            pc = np.einsum("fij,fgj->fgi", self.R[frames], pts) + self.t[frames][:, None]
        z = pc[..., 2]
        zs = np.where(z > 0.1, z, 1.0)
        uv = np.stack([FOCAL * pc[..., 0] / zs + SIZE / 2, FOCAL * pc[..., 1] / zs + SIZE / 2], -1)
        ok = (z > 0.1) & (uv[..., 0] >= 0) & (uv[..., 0] < SIZE) & (uv[..., 1] >= 0) & (uv[..., 1] < SIZE)
        return uv, ok, z > 0.1

    def share(self, pts, frames):
        if len(frames) == 0:
            return np.zeros(0)
        return self.proj(pts, frames)[1].mean(1)

    def hull(self, pts, f):
        """The box's outline in the rectified frame at f: hull polygon [[u, v], ...] of its grid's
        points in front of the camera (clipped by the drawing), or None."""
        import cv2
        uv, _, front = self.proj(pts, [f])
        if front[0].sum() < 3:
            return None
        h = cv2.convexHull(uv[0][front[0]].astype(np.float32)).reshape(-1, 2)
        return [[round(float(x), 1), round(float(y), 1)] for x, y in h]

    def bbox_wh(self, pts, frames):
        uv, _, front = self.proj(pts, frames)
        u = np.where(front, np.clip(uv[..., 0], 0, SIZE), np.nan)
        v = np.where(front, np.clip(uv[..., 1], 0, SIZE), np.nan)
        with np.errstate(all="ignore"):
            w = np.nanmax(u, 1) - np.nanmin(u, 1)
            h = np.nanmax(v, 1) - np.nanmin(v, 1)
        return np.nan_to_num(np.minimum(w, h), nan=0.0)


def thing_grid(d, k, uid, frames):
    """The thing's box grid [n,27,3] at its pose per frame (NaN where motion capture has none)."""
    frames = np.asarray(frames, int)
    return A.grid_world(d["aabb"][uid], d["Rd"][k, frames], d["td"][k, frames])


def even(frames, n):
    frames = list(frames)
    if len(frames) <= n:
        return frames
    return [frames[int(round(i))] for i in np.linspace(0, len(frames) - 1, n)]


# ---------------------------------------------------------------------------------------------
# select: one candidate's frame-level facts

def evaluate(d, st, centre, rect, c, kinds, readable=False):
    """The plan's rules on one candidate (lm_stage1a_adt_draw.RULES). Returns a dict with the
    stretch's frames and, per kind of `kinds`, eligibility and its reason. With `readable` (the plan's query_rule since
    20 November) the query is the first frame a second or more after the sighting on which the old place passes the
    readable rule's geometric tests (R1-R2, lm_stage1a_readable); the image tests (R3-R4) run at render on `geo`, the
    passing frames thinned to 10 a second."""
    F = d["F"]
    uid = c["uid"]
    k = d["kidx"].get(uid)
    out = {"h": c["h"], "seq": c["seq"], "unit": c["unit"], "uid": uid, "type": c["type"], "kinds": {}}
    if k is None or uid not in d["aabb"]:
        out["error"] = "uid not tracked"
        return out
    a = int(round(c["last_seen_s"] * FPS))
    if a >= F or st[k, a] != A.S["seen"]:
        near = np.flatnonzero(st[k, max(0, a - 2):a + 3] == A.S["seen"])
        if not len(near):
            out["error"] = "last sighting not found"
            return out
        a = max(0, a - 2) + int(near[-1])
    seen = np.flatnonzero(st[k] == A.S["seen"])
    nxt = seen[seen > a]
    b = int(nxt[0]) if len(nxt) else F
    out.update(a=a, b=b)
    # the old place
    if c["type"] == "seen_leaving":
        rid, rs = A.rests(centre[k])
        before = np.flatnonzero(rid[:a] >= 0)
        if not len(before):
            out["error"] = "no rest before"
            return out
        r0, r1 = rs[rid[before[-1]]]
        sr = np.flatnonzero(st[k, r0:r1 + 1] == A.S["seen"])
        if not len(sr):
            out["error"] = "old place unknown (never seen at that rest)"
            return out
        L0 = r0 + int(sr[-1])
    else:
        L0 = a
    if np.isnan(d["td"][k, L0, 0]):
        out["error"] = "no pose at the old place"
        return out
    box = (d["aabb"][uid], d["Rd"][k, L0], d["td"][k, L0])
    P = A.grid_world(*box)
    Pc = P[13]
    out.update(L0=int(L0), box={"aabb": box[0].tolist(), "R": box[1].tolist(), "t": box[2].tolist()})
    end = min(F, max(b + 150, a + RET_MAX + 2 * FPS))
    fr = np.arange(a, end)
    in_old = rect.share(P, fr)
    tg = thing_grid(d, k, uid, fr)
    nanp = np.isnan(tg[:, 0, 0])
    in_thing = np.where(nanp, 0.0, rect.share(np.nan_to_num(tg), fr))
    disp = np.linalg.norm(centre[k, fr] - Pc, axis=1)            # NaN where no pose
    rel = lambda t: t - a                                          # noqa: E731
    # the common query
    cand = np.flatnonzero((fr >= a + Q_DELAY) & (in_old >= IN_VIEW))
    q = int(fr[cand[0]]) if len(cand) else None
    if readable:
        out["q_half"] = q
        sel = np.flatnonzero((fr >= a + Q_DELAY) & (in_old >= 1.0))
        geo = []
        if len(sel):
            uv, _, front = rect.proj(P, fr[sel])
            for f in fr[sel][Q.geometric_grid(uv, front, SIZE, SIZE)]:
                if not geo or f >= geo[-1] + STEP:
                    geo.append(int(f))
                if len(geo) >= GEO_CAP:
                    break
        out["geo"] = geo
        q = geo[0] if geo else None
    out["q"] = q
    if q is not None:
        out["at_q"] = {"disp_m": None if np.isnan(disp[rel(q)]) else round(float(disp[rel(q)]), 3),
                       "state": A.STATES[int(st[k, q])],
                       "vis": None if np.isnan(d["vis_skel"][q, k]) else float(d["vis_skel"][q, k]),
                       "in_thing": round(float(in_thing[rel(q)]), 3)}
    # Q1b frames
    q1 = [int(t) for t in range(a + STEP, b, STEP) if t < end and in_old[rel(t)] >= IN_VIEW]
    out["q1b_frames_all"] = len(q1)
    out["q1b"] = q1[:Q1B_CAP]
    for kind in kinds:
        e = {"ok": False}
        if kind in ("K2s", "K2p"):
            e["ok"] = bool(q is not None and q < b)
            e["why"] = None if e["ok"] else ("no query" if q is None else "the thing seen again before the query")
        elif kind == "K1r":
            dq = out.get("at_q", {}).get("disp_m")
            e["ok"] = bool(q is not None and dq is not None and dq >= MOVED)
            e["why"] = None if e["ok"] else ("no query" if q is None else "not 0.10 m from its old place at the query")
        elif kind == "K1c":
            e["ok"] = bool(q is not None and st[k, q] == A.S["seen"])
            e["why"] = None if e["ok"] else ("no query" if q is None else "not seen at the query")
        elif kind in ("K3m", "K3m_partly", "K3c"):
            gap = np.arange(a + 1, b)
            okr = (in_old[rel(gap)] < IN_VIEW) & (in_thing[rel(gap)] < IN_VIEW) if len(gap) else np.zeros(0, bool)
            n = int(np.argmin(okr)) if len(okr) and not okr.all() else len(okr)
            q3 = a + 1 + n // 2
            e["q3"], e["run"] = int(q3), n
            if q3 < a + Q_DELAY:
                e["why"] = "the place or the thing in view within the first two seconds"
            elif kind != "K3c" and not (disp[rel(q3)] >= MOVED):
                e["why"] = "not yet moved at the middle of the run"
            else:
                e["ok"] = True
                e["why"] = None
        elif kind in ("m1m", "m1c", "m1o"):
            ex = np.arange(a + STEP, min(end, a + RET_MAX + 1), STEP)
            if len(ex):
                vis = np.nan_to_num(d["vis_skel"][ex, k], nan=0.0)
                tgx = tg[rel(ex)]
                okp = ~np.isnan(tgx[:, 0, 0])
                wh = np.zeros(len(ex))
                if okp.any():
                    wh[okp] = rect.bbox_wh(tgx[okp], ex[okp])
                hit = np.flatnonzero((vis >= 0.5) & (in_thing[rel(ex)] >= IN_VIEW) & (wh >= RET_BOX))
            else:
                hit = []
            if len(hit):
                e["r"] = int(ex[hit[0]])
                e["ok"] = True
                e["why"] = None
            else:
                e["why"] = "no return within 60 s"
        elif kind in ("Q1m", "Q1s"):
            e["ok"] = bool(len(q1) >= (5 if kind == "Q1s" else 1))
            e["why"] = None if e["ok"] else "too few Q1b frames"
        out["kinds"][kind] = e
    return out


def strip_frames(a, q):
    return [a] + even(range(a + 1, q), N_ABS) + [q]


# ---------------------------------------------------------------------------------------------
# fetching and unpacking (route 8's)

def fetch_unpack(seq, items, tmp: Path):
    tmp.mkdir(parents=True, exist_ok=True)
    for it in items:
        zp = SR.fetch(it, tmp)
        if zp is None:
            raise RuntimeError(f"fetch failed: {it['group']}")
        if zp.suffix == ".zip":
            with zipfile.ZipFile(zp) as z:
                names = z.namelist()
                keep = names
                for pair in SR.WANTED:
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
    for p in (list(src.iterdir()) if src != tmp else []):
        if not (tmp / p.name).exists():
            shutil.move(str(p), str(tmp / p.name))
    for pat in ("*.vrs", "*open_loop_trajectory.csv", "*online_calibration.jsonl"):
        for p in list(tmp.rglob(pat)):
            if p.parent != tmp and not (tmp / p.name).exists():
                shutil.move(str(p), str(tmp / p.name))
    return tmp


def load_seq(seq_dir):
    A.KEEP_FRAMES = False
    d = A.load(seq_dir)
    st, share, centre = A.states(d)
    d["kidx"] = {u: k for k, u in enumerate(d["tracked"])}
    return d, st, centre


def select_one(seq, unit, items, cands, work, readable=False):
    tmp = Path(os.environ.get("ADT_TMP") or (Path(work) / "tmp")) / seq
    try:
        fetch_unpack(seq, items, tmp)
        d, st, centre = load_seq(tmp)
        rect = Rect(d)
        res = [evaluate(d, st, centre, rect, c, [k for k in c["kinds"]], readable) for c in cands]
        return seq, {"F": int(d["F"]), "evals": res}
    except Exception:                    # noqa: BLE001
        return seq, {"error": traceback.format_exc(limit=5)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def choose(plan, evals):
    """The plan's sequence rule and quotas over the evaluated candidates."""
    quota, order, kk = plan["quota"], plan["order"], set(plan["k_kinds"])
    ok = {}                                             # kind -> eligible candidates, hash order
    for e in sorted(evals, key=lambda e: e["h"]):
        for kind, v in e.get("kinds", {}).items():
            if v.get("ok"):
                ok.setdefault(kind, []).append(e)
    seqs = sorted({e["seq"] for e in ok.get("K2s", [])})
    picked, used_k, added = {}, set(), []

    def grow(kind, need):
        while True:
            inside = [e for e in ok.get(kind, []) if e["seq"] in seqs and (kind not in kk or e["h"] not in used_k)]
            if len(inside) >= need:
                return
            counts = {}
            for e in ok.get(kind, []):
                if e["seq"] not in seqs and (kind not in kk or e["h"] not in used_k):
                    counts[e["seq"]] = counts.get(e["seq"], 0) + 1
            if not counts:
                return
            best = max(counts, key=lambda s: (counts[s], hashlib.sha256(s.encode()).hexdigest()))
            seqs.append(best)
            added.append({"kind": kind, "seq": best, "eligible_there": counts[best]})

    for kind in order:
        q = quota[kind]
        if kind == "K3m":
            # strict moves first; partly seen ones ranked after them only if fewer than the quota of
            # strict ones are eligible anywhere once K2 has taken its own (a stretch serves one K kind)
            if sum(1 for e in ok.get("K3m", []) if e["h"] not in used_k) < q:
                ok["K3m"] = ok.get("K3m", []) + ok.get("K3m_partly", [])
        if kind == "K3c":
            grow("K3c", quota["K3c"])
            pool = [e for e in ok.get("K3c", []) if e["seq"] in seqs and e["h"] not in used_k]
            sel = []
            for m in picked.get("K3m", []):
                d3 = m["kinds"].get("K3m", m["kinds"].get("K3m_partly"))["q3"] - m["a"]
                same = [e for e in pool if e["unit"] == m["unit"]] or pool
                if not same:
                    break
                best = min(same, key=lambda e: (abs((e["kinds"]["K3c"]["q3"] - e["a"]) - d3), e["h"]))
                pool.remove(best)
                sel.append(best)
                best["_match"] = m["h"]
            picked["K3c"] = sel
            used_k |= {e["h"] for e in sel}
            continue
        if q is not None:
            grow(kind, q)
        pool = [e for e in ok.get(kind, []) if e["seq"] in seqs and (kind not in kk or e["h"] not in used_k)]
        sel = pool if q is None else pool[:q]
        picked[kind] = sel
        if kind in kk:
            used_k |= {e["h"] for e in sel}
    return sorted(seqs), picked, added


def choose_read(plan, evals):
    """The readable rule's draw (plan query_rule "readable"): K1r and K1c in hash order among the candidates eligible
    in the plan's `sequences` (those already rendered), leaving out `exclude_h` (the K1 stretches shown before), up to
    each quota; K2p and K2s every eligible one there; the K3 stretches carried whole from the first draw (`fixed`)."""
    seqs = list(plan["sequences"])
    excl = set(plan.get("exclude_h", []))
    picked = {kind: rows for kind, rows in plan.get("fixed", {}).items()}
    used = {e["h"] for rows in picked.values() for e in rows}
    for kind in ("K1r", "K1c", "K2p", "K2s"):
        pool = [e for e in sorted(evals, key=lambda e: e["h"]) if e["seq"] in seqs and e["h"] not in excl | used
                and e.get("kinds", {}).get(kind, {}).get("ok")]
        quota = plan["quota"].get(kind)
        picked[kind] = pool if quota is None else pool[:quota]
        used |= {e["h"] for e in picked[kind]}
    return sorted(seqs), picked, []


def cmd_select(work, urls, plan_path, workers):
    plan = json.loads(Path(plan_path).read_text())
    readable = plan.get("query_rule") == "readable"
    split = json.loads((_HERE / "adt_census_split.json").read_text())["sequences"]
    items = json.loads(Path(urls).read_text())
    by_seq = {}
    for it in items:
        if split[it["seq"]]["share"] != "development":
            raise SystemExit(f"{it['seq']} is not development material: refused")
        if it["group"] in SEL_GROUPS:
            by_seq.setdefault(it["seq"], []).append(it)
    cands = {}
    for c in plan["candidates"]:
        cands.setdefault(c["seq"], []).append(c)
    out = Path(work) / "out" / "select"
    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in sorted(cands) if not (out / f"{s}.json").exists()]
    log(f"select: {len(todo)} sequences to evaluate")
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pp:
        futs = {pp.submit(select_one, s, split[s]["unit"], by_seq[s], cands[s], str(work), readable): s for s in todo}
        for n, f in enumerate(as_completed(futs)):
            seq, r = f.result()
            (out / f"{seq}.json").write_text(json.dumps(r, default=float))
            log(f"select {n + 1}/{len(futs)} {seq}" + (" ERROR " + r["error"].strip().splitlines()[-1] if "error" in r else ""))
    evals, errors = [], {}
    for s in sorted(cands):
        r = json.loads((out / f"{s}.json").read_text())
        if "error" in r:
            errors[s] = r["error"]
            continue
        evals += r["evals"]
    seqs, picked, added = choose_read(plan, evals) if readable else choose(plan, evals)
    tally = {}
    for e in evals:
        for kind, v in e.get("kinds", {}).items():
            t = tally.setdefault(kind, {"candidates": 0, "eligible": 0, "why_not": {}})
            t["candidates"] += 1
            if v.get("ok"):
                t["eligible"] += 1
            else:
                w = v.get("why") or e.get("error") or "?"
                t["why_not"][w] = t["why_not"].get(w, 0) + 1
        if "error" in e:
            t = tally.setdefault("_errors", {})
            t[e["error"]] = t.get(e["error"], 0) + 1
    sel = {"plan_sha256": hashlib.sha256(Path(plan_path).read_bytes()).hexdigest(), "sequences": seqs,
           "query_rule": plan.get("query_rule", "half"),
           "sequences_added": added, "sequence_errors": errors, "tally": tally,
           "picked": {k: [e["h"] for e in v] for k, v in picked.items()},
           "stretches": {e["h"]: e for v in picked.values() for e in v},
           "eligible_by_kind_in_sequences": {k: sum(1 for e in evals if e["seq"] in seqs and e.get("kinds", {}).get(k, {}).get("ok"))
                                             for k in tally if not k.startswith("_")}}
    (Path(work) / "out" / "selection.json").write_text(json.dumps(sel, default=float))
    log(f"selected {len(seqs)} sequences; " + ", ".join(f"{k} {len(v)}" for k, v in picked.items()))


# ---------------------------------------------------------------------------------------------
# render

def ol_poses(seq_dir, d):
    """Camera-to-world of the upright pinhole from MPS's open-loop trajectory at each RGB frame (its
    odometry frame), by the nearest trajectory sample in device time; and the largest time gap."""
    import pandas as pd
    p = next(iter(sorted(seq_dir.rglob("open_loop_trajectory.csv"))), None)
    if p is None:
        raise FileNotFoundError("no open_loop_trajectory.csv")
    tr = pd.read_csv(p)
    col = lambda s: next(c for c in tr.columns if c.lower() == s)       # noqa: E731
    ts = tr[col("tracking_timestamp_us")].to_numpy(np.int64) * 1000
    o = np.argsort(ts)
    ts = ts[o]
    R = A.quat_R(*(tr[col(f"q{a}_odometry_device")].to_numpy(float)[o] for a in "wxyz"))
    t = np.stack([tr[col(f"t{a}_odometry_device")].to_numpy(float)[o] for a in "xyz"], 1)
    i = np.searchsorted(ts, d["ts"]).clip(1, len(ts) - 1)
    i = np.where(np.abs(ts[i - 1] - d["ts"]) <= np.abs(ts[i] - d["ts"]), i - 1, i)
    gap = np.abs(ts[i] - d["ts"])
    _, T_dc, _ = A.calibration(seq_dir)
    Rw = R[i] @ T_dc[:3, :3]
    c2w = np.tile(np.eye(4), (d["F"], 1, 1))
    c2w[:, :3, :3] = Rw @ SR.R_ROT
    c2w[:, :3, 3] = t[i] + R[i] @ T_dc[:3, 3]
    return c2w, int(gap.max()), len(ts)


def c2w_gt_all(d):
    c2w = np.tile(np.eye(4), (d["F"], 1, 1))
    c2w[:, :3, :3] = np.transpose(d["R_cw"], (0, 2, 1)) @ SR.R_ROT
    c2w[:, :3, 3] = d["cam"]
    return c2w


def place_err(c2w_gt, c2w_ol, a, ts, X):
    """m3: where the old place X (world) sits in the camera at frames ts, from the open-loop
    trajectory aligned at a, against the ground truth; metres."""
    Xh = np.r_[X, 1.0]
    x_ol = c2w_ol[a] @ np.linalg.inv(c2w_gt[a]) @ Xh            # the place in the open-loop frame, seen at a
    ts = np.asarray(ts, int)
    p_gt = np.einsum("fij,j->fi", np.linalg.inv(c2w_gt[ts]), Xh)[:, :3]
    p_ol = np.einsum("fij,j->fi", np.linalg.inv(c2w_ol[ts]), x_ol)[:, :3]
    return np.linalg.norm(p_ol - p_gt, axis=1)


def render_seq(seq_dir: Path, seq: str, stretches: list, picked_of: dict, out_dir: Path) -> dict:
    import cv2
    import pandas as pd
    t0 = time.time()
    d, st, centre = load_seq(seq_dir)
    rect = Rect(d)
    F = d["F"]
    g = np.nanmedian(pd.read_csv(seq_dir / "aria_trajectory.csv")[["gravity_x_world", "gravity_y_world", "gravity_z_world"]].to_numpy(float), 0)
    up = -g / np.linalg.norm(g)
    c2w_gt = c2w_gt_all(d)
    c2w_ol, ol_gap_ns, ol_n = ol_poses(seq_dir, d)
    S = SR.Streams(seq_dir)
    movable = set(d["dyn"])
    rgb_f, dep_f, mask_f, ps_f = set(), set(), set(), {}
    rows = []

    def rect_sighting(k, uid, upto):
        """The last frame <= upto, within RECT_BACK, on which the thing is seen (the census's state, on the fisheye)
        with at least half its grid inside the rectified frame: the last sighting the rectified camera has."""
        fr = np.arange(max(0, upto - RECT_BACK), upto + 1)
        tg = thing_grid(d, k, uid, fr)
        okp = ~np.isnan(tg[:, 0, 0])
        sh = np.zeros(len(fr))
        if okp.any():
            sh[okp] = rect.share(tg[okp], fr[okp])
        good = np.flatnonzero((st[k, fr] == A.S["seen"]) & (sh >= IN_VIEW))
        return int(fr[good[-1]]) if len(good) else None

    for e in stretches:
        uid, a, b = e["uid"], e["a"], e["b"]
        k = d["kidx"][uid]
        box = (np.array(e["box"]["aabb"]), np.array(e["box"]["R"]), np.array(e["box"]["t"]))
        P = A.grid_world(*box)
        kinds = picked_of[e["h"]]
        La = rect_sighting(k, uid, a)                 # the strips' first panel and SAM 3's prompt frame
        Lf = rect_sighting(k, uid, e["L0"])           # the depth rule's lifting frame (the thing at its old place)
        r = {"h": e["h"], "seq": seq, "unit": e["unit"], "uid": uid, "type": e["type"], "kinds": kinds, "a": a, "b": b,
             "L0": e["L0"], "La": La, "Lf": Lf, "box": e["box"], "object": d["objects"][uid].get("instance_name"),
             "category": d["objects"][uid].get("category"), "q": e.get("q"), "at_q": e.get("at_q"),
             "match": e.get("_match"), "kind_detail": {k_: e["kinds"].get(k_) for k_ in kinds}}
        sup = SR.supporter(d, box, uid, e["L0"], up)
        r["support"] = sup
        rgb_f.add(a)
        dep_f.add(a)
        mask_f.add((a, uid))
        for f in {La, Lf} - {None}:
            rgb_f.add(f)
            dep_f.add(f)
            mask_f.add((f, uid))
        a_s = La if La is not None else a             # the strips' and the excerpt's start
        frames_q = list(e["q1b"])
        for f in frames_q:
            rgb_f.add(f)
            dep_f.add(f)
            ps_f[(f, e["h"])] = (P, box, uid, sup["uid"])
        r["q1b"] = frames_q
        r["q1b_frames_all"] = e["q1b_frames_all"]
        # strips
        r["strips"] = {}
        for kind in kinds:
            if kind not in ("K1r", "K1c", "K2s", "K2p", "K3m", "K3c"):
                continue
            q = e["kinds"].get(kind, e["kinds"].get("K3m_partly", {})).get("q3") if kind.startswith("K3") else e["q"]
            fr = strip_frames(a_s, q)
            for f in fr:
                rgb_f.add(f)
            tga = thing_grid(d, k, uid, [a_s])[0]
            r["strips"][kind] = {"frames": fr, "q": int(q), "outline_a": rect.hull(tga, a_s), "outline_q": rect.hull(P, q),
                                 "old_place_share_q": round(float(rect.share(P, [q])[0]), 3)}
            ps_f[(q, e["h"])] = (P, box, uid, sup["uid"])
            tq = centre[k, q]
            r["strips"][kind]["key"] = {
                "disp_m": None if np.isnan(tq[0]) else round(float(np.linalg.norm(tq - P[13])), 3),
                "state": A.STATES[int(st[k, q])],
                "vis": None if np.isnan(d["vis_skel"][q, k]) else float(d["vis_skel"][q, k]),
                "thing_share_q": round(float(rect.share(np.nan_to_num(thing_grid(d, k, uid, [q])), [q])[0]), 3)}
        # m1 excerpt
        for kind in kinds:
            if kind.startswith("m1"):
                rr = e["kinds"][kind]["r"]
                ex = [a_s] + [f for f in range(a, min(F, rr + FPS + 1), STEP) if f > a_s]
                for f in ex:
                    rgb_f.add(f)
                    mask_f.add((f, uid))
                tgx = thing_grid(d, k, uid, ex)
                okp = ~np.isnan(tgx[:, 0, 0])
                shr = np.zeros(len(ex))
                if okp.any():
                    shr[okp] = rect.share(tgx[okp], np.array(ex)[okp])
                r["m1"] = {"kind": kind, "r": int(rr), "frames": ex,
                           "vis": [None if np.isnan(d["vis_skel"][f, k]) else float(d["vis_skel"][f, k]) for f in ex],
                           "state": [A.STATES[int(st[k, f])] for f in ex],
                           "thing_share": [round(float(x), 3) for x in shr]}
        # the twin along the Q1b frames
        r["q1b_twin"] = [{"t": int(f), "disp_m": None if np.isnan(centre[k, f, 0]) else round(float(np.linalg.norm(centre[k, f] - P[13])), 3),
                          "state": A.STATES[int(st[k, f])],
                          "vis": None if np.isnan(d["vis_skel"][f, k]) else float(d["vis_skel"][f, k]),
                          "old_share": round(float(rect.share(P, [f])[0]), 3)} for f in frames_q]
        # m3: the open-loop trajectory's place error at the old place
        a_m = Lf if Lf is not None else a              # the place is remembered as last seen there
        lags = [int(a_m + L) for L in LAGS if a_m + L < F]
        r["m3_lag_s"] = [round(L / FPS, 2) for L in LAGS[:len(lags)]]
        r["m3_err_m"] = [round(float(x), 4) for x in place_err(c2w_gt, c2w_ol, a_m, lags, P[13])] if lags else []
        r["m3_err_q1b_m"] = [round(float(x), 4) for x in place_err(c2w_gt, c2w_ol, a_m, frames_q, P[13])] if frames_q else []
        rows.append(r)
    # place labels (route 8's, at full resolution)
    labels = {}
    for (f, h), (P, box, uid, sup_uid) in sorted(ps_f.items()):
        dep, _ = S.at("depth", d["ts"][f])
        seg, _ = S.at("seg", d["ts"][f])
        ps = SR.place_state(d, f, P, box, uid, dep, seg, movable, up, sup_uid)
        labels.setdefault(h, {})[str(f)] = ps
    for r in rows:
        r["place_state"] = labels.get(r["h"], {})
    # the frames
    mx, my, okmap = SR.rect_map(d["P"])
    ui, vi = np.clip(np.round(mx).astype(int), 0, A.W - 1), np.clip(np.round(my).astype(int), 0, A.H - 1)
    idx = sorted(rgb_f)
    jpgs, offs = [], [0]
    for f in idx:
        rgb, _ = S.at("rgb", d["ts"][f])
        rr = cv2.remap(np.ascontiguousarray(rgb), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        rr[~okmap] = 0
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(rr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, SR.JPEG_Q])
        jpgs.append(buf.tobytes())
        offs.append(offs[-1] + len(jpgs[-1]))
    didx = sorted(dep_f)
    depth = np.zeros((len(didx), SIZE, SIZE), np.uint16)
    for n, f in enumerate(didx):
        dep, _ = S.at("depth", d["ts"][f])
        dr = dep[vi, ui].astype(np.uint16)
        dr[~okmap] = 0
        depth[n] = dr
    mkeys, mbits = [], []
    by_f = {}
    for f, uid in mask_f:
        by_f.setdefault(f, set()).add(uid)
    for f in sorted(by_f):
        seg, _ = S.at("seg", d["ts"][f])
        sr = seg[vi, ui].astype(np.uint64)
        for uid in sorted(by_f[f]):
            m = (sr == np.uint64(uid)) & okmap
            mkeys.append([f, uid])
            mbits.append(np.packbits(m.ravel()))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "frames.tmp.npz", idx=np.array(idx, np.int64), c2w_gt=c2w_gt[idx], c2w_ol=c2w_ol[idx],
                        rgb=np.frombuffer(b"".join(jpgs), np.uint8) if jpgs else np.zeros(0, np.uint8),
                        rgb_off=np.array(offs, np.int64), depth_idx=np.array(didx, np.int64), depth_mm=depth,
                        mask_key=np.array(mkeys, np.int64).reshape(-1, 2),
                        mask_bits=np.stack(mbits) if mbits else np.zeros((0, SIZE * SIZE // 8), np.uint8))
    (out_dir / "frames.tmp.npz").replace(out_dir / "frames.npz")
    rec = {"sequence": seq, "frames": len(idx), "depth_frames": len(didx), "masks": len(mkeys),
           "place_labels": len(ps_f), "renders": S.which, "max_dt_ns": S.max_dt, "ol_samples": ol_n,
           "ol_max_gap_ns": ol_gap_ns, "up": up.tolist(), "K": SR.K_pin().tolist(), "size": SIZE,
           "fisheye_P": [float(x) for x in d["P"]], "is_multi_person": bool(d["meta"].get("is_multi_person")),
           "seconds": round(time.time() - t0)}
    (out_dir / "items.json").write_text(json.dumps({"record": rec, "rows": rows}, default=float))
    return rec


def crop_map(P, window, n: int = 384):
    """The fisheye pixels a square crop of the 512 pinhole reads, sampled n x n: the crop at the raw frame's own detail
    (about 2.4 times the 512 pinhole's at its centre) rather than an enlargement of the 512 frame."""
    x0, y0, side = window
    K = SR.K_pin()
    t = (np.arange(n) + 0.5) * side / n
    j, i = np.meshgrid(x0 + t, y0 + t)
    dd = np.stack([(j - K[0, 2]) / K[0, 0], (i - K[1, 2]) / K[1, 1], np.ones_like(j)], -1) @ SR.R_ROT.T
    uv = A.fisheye624_project(dd.reshape(-1, 3), P).reshape(n, n, 2)
    return uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32)


def rect_sighting(d, st, rect, k, uid, upto):
    """The last frame <= upto, within RECT_BACK, on which the thing is seen (the census's state, on the fisheye) with at
    least half its grid inside the rectified frame (render_seq's own, at module level for render_read_seq)."""
    fr = np.arange(max(0, upto - RECT_BACK), upto + 1)
    tg = thing_grid(d, k, uid, fr)
    okp = ~np.isnan(tg[:, 0, 0])
    sh = np.zeros(len(fr))
    if okp.any():
        sh[okp] = rect.share(tg[okp], fr[okp])
    good = np.flatnonzero((st[k, fr] == A.S["seen"]) & (sh >= IN_VIEW))
    return int(fr[good[-1]]) if len(good) else None


def readable_rect_sighting(d, st, rect, k, uid, upto, sharp_ok, unc_of, at_place=None):
    """The readable last sighting (the design's second revision, 20 November 2026; lm_stage1a_readable): the latest frame
    <= upto, within RECT_BACK, on which the thing is seen (the census's state) at its old place (`at_place`: its centre
    within MOVED of the old place's, so that panel 1 and the query's outline are the same place; Codex, 20 November,
    blocking 1), with its box grid whole and well inside the
    rectified frame and large enough (R1-R2, `geometric_grid`), the frame sharp (R3) and nothing nearer across the box's
    outline in the rendered depth (R4, `unc_of` on the thing's own grid at that frame). Every frame read is before the
    absence, where the thing is present whatever its label. Returns (frame or None, failures by test)."""
    fr = np.arange(max(0, upto - RECT_BACK), upto + 1)
    tg = thing_grid(d, k, uid, fr)
    okp = ~np.isnan(tg[:, 0, 0])
    geo = np.zeros(len(fr), bool)
    if okp.any():
        uv, _, front = rect.proj(tg[okp], fr[okp])
        geo[okp] = Q.geometric_grid(uv, front, SIZE, SIZE)
    pos = {int(f): i for i, f in enumerate(fr)}
    seen = [int(f) for f in fr if st[k, f] == A.S["seen"] and (at_place is None or at_place(int(f)))]
    return Q.last_readable(seen, lambda f: bool(geo[pos[f]]), sharp_ok, lambda f: unc_of(tg[pos[f]])(f))


def render_read_seq(seq_dir: Path, seq: str, stretches: list, picked_of: dict, out_dir: Path,
                    last_readable: bool = False) -> dict:
    """The readable rule's strips (selection query_rule "readable"): for each drawn K1r, K1c and K2p stretch the query is
    the first of its geometric candidates (`geo`; for K2p before the next sighting) whose rectified frame is sharp (R3,
    against the sequence's median over a frame a second) and whose old place is not covered by anything nearer in the
    rendered depth (R4); then the kind's own eligibility at that query. The K3 stretches keep their first draw's frames.
    Every strip gets the crop panel (`crop_map`). Writes frames.npz (idx, rgb JPEGs of the strips' frames, crop JPEGs
    keyed by stretch and kind) and items.json (per strip its frames, query, outlines, crop window and key)."""
    import cv2
    t0 = time.time()
    d, st, centre = load_seq(seq_dir)
    rect = Rect(d)
    F = d["F"]
    S = SR.Streams(seq_dir)
    mx, my, okmap = SR.rect_map(d["P"])
    ui, vi = np.clip(np.round(mx).astype(int), 0, A.W - 1), np.clip(np.round(my).astype(int), 0, A.H - 1)
    cache = {}

    def raw(f):
        return S.at("rgb", d["ts"][f])[0]

    def rgb(f):
        if f not in cache:
            rr = cv2.remap(np.ascontiguousarray(raw(f)), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            rr[~okmap] = 0
            cache[f] = rr
        return cache[f]

    ref = float(np.median([Q.sharpness(rgb(f)) for f in range(0, F, FPS)]))
    cache.clear()
    sharp = {}

    def sharp_ok(f):
        if f not in sharp:
            sharp[f] = Q.sharpness(rgb(f))
            cache.pop(f, None)
        return Q.sharp_ok(sharp[f], ref)

    def unc_of(P):
        def unc(f):
            poly = rect.hull(P, f)
            if poly is None:
                return False
            m = np.zeros((SIZE, SIZE), np.uint8)
            cv2.fillPoly(m, [np.round(np.array(poly) - 0.5).astype(np.int32)], 1)
            dep = S.at("depth", d["ts"][f])[0][vi, ui].astype(np.float32) / 1000.0
            dep[~okmap] = 0
            pc = np.einsum("ij,gj->gi", rect.R[f], P) + rect.t[f]
            return Q.uncovered(dep[m > 0], float(pc[:, 2].min()), abs_m=Q.COVER_ABS_M, rel=0.0)
        return unc

    rows, rgb_f, crops = [], set(), {}
    for e in stretches:
        uid, a, b = e["uid"], e["a"], e["b"]
        k = d["kidx"][uid]
        box = (np.array(e["box"]["aabb"]), np.array(e["box"]["R"]), np.array(e["box"]["t"]))
        P = A.grid_world(*box)
        La = rect_sighting(d, st, rect, k, uid, a)
        a_s = La if La is not None else a
        L1, l1_fails = None, None
        if last_readable:                             # the second revision: panel 1 is the readable last sighting
            def at_place(f, k=k, P=P):
                c = centre[k, f]
                return bool(not np.isnan(c[0]) and np.linalg.norm(c - P[13]) < MOVED)
            L1, l1_fails = readable_rect_sighting(d, st, rect, k, uid, a, sharp_ok, unc_of, at_place)
        for kind in picked_of[e["h"]]:
            r = {"h": e["h"], "seq": seq, "unit": e["unit"], "uid": uid, "type": e["type"], "kind": kind, "a": a, "b": b,
                 "La": La, "object": d["objects"][uid].get("instance_name"), "category": d["objects"][uid].get("category"),
                 "q_half": e.get("q_half"), "q_geo": e.get("q"), "match": e.get("_match")}
            if last_readable:
                r["L1"], r["last_readable_fails"] = L1, l1_fails
                if L1 is not None:                    # the reference check: panel 1's thing at the query's old place
                    r["L1_disp_m"] = round(float(np.linalg.norm(centre[k, L1] - P[13])), 3)
            if last_readable and L1 is None:
                r["why"], r["q"] = "no readable last sighting", None
                rows.append(r)
                continue
            if kind.startswith("K3"):
                fx = e["fixed_strip"]
                q, fr = int(fx["q"]), list(fx["frames"])
                r["why"] = None
            else:
                cands = [f for f in e.get("geo", []) if not (kind.startswith("K2") and f >= b)]
                q, tried = Q.first_readable(cands, lambda f: True, sharp_ok, unc_of(P), max_tests=READ_TESTS)
                r["read_fails"] = tried
                if q is None:
                    r["why"] = "no readable frame" + (" before the next sighting" if kind.startswith("K2") else "")
                else:
                    disp = np.linalg.norm(centre[k, q] - P[13]) if not np.isnan(centre[k, q, 0]) else np.nan
                    r["why"] = {"K1r": None if disp >= MOVED else "not 0.10 m from its old place at the query",
                                "K1c": None if st[k, q] == A.S["seen"] else "not seen at the query"}.get(kind)
                fr = strip_frames(a_s, q) if q is not None else []
                if last_readable and q is not None:  # panel 1 the readable sighting; the absence's panels unchanged
                    fr = [L1] + fr[1:]
            r["q"] = q
            if q is None or r["why"]:
                rows.append(r)
                continue
            uv, _, front = rect.proj(P, [q])
            inside = front[0] & (uv[0, :, 0] >= 0) & (uv[0, :, 0] < SIZE) & (uv[0, :, 1] >= 0) & (uv[0, :, 1] < SIZE)
            bx = Q.place_box(np.clip(uv[0], 0, SIZE), inside if inside.any() else front[0])
            win = Q.crop_window(bx, SIZE, SIZE) if bx else (SIZE // 2 - Q.CROP_MIN // 2, SIZE // 2 - Q.CROP_MIN // 2, Q.CROP_MIN)
            cmx, cmy = crop_map(d["P"], win)
            cr = cv2.remap(np.ascontiguousarray(raw(q)), cmx, cmy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            _, buf = cv2.imencode(".jpg", cv2.cvtColor(cr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, SR.JPEG_Q])
            crops[f"{e['h']}|{kind}"] = buf.tobytes()
            f1 = L1 if last_readable else a_s         # panel 1: La, or the readable last sighting
            tga = thing_grid(d, k, uid, [f1])[0]
            oq = rect.hull(P, q)
            sc = 384 / win[2]
            tq = centre[k, q]
            r.update({"frames": fr, "outline_a": rect.hull(tga, f1), "outline_q": oq, "crop": [int(x) for x in win],
                      "outline_crop": [[round((x - win[0]) * sc, 1), round((y - win[1]) * sc, 1)] for x, y in oq] if oq else None,
                      "old_place_share_q": round(float(rect.share(P, [q])[0]), 3), "sharp_q": sharp.get(q), "sharp_ref": ref,
                      "key": {"disp_m": None if np.isnan(tq[0]) else round(float(np.linalg.norm(tq - P[13])), 3),
                              "state": A.STATES[int(st[k, q])],
                              "vis": None if np.isnan(d["vis_skel"][q, k]) else float(d["vis_skel"][q, k]),
                              "thing_share_q": round(float(rect.share(np.nan_to_num(thing_grid(d, k, uid, [q])), [q])[0]), 3)}})
            rgb_f |= set(fr)
            rows.append(r)
    idx = sorted(rgb_f)
    jpgs, offs = [], [0]
    for f in idx:
        _, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb(f), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, SR.JPEG_Q])
        cache.pop(f, None)
        jpgs.append(buf.tobytes())
        offs.append(offs[-1] + len(jpgs[-1]))
    ck = sorted(crops)
    coffs = [0]
    for c in ck:
        coffs.append(coffs[-1] + len(crops[c]))
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "frames.tmp.npz", idx=np.array(idx, np.int64), rgb=np.frombuffer(b"".join(jpgs), np.uint8),
             rgb_off=np.array(offs, np.int64), crop_key=np.array(ck), crop=np.frombuffer(b"".join(crops[c] for c in ck), np.uint8),
             crop_off=np.array(coffs, np.int64))
    os.replace(out_dir / "frames.tmp.npz", out_dir / "frames.npz")
    rec = {"sequence": seq, "frames": len(idx), "strips": sum(1 for r in rows if r["q"] is not None and not r.get("why")),
           "rows": len(rows), "sharp_ref": ref, "seconds": round(time.time() - t0, 1)}
    (out_dir / "items.json").write_text(json.dumps({"record": rec, "rows": rows}, default=float))
    return rec


def render_one(seq, items, stretches, picked_of, work, readable=False, last_readable=False):
    tmp = Path(os.environ.get("ADT_TMP") or (Path(work) / "tmp")) / seq
    unit = Path(work) / "out" / "units" / seq
    try:
        if (unit / "DONE").exists():
            return seq, {"skipped": True}
        fetch_unpack(seq, items, tmp)
        stage = Path(work) / "out" / "stage" / seq
        if readable:
            rec = render_read_seq(tmp, seq, stretches, picked_of, stage, last_readable=last_readable)
        else:
            rec = render_seq(tmp, seq, stretches, picked_of, stage)
        unit.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(unit, ignore_errors=True)
        shutil.move(str(stage), str(unit))
        (unit / "DONE").write_text("done")
        return seq, rec
    except Exception:                    # noqa: BLE001
        return seq, {"error": traceback.format_exc(limit=6)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def cmd_render(work, urls, sel_path, workers, only):
    sel = json.loads(Path(sel_path).read_text())
    split = json.loads((_HERE / "adt_census_split.json").read_text())["sequences"]
    items = json.loads(Path(urls).read_text())
    picked_of = {}
    for kind, hs in sel["picked"].items():
        for h in hs:
            picked_of.setdefault(h, []).append(kind)
    by_seq = {}
    for e in sel["stretches"].values():
        by_seq.setdefault(e["seq"], []).append(e)
    seqs = [s for s in sel["sequences"] if s in by_seq]
    if only == ["first"]:                # the smoke unit: the selected sequence with the most kinds, then the fewest frames
        seqs = sorted(seqs, key=lambda s: (-len({k for e in by_seq[s] for k in picked_of[e["h"]]}),
                                           sum(len(e.get("q1b", [])) for e in by_seq[s]), s))[:1]
    elif only:
        seqs = [s for s in seqs if s in only]
    files = {}
    for it in items:
        if split[it["seq"]]["share"] != "development":
            raise SystemExit(f"{it['seq']} is not development material: refused")
        if it["seq"] in seqs and it["group"] in RENDER_GROUPS:
            files.setdefault(it["seq"], []).append(it)
    for s in seqs:
        if len(files.get(s, [])) != len(RENDER_GROUPS):
            raise SystemExit(f"{s}: {len(files.get(s, []))} of {len(RENDER_GROUPS)} groups in the address list")
    (Path(work) / "out" / "units").mkdir(parents=True, exist_ok=True)
    log(f"render: {len(seqs)} sequences, {sum(i['size'] for s in seqs for i in files[s]) / 1e9:.1f} GB")
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pp:
        futs = {pp.submit(render_one, s, files[s], by_seq[s], picked_of, str(work), sel.get("query_rule") == "readable",
                          sel.get("last_rule") == "readable"): s
                for s in seqs}
        for n, f in enumerate(as_completed(futs)):
            seq, r = f.result()
            (Path(work) / "out" / f"render_{seq}.json").write_text(json.dumps(r, default=float))
            log(f"render {n + 1}/{len(futs)} {seq}" + (" ERROR " + r["error"].strip().splitlines()[-1] if "error" in r
                                                       else f" {r.get('frames', '-')} frames {r.get('seconds', '-')} s"))


def main():
    mode, work, urls, path, workers = sys.argv[1], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), int(sys.argv[6])
    if mode == "select":
        cmd_select(work, urls, path, workers)
    elif mode == "render":
        only = [s for s in (sys.argv[7] if len(sys.argv) > 7 else "").split(",") if s]
        cmd_render(work, urls, path, workers, only)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
