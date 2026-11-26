"""Study G, route 10's first study (docs/study-g-revisit-geometry.md): which geometry lets route 8's
retuned depth rule (DRt) compare a remembered place with a later view on Aria Digital Twin's (ADT)
development share? The features of every arm, the scales they need, the development references and
checks, and the screen's reading once the design is frozen.

Material: route 8's rectified frames and labels (`support_real_extract.py`: frames.npz, units.json),
its Depth Anything V2 maps (depth.npz: `rel` relative, `met` metric-indoor), this study's GPU stage
(`revisit_geometry_gpu.py`: g.npz, and paint.npz, the floor on the painted frames) and, for the
privileged G3, the glasses' semi-dense points projected into each kept frame
(`revisit_geometry_mps.py`: mps.npz). Rows are route 8's eligible rows, exactly those listed in
`revisit_geometry_rows.json`; the mask at the stored frame L and every pose are ADT's (privileged).

**Arms**, each a depth for the stored frame L (to lift the place) and for the test frame t (to read
it), and the cameras it is read with:
  R       ADT's rendered depth (the reference: route 8's oracleT, 0.952 at its privileged lookup)
  G0rec   Depth Anything V2 metric x route 8's all-development scale, fitted on your own copy and given as
          PERCEPT_G0_SCALE (below; its est/DRt was 0.401 on the project's development share)
  G0      the same x one scale fitted on the training half of the sessions (the deciding comparator)
  G1s     DA3 run on each view alone with its own pose and the true intrinsics as camera input,
          x a fitted scale (G1-solo)
  G1      DA3 run on (L, t) together with ADT's poses and the true intrinsics as camera input,
          x a fitted scale
  G1ps    G1's depth put at the poses' scale by the two baselines' ratio (reported)
  G1own   DA3 on (L, t) together with no camera input, its own poses and intrinsics, x a fitted
          scale (reported: the arm that needs no pose at all)
  G1u     that pass's two maps (together, no camera input, one shared scale) read with ADT's poses
          and intrinsics, x a fitted scale (reported: it separates the pose input from the joint
          pass, though the model then works in its own intrinsics)
  G2      Depth Anything V2's relative map fixed on the floor (`floor_fit`): the floor's line in
          (g, r) gives the map's affine law up to the camera's height, which comes from the metric
          model's floor heights (times a floor scale fitted on the training half) on this and
          earlier kept frames of the recording (`G2_WINDOW`); frames with no floor fall back to G0
  G2p     G2 with each frame's own height from the rendered depth (privileged diagnostic)
  G3      the relative map fixed per frame by the glasses' semi-dense points (privileged
          diagnostic: offline, whole-recording, greyscale cameras); frames without fall back to G0
Each lifts the mask as route 8 does (`support_real.lift`), finds the footprint at t through t's
pose, and gives DRt's free shares for every margin of route 8's grid (`support_real.free_shares`).

**Cross-fitting as one pipeline.** Every fitted constant -- each arm's scale and G2's height
fallback -- is fitted on one half of the sessions (`scales`); the features are computed twice
(`feat-0`, `feat-1`), each with one half's constants; DRt's margin and threshold for an arm are
fitted on a half's rows in that half's features and applied to the other half's rows in the same
features. No constant a row is read with has seen that row's half.

    python experiments/revisit_geometry.py ratios <frames> <da2> <g> <out> [--mps DIR] [--workers N]
    python experiments/revisit_geometry.py scales <out>
    python experiments/revisit_geometry.py features <frames> <da2> <g> <out> [--mps DIR] [--paint DIR] [--workers N]
    python experiments/revisit_geometry.py calibrate <out> --refs-only
    python experiments/revisit_geometry.py calibrate <out> --frozen COMMIT
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import support_real as SR  # noqa: E402
from percept.system import hidden as HD  # noqa: E402

DESIGN = "docs/study-g-revisit-geometry.md"
ROWS = ROOT / "experiments" / "revisit_geometry_rows.json"
SIZE = SR.SIZE
# Route 8's all-development scale for the G0rec arm (the median, over the development share's lifting masks, of each
# mask's median ratio of ADT's rendered depth to the metric model's depth). It is not shipped, since it was fitted on
# the project's copy of the dataset: fit your own with `python experiments/support_real.py scale FRAMES_ROOT
# DEPTH_ROOT --out scale.json` and give its "scale" as PERCEPT_G0_SCALE (docs/rebuilding-rows.md). The features refuse
# without it, and a value that is not a positive finite number is refused; no other arm reads it.


def _g0_scale():
    v = os.environ.get("PERCEPT_G0_SCALE")
    if not v:
        return None
    try:
        s = float(v)
    except ValueError:
        s = float("nan")
    if not (0.0 < s < float("inf")):
        raise SystemExit("PERCEPT_G0_SCALE must be a positive finite number (docs/rebuilding-rows.md)")
    return s


G0_RECORDED = _g0_scale()
G0_MISSING = ("the G0rec arm needs PERCEPT_G0_SCALE, the metric depth's all-development scale fitted on your own copy "
              "(python experiments/support_real.py scale; docs/rebuilding-rows.md)")
ARMS = ("R", "G0rec", "G0", "G1s", "G1", "G1ps", "G1own", "G1u", "G2", "G2p", "G3")
SCALED = ("G0", "G1s", "G1", "G1own", "G1u")
PRIV = ("R", "G0rec", "G0")                     # ADT's lift, the arm's read: route 8's privileged lookup
BREAK_ARMS = ("R", "G0", "G1s", "G1", "G2")
CHANGE_ARMS = ("G0", "G1s", "G1", "G2")
DECIDING = ("G1", "G1s", "G2")                  # one-camera arms, each against G0
DIAGNOSTIC = ("G3", "G2p", "G1ps", "G1own", "G1u")
MARGIN = 0.10                                   # the useful gain in J, set before the study (route 8's)
REFS = {"priv_R": 0.9517684074270512,           # route 8's calibration-2.json: priv/oracleT
        "priv_G0rec": 0.6152789062385905,       # priv/DRt
        "G0rec": 0.4013916014494483}            # est/DRt
REF_TOL = 0.005
G_MIN = 0.05                                    # floor pixels at least this far below the horizon (g, 1/m)
FLOOR_MIN_PX = int(0.01 * SIZE * SIZE)          # at least 1% of the frame on the floor to anchor
FLOOR_R2 = 0.8                                  # the floor's line must fit this well after trimming
G2_WINDOW = 1800                                # frames (60 s at the ground truth's 30 a second) of height history
PTS_MIN = 50                                    # semi-dense points a frame needs to anchor G3
Z_FAR = 100.0                                   # metres for pixels at or beyond the anchored horizon
TRIM = 80                                       # percentile of |residual| kept in each robust refit
B_REFIT, SEED_REFIT = 400, 1                    # the refitting sensitivity's resamples


# -- folds: route 8's (support_real.Table), from the split's development units ----------------------------------

def unit_folds() -> dict:
    split = json.loads((ROOT / "experiments" / "adt_census_split.json").read_text())["sequences"]
    units = sorted({v["unit"] for v in split.values() if v["share"] == "development"})
    h = np.array([int(hashlib.sha1(u.encode()).hexdigest()[:8], 16) for u in units])
    fold = np.zeros(len(units), int)
    fold[np.argsort(h)[1::2]] = 1
    return {u: int(f) for u, f in zip(units, fold)}


def code_sha() -> str:
    return hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def made_by(scales: dict, inputs: list) -> str:
    """What a feature file is made from: this code, the constants it was read with, and the files it
    read (by size and modification time); a cached file is reused only when all three agree."""
    ids = [code_sha(), json.dumps(scales, sort_keys=True)]
    for q in inputs:
        if q is not None:
            for f in sorted(Path(q).glob("*.npz")):
                st = f.stat()
                ids.append(f"{f.name}:{st.st_size}:{int(st.st_mtime)}")
    return hashlib.sha256("|".join(ids).encode()).hexdigest()


# -- anchoring a relative map ------------------------------------------------------------------------------------

def rays(K) -> np.ndarray:
    """(H, W, 3) K^-1 (u + 0.5, v + 0.5, 1)."""
    v, u = np.mgrid[0:SIZE, 0:SIZE]
    return np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones((SIZE, SIZE))], -1)


def down_cam(c2w, up) -> np.ndarray:
    """The world's down in camera coordinates (an IMU gives it)."""
    return np.asarray(c2w, float)[:3, :3].T @ (-np.asarray(up, float))


def robust_line(x, y, it: int = 2):
    """y = b + s x by least squares, refitted `it` times on the TRIM-th percentile of |residual|;
    (s, b, r2 on the kept points, kept mask)."""
    keep = np.ones(len(x), bool)
    for k in range(it + 1):
        A = np.stack([x[keep], np.ones(keep.sum())], 1)
        s, b = np.linalg.lstsq(A, y[keep], rcond=None)[0]
        res = np.abs(y - (b + s * x))
        if k < it:
            keep = res <= np.percentile(res[keep], TRIM)
    yk = y[keep]
    r2 = 1 - np.mean((yk - (b + s * x[keep])) ** 2) / max(np.var(yk), 1e-12)
    return float(s), float(b), float(r2), keep


def floor_fit(rel, floor, g) -> dict | None:
    """The floor's line in (g, r): for a horizontal plane h below the camera, inverse depth is
    g / h at every pixel (g = n . K^-1 (u, v, 1), n the down in camera coordinates), so a relative
    map affine in inverse depth (r = a / Z + b) reads r = b + (a / h) g on the floor. Returns the
    slope s = a / h, the intercept b and the floor pixels kept, or None (too little floor below
    the horizon, a slope not positive, or a poor fit)."""
    pix = floor & (g > G_MIN) & np.isfinite(rel)
    if pix.sum() < FLOOR_MIN_PX:
        return None
    s, b, r2, keep = robust_line(g[pix], rel[pix].astype(float))
    if not (s > 0 and r2 >= FLOOR_R2):
        return None
    m = np.zeros_like(pix)
    vv, uu = np.nonzero(pix)
    m[vv[keep], uu[keep]] = True
    return {"s": s, "b": b, "r2": r2, "pix": m, "n": int(keep.sum())}


def points_fit(rel, uvz) -> dict | None:
    """The relative map's affine law in inverse depth, r = b + a / Z, fitted on sparse metric
    points (u, v, Z) in the frame (robust, as `robust_line`); None with fewer than PTS_MIN points or
    a slope not positive."""
    if uvz is None or len(uvz) < PTS_MIN:
        return None
    u = np.clip(uvz[:, 0].astype(int), 0, SIZE - 1)
    v = np.clip(uvz[:, 1].astype(int), 0, SIZE - 1)
    r = rel[v, u].astype(float)
    ok = np.isfinite(r) & (uvz[:, 2] > 0.05)
    if ok.sum() < PTS_MIN:
        return None
    a, b, r2, _ = robust_line(1.0 / uvz[ok, 2], r[ok])
    if not a > 0:
        return None
    return {"a": float(a), "b": float(b), "r2": r2, "n": int(ok.sum())}


def from_affine(rel, a, b) -> np.ndarray:
    """Z = a / (r - b), Z_FAR where r is at or below b (the horizon or beyond), within [0.05, Z_FAR]."""
    d = rel.astype(float) - b
    Z = np.where(d > 1e-9, a / np.maximum(d, 1e-9), Z_FAR)
    return np.clip(Z, 0.05, Z_FAR).astype(np.float32)


def unbits(b) -> np.ndarray:
    return np.unpackbits(b)[:SIZE * SIZE].reshape(SIZE, SIZE).astype(bool)


KINDS = {"main": 0, "reg": 1, "corr": 2, "change": 3, "own": 5}


def check_inputs(g: dict, rows: list, label: dict, L: dict, t: dict, kept: list, paint: dict | None,
                 paint_ident: dict | None, mps: dict | None) -> list:
    """What a sequence's inputs must hold before any feature is made from them, as problems found:
    each GPU pass once per row it is required for (main and own for every row, registration for
    every removed and covered row, change for every visible row, correspondence where a blind frame
    was found, only for removed and covered rows), each with the frames it should have read; every
    frame a row lifts at or reads in the single-view pass; the painted frames' floor for exactly the
    change rows, made by the pinned segmenter; the semi-dense points for every kept frame."""
    import revisit_geometry_gpu as GG
    bad = []
    seen: dict = {}
    for n, (k, i, a, b) in enumerate(zip(g["p_kind"], g["p_row"], g["p_L"], g["p_t"])):
        key = (int(k), int(i))
        if key in seen:
            bad.append(f"pass {key} twice")
        seen[key] = (int(a), int(b))
    corr = {int(i): int(f) for i, f in zip(g["corr_rows"], g["corr_L"])}
    vis = [i for i in rows if label[i] == "visible"]
    rc = [i for i in rows if label[i] in ("removed", "covered")]
    if sorted(int(i) for i in g["ch_rows"]) != sorted(vis):
        bad.append("the change rows are not the visible rows")
    if not set(corr) <= set(rc):
        bad.append("a correspondence pass for a row that is neither removed nor covered")
    want = [(KINDS["main"], i, L[i], t[i]) for i in rows] + [(KINDS["own"], i, L[i], t[i]) for i in rows]
    want += [(KINDS["reg"], i, L[i], t[i]) for i in rc] + [(KINDS["change"], i, L[i], t[i]) for i in vis]
    want += [(KINDS["corr"], i, corr[i], t[i]) for i in corr]
    for k, i, a, b in want:
        got = seen.get((k, i))
        if got is None:
            bad.append(f"pass {(k, i)} missing")
        elif got != (a, b):
            bad.append(f"pass {(k, i)} read frames {got}, not {(a, b)}")
    if len(seen) != len(want):
        bad.append(f"{len(seen)} passes, {len(want)} required")
    solo = {int(f) for f in g["solo_f"]}
    need = {L[i] for i in rows} | {t[i] for i in rows} | set(corr.values())
    if not need <= solo:
        bad.append(f"{len(need - solo)} frames missing from the single-view pass")
    if set(int(f) for f in g["floor_idx"]) != set(kept):
        bad.append("the floor pass is not every kept frame")
    if paint is None or sorted(paint) != sorted(vis):
        bad.append("the painted frames' floor is not exactly the change rows'")
    elif (paint_ident or {}).get("commit") != GG.REVISION.get(GG.SEG):
        bad.append(f"the painted frames' floor made by {(paint_ident or {}).get('commit')}, not the pinned segmenter")
    if mps is None or not set(kept) <= set(mps):
        bad.append("G3's points missing for " + ("every" if mps is None else str(len(set(kept) - set(mps)))) + " kept frames")
    return bad


# -- one sequence's inputs -----------------------------------------------------------------------------------

class Ctx:
    """A sequence's frames, Depth Anything V2 maps, GPU-stage outputs, the floor on its painted
    frames and its semi-dense points, and every arm's depth and cameras for a row."""

    def __init__(self, frames_dir: Path, da2_dir: Path, g_dir: Path, mps_dir: Path | None, scales: dict,
                 paint_dir: Path | None = None):
        self.S = SR.Seq(frames_dir, da2_dir)
        self.seq = self.S.rec["sequence"]
        self.unit = self.S.rec["session_unit"]
        self.fold = unit_folds()[self.unit]
        z = np.load(g_dir / "g.npz")
        self.g = {k: z[k] for k in z.files}
        self.rows = [int(i) for i in self.g["rows"]]
        self.solo = {int(f): n for n, f in enumerate(self.g["solo_f"])}
        self.pairs = {(int(k), int(i)): n for n, (k, i) in enumerate(zip(self.g["p_kind"], self.g["p_row"]))}
        self.ch = {int(i): n for n, i in enumerate(self.g["ch_rows"])}
        self.corr = {int(i): int(f) for i, f in zip(self.g["corr_rows"], self.g["corr_L"])}
        self.floor_pos = {int(f): n for n, f in enumerate(self.g["floor_idx"])}
        self.mps = None
        if mps_dir is not None and (mps_dir / "mps.npz").exists():
            m = np.load(mps_dir / "mps.npz")
            off = m["off"]
            self.mps = {int(f): m["uvz"][off[n]:off[n + 1]].astype(float) for n, f in enumerate(m["frames"])}
        self.paint, self.paint_ident = None, None
        if paint_dir is not None and (paint_dir / "paint.npz").exists():
            p = np.load(paint_dir / "paint.npz")
            self.paint = {int(i): b for i, b in zip(p["rows"], p["floor_bits"])}
            self.paint_ident = json.loads(str(p["ident"])) if "ident" in p.files else None
        self.K = self.S.K
        self.ray = rays(self.K)
        self.sc = scales                        # {arm: scale, h_fallback}, all fitted on one half
        self._fl: dict = {}

    def floor_mask(self, f) -> np.ndarray:
        return unbits(self.g["floor_bits"][self.floor_pos[f]])

    def g_of(self, f) -> np.ndarray:
        return self.ray @ down_cam(self.S.c2w[self.S.pos[f]], self.S.up)

    def floor_on(self, f, rel, met, floor) -> dict | None:
        """The floor fit on frame f's maps (`rel`, `met`) and floor mask, with the frame's raw floor
        height from the metric model (unscaled) and from the rendered depth."""
        g = self.g_of(f)
        fit = floor_fit(rel, floor, g)
        if fit is not None:
            pix = fit["pix"]
            fit["h_raw"] = float(np.median(met.astype(float)[pix] * g[pix]))
            gt = self.S.gt(f)[pix]
            okg = gt > 0.05
            fit["h_gt"] = float(np.median(gt[okg] * g[pix][okg])) if okg.sum() >= 50 else np.nan
            del fit["pix"]
        return fit

    def floor_info(self, f) -> dict | None:
        if f not in self._fl:
            S = self.S
            self._fl[f] = self.floor_on(f, S.rel[S.pos[f]], S.met[S.pos[f]], self.floor_mask(f))
        return self._fl[f]

    def h_causal(self, f, current: dict | None = "own") -> float:
        """The camera's height above the floor at frame f: the median of the metric model's floor
        heights, times the floor's own fitted scale, over the earlier kept frames of the recording
        within G2_WINDOW frames that anchor, and frame f's own (`current`: its fit, the painted
        frame's in the change break, or None); the fitted fallback where none does."""
        hs = []
        for f2 in self.S.idx:
            if f2 >= f or f - f2 > G2_WINDOW:
                continue
            fi = self.floor_info(f2)
            if fi is not None:
                hs.append(fi["h_raw"] * self.sc["floor"])
        cur = self.floor_info(f) if current == "own" else current
        if cur is not None:
            hs.append(cur["h_raw"] * self.sc["floor"])
        return float(np.median(hs)) if hs else float(self.sc["h_fallback"])

    # every arm's depth at a frame -----------------------------------------------------------------
    def depth(self, arm: str, f: int, row: int | None = None, which: str = "L", kind: str = "main"):
        """(D, K, c2w) arm `arm` reads frame f with, in row `row`'s pair where the arm has one."""
        S = self.S
        K, c2w = self.K, S.c2w[S.pos[f]]
        if arm == "R":
            return S.gt(f), K, c2w
        if arm == "G0rec":
            if G0_RECORDED is None:
                raise SystemExit(G0_MISSING)
            return S.est(f, G0_RECORDED), K, c2w
        if arm == "G0":
            return S.est(f, self.sc["G0"]), K, c2w
        if arm == "G1s":
            return self.g["solo_d"][self.solo[f]].astype(np.float32) * np.float32(self.sc["G1s"]), K, c2w
        if arm in ("G1", "G1ps", "G1own", "G1u"):
            kd = {"main": 0, "reg": 1, "corr": 2, "change": 3}[kind] if arm not in ("G1own", "G1u") else 5
            n = self.pairs.get((kd, row))
            if n is None:
                return None, K, c2w
            D = self.g["p_dL" if which == "L" else "p_dt"][n].astype(np.float32)
            if arm in ("G1", "G1u"):
                return D * np.float32(self.sc[arm]), K, c2w
            if arm == "G1ps":
                ps = float(self.g["p_ps"][n])
                return (D / np.float32(ps) if np.isfinite(ps) and ps > 0 else None), K, c2w
            j = 0 if which == "L" else 1
            c = np.array(self.g["p_c2w"][n][j], float)
            c[:3, 3] *= self.sc["G1own"]
            return D * np.float32(self.sc["G1own"]), np.array(self.g["p_K"][n][j], float), c
        if arm in ("G2", "G2p"):
            fi = self.floor_info(f)
            h = None if fi is None else (self.h_causal(f) if arm == "G2" else fi["h_gt"])
            if h is None or not np.isfinite(h):
                return S.est(f, self.sc["G0"]), K, c2w
            return from_affine(S.rel[S.pos[f]], fi["s"] * h, fi["b"]), K, c2w
        if arm == "G3":
            fit = points_fit(S.rel[S.pos[f]], (self.mps or {}).get(f))
            if fit is None:
                return S.est(f, self.sc["G0"]), K, c2w
            return from_affine(S.rel[S.pos[f]], fit["a"], fit["b"]), K, c2w
        raise KeyError(arm)

    def painted(self, arm: str, i: int, t: int) -> np.ndarray | None:
        """Arm `arm`'s depth on row i's painted test frame (the change break)."""
        n = self.ch[i]
        if arm == "G0":
            return self.g["ch_met"][n].astype(np.float32) * np.float32(self.sc["G0"])
        if arm == "G1s":
            return self.g["ch_d"][n].astype(np.float32) * np.float32(self.sc["G1s"])
        if arm == "G1":
            return self.depth("G1", t, i, "t", kind="change")[0]
        if arm == "G2":                    # the segmenter and the metric height on the painted frame itself
            rel, met = self.g["ch_rel"][n].astype(np.float32), self.g["ch_met"][n].astype(np.float32)
            if self.paint is None or i not in self.paint:
                return None
            fi = self.floor_on(t, rel, met, unbits(self.paint[i]))
            if fi is None:
                return met * np.float32(self.sc["G0"])
            return from_affine(rel, fi["s"] * self.h_causal(t, current=fi), fi["b"])
        raise KeyError(arm)

    def anchored(self, arm, f) -> bool:
        if arm in ("G2", "G2p"):
            fi = self.floor_info(f)
            return fi is not None and (arm == "G2" or np.isfinite(fi["h_gt"]))
        if arm == "G3":
            return points_fit(self.S.rel[self.S.pos[f]], (self.mps or {}).get(f)) is not None
        return True


# -- the readout of one lookup ----------------------------------------------------------------------------------

NAB = len(SR.AB_GRID)
EMPTY = {"has_foot": False, "u_ab": np.full(NAB, np.nan), "place_err": np.nan, "cons": np.nan, "n_foot": 0}


def look(mask, DL, KL, cL, Dt, Kt, ct, centre_w, map_to_world=None) -> dict:
    """Lift the mask at L, find the footprint at t, and read DRt's free shares there; the place's
    error in metres (in ADT's world, through `map_to_world` for an arm in its own frame) and the
    footprint-depth residual: the median over the footprint of (D_t - z_place) / z_place, a
    dimensionless number unchanged when depth and camera translations are scaled together."""
    out = {"has_foot": False, "u_ab": np.zeros(NAB), "place_err": np.nan, "cons": np.nan, "n_foot": 0}
    if DL is None or Dt is None:
        return dict(EMPTY)
    got = SR.lift(mask, DL, KL, cL)
    if got is None:
        return out
    place, radius, V = got
    pw = place if map_to_world is None else (map_to_world @ np.append(place, 1.0))[:3]
    out["place_err"] = float(np.linalg.norm(pw - centre_w))
    w2c = np.linalg.inv(ct)
    E = HD.hull_extent(V, place, Kt, w2c, near=0.1)
    if E is None:
        return out
    foot = HD.raster(E, (SIZE, SIZE))
    out["n_foot"] = int(foot.sum())
    if not foot.any():
        return out
    out["has_foot"] = True
    out["u_ab"] = SR.free_shares(E, (Kt, w2c, (SIZE, SIZE)), Dt, place, radius)
    zp = float(HD._to_camera(Kt, w2c, np.asarray(place, float)[None])[1][0])
    dv = Dt[foot]
    dv = dv[np.isfinite(dv) & (dv > 0)]
    if len(dv) and zp > 0:
        out["cons"] = float(np.median((dv - zp) / zp))
    return out


COLS = ("has_foot", "u_ab", "place_err", "cons", "n_foot")


def assemble(res: dict, n: int) -> dict:
    """Columns from per-row entries, every row filled: a row a column never reached gets EMPTY's
    value (a vector of NaN for the free shares), so mixed-label sequences stack."""
    out = {}
    for key, v in res.items():
        col = key.rsplit("/", 1)[1]
        if col == "u_ab":
            out[key] = np.stack([np.full(NAB, np.nan) if x is None else np.asarray(x, float) for x in v]) \
                if n else np.zeros((0, NAB))
        else:
            dflt = EMPTY.get(col, np.nan)
            out[key] = np.array([float(dflt) if x is None else float(x) for x in v], float)
    return out


def change_readout(Dp, D0, hull) -> dict:
    """The painted frame's depth against the unpainted one: the global ratio over pixels well away
    from the painted outline (more than 30 pixels), and inside the outline the median rise once that
    global ratio is taken out (a kept change rises: the support behind shows through)."""
    import cv2
    far = ~cv2.dilate(hull.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))).astype(bool)
    okf = far & np.isfinite(Dp) & np.isfinite(D0) & (Dp > 0) & (D0 > 0)
    ok = hull & np.isfinite(Dp) & np.isfinite(D0) & (Dp > 0) & (D0 > 0)
    if ok.sum() < 10 or okf.sum() < 100:
        return {"delta": np.nan, "delta_local": np.nan, "global": np.nan}
    gl = float(np.median(Dp[okf] / D0[okf]))
    return {"delta": float(np.median((Dp[ok] - D0[ok]) / D0[ok])),
            "delta_local": float(np.median(Dp[ok] / D0[ok]) / gl - 1.0), "global": gl}


def seq_features(C: Ctx) -> dict:
    S = C.S
    rows = C.rows
    res: dict = {}
    n = len(rows)

    def put(prefix, k_, d):
        for c in COLS:
            res.setdefault(f"{prefix}/{c}", [None] * n)[k_] = d[c]

    def put1(key, k_, v):
        res.setdefault(key, [None] * n)[k_] = v

    # every column every sequence has, whatever labels it holds, so that tables concatenate row for row
    for prefix in (*ARMS, *(f"priv_{x}" for x in PRIV), *(f"{b}_{x}" for b in ("reg", "corr") for x in BREAK_ARMS),
                   *(f"change_{x}" for x in CHANGE_ARMS)):
        for c in COLS:
            res[f"{prefix}/{c}"] = [None] * n
    for arm in ("G2", "G2p", "G3"):
        res[f"{arm}/anch_L"], res[f"{arm}/anch_t"] = [None] * n, [None] * n
    for arm in CHANGE_ARMS:
        for kk in ("delta", "delta_local", "global"):
            res[f"change_{arm}/{kk}"] = [None] * n
    lab = {i: S.rows[i]["label"] for i in rows}
    problems = check_inputs(C.g, rows, lab, {i: int(S.rows[i]["L"]) for i in rows},
                            {i: int(S.rows[i]["t"]) for i in rows}, list(S.idx), C.paint, C.paint_ident, C.mps)
    if problems:
        raise SystemExit(f"{C.seq}: its inputs are not what the design reads: " + "; ".join(problems[:6]))
    meta = []
    import revisit_geometry_gpu as GG
    for k, i in enumerate(rows):
        r = S.rows[i]
        L, t, uid = int(r["L"]), int(r["t"]), int(r["uid"])
        if r["label"] in ("removed", "covered") and not L < t:
            raise SystemExit(f"{C.seq} row {i}: a deciding row's stored frame {L} is not before its test frame {t}")
        box = (np.array(r["box_aabb"]), np.array(r["box_R"]), np.array(r["box_t"]))
        centre = SR.grid_world(*box).mean(0)
        mL = S.mask(L, uid)
        meta.append({kk: r.get(kk) for kk in ("seq", "session_unit", "event", "kind", "label", "uid", "object",
                                                "category", "L", "t")} | {"row": i, "causal": bool(L < t)})
        for arm in ARMS:
            DL, KL, cL = C.depth(arm, L, i, "L")
            Dt, Kt, ct = C.depth(arm, t, i, "t")
            m2w = S.c2w[S.pos[L]] @ np.linalg.inv(cL) if arm == "G1own" else None   # its frame to ADT's, via L
            put(arm, k, look(mL, DL, KL, cL, Dt, Kt, ct, centre, m2w))
            if arm in ("G2", "G2p", "G3"):
                put1(f"{arm}/anch_L", k, C.anchored(arm, L))
                put1(f"{arm}/anch_t", k, C.anchored(arm, t))
        DLr, KL, cL = C.depth("R", L)
        for arm in PRIV:
            Dt, Kt, ct = C.depth(arm, t)
            put(f"priv_{arm}", k, look(mL, DLr, KL, cL, Dt, Kt, ct, centre))
        # the breaks
        if r["label"] in ("removed", "covered"):
            cLp = GG.perturbed(S.c2w[S.pos[L]], f"{S.rec['sequence']}:{i}")
            for arm in BREAK_ARMS:
                DL, KL, _ = C.depth(arm, L, i, "L", kind="reg")
                Dt, Kt, ct = C.depth(arm, t, i, "t", kind="reg")
                put(f"reg_{arm}", k, look(mL, DL, KL, cLp, Dt, Kt, ct, centre))
            Lp = C.corr.get(i)
            for arm in BREAK_ARMS:
                if Lp is None:
                    put(f"corr_{arm}", k, dict(EMPTY))
                    continue
                DL, KL, cL = C.depth(arm, Lp, i, "L", kind="corr")
                Dt, Kt, ct = C.depth(arm, t, i, "t", kind="corr")
                put(f"corr_{arm}", k, look(mL, DL, KL, cL, Dt, Kt, ct, centre))
        if i in C.ch:
            hull, _ = SR.box_foot(C.K, S.c2w[S.pos[t]], *box)
            for arm in CHANGE_ARMS:
                Dt0 = C.depth(arm, t, i, "t")[0]
                Dp = C.painted(arm, i, t)
                if Dp is None:
                    continue
                DL, KL, cL = C.depth(arm, L, i, "L", kind="change" if arm == "G1" else "main")
                put(f"change_{arm}", k, look(mL, DL, KL, cL, Dp, C.K, S.c2w[S.pos[t]], centre))
                for kk, v in change_readout(Dp, Dt0, hull).items():
                    put1(f"change_{arm}/{kk}", k, v)
    out = assemble(res, n)
    out["label"] = np.array([SR.LABELS.get(m["label"], -1) for m in meta], float)
    out["meta"] = np.array(json.dumps(meta))
    out["provenance"] = np.array(json.dumps({
        "scales": C.sc, "code_sha256": code_sha(), "g_ident": json.loads(str(C.g["ident"])),
        "mps": None if C.mps is None else len(C.mps), "paint": None if C.paint is None else len(C.paint),
        "passes": {str(kd): int(np.sum(C.g["p_kind"] == kd)) for kd in (0, 1, 2, 3, 5)},
        "solo": len(C.solo), "change_rows": len(C.ch), "inputs_checked": True,
        "paint_ident": C.paint_ident}))
    return out


# -- pass 1: the ratios scales are fitted from, and each frame's floor -------------------------------------------

def seq_ratios(C: Ctx) -> dict:
    """Per eligible row, each scaled arm's median ratio of rendered to model depth over the lifting
    mask at L (as route 8's `scale`); per kept frame, the floor fit's raw height."""
    S = C.S
    out = {"unit": C.unit, "fold": C.fold, "rows": [], "floor": {}}
    for i in C.rows:
        r = S.rows[i]
        L, uid = int(r["L"]), int(r["uid"])
        m = S.mask(L, uid)
        gt = S.gt(L)[m]
        rec = {"row": i}
        for arm in SCALED:
            D = C.depth(arm, L, i, "L")[0]
            if D is None:
                continue
            e = D[m].astype(float)
            ok = (gt > 0.05) & (e > 0.05)
            if ok.sum() >= SR.P_MIN:
                rec[arm] = float(np.median(gt[ok] / e[ok]))
        out["rows"].append(rec)
    for f in S.idx:
        fi = C.floor_info(f)
        out["floor"][str(f)] = None if fi is None else {k: fi[k] for k in ("s", "b", "r2", "n", "h_raw", "h_gt")}
    return out


UNIT = {a: 1.0 for a in SCALED} | {"floor": 1.0, "h_fallback": 1.6}


def _one(args):
    cmd, fdir, ddir, gdir, mdir, pdir, out, sset, scales = args
    seq = Path(fdir).name
    try:
        t0 = time.time()
        if cmd == "ratios":
            C = Ctx(Path(fdir), Path(ddir), Path(gdir), None, UNIT)
            res = seq_ratios(C)
            (Path(out) / "ratios").mkdir(parents=True, exist_ok=True)
            (Path(out) / "ratios" / f"{seq}.json").write_text(json.dumps(res))
            return seq, f"{len(res['rows'])} rows {time.time() - t0:.0f} s"
        C = Ctx(Path(fdir), Path(ddir), Path(gdir), Path(mdir) if mdir else None, scales[sset],
                Path(pdir) if pdir else None)
        res = seq_features(C)
        d = Path(out) / f"feat-{sset}" / seq
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / "features.npz", **res)
        (d / "DONE").write_text(made_by(scales[sset], [fdir, ddir, gdir, mdir, pdir]))
        return seq, f"set {sset} {len(C.rows)} rows {time.time() - t0:.0f} s"
    except BaseException:  # noqa: BLE001 -- reported per sequence, and the command then fails
        import traceback
        return seq, "ERROR " + traceback.format_exc(limit=6)


def run_pool(cmd, a, scales=None) -> None:
    if cmd == "features" and G0_RECORDED is None:
        raise SystemExit(G0_MISSING)
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    seqs = sorted(p.parent.name for p in Path(a.g).glob("*/g.npz"))
    sets = ("0", "1") if cmd == "features" else ("-",)
    jobs = []
    for sset in sets:
        for s in seqs:
            done = Path(a.out) / f"feat-{sset}" / s / "DONE"
            ins = (str(Path(a.frames) / s), str(Path(a.da2) / s), str(Path(a.g) / s),
                   str(Path(a.mps) / s) if getattr(a, "mps", None) else None,
                   str(Path(a.paint) / s) if getattr(a, "paint", None) else None)
            if cmd == "features" and done.exists() and done.read_text().strip() == made_by(scales[sset], list(ins)):
                continue                      # made by this code, with these constants, from these files: kept
            jobs.append((cmd, *ins, a.out, sset, scales))
    print(f"{cmd}: {len(jobs)} jobs over {len(seqs)} sequences", flush=True)
    bad = 0
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pp:
        futs = [pp.submit(_one, j) for j in jobs]
        for k, f in enumerate(as_completed(futs)):
            seq, msg = f.result()
            bad += msg.startswith("ERROR")
            print(f"{k + 1}/{len(jobs)} {seq}: {msg if msg.startswith('ERROR') else msg.splitlines()[-1]}", flush=True)
    print(f"finished, {bad} errors", flush=True)
    if bad:
        raise SystemExit(f"{cmd}: {bad} sequences failed")


def cmd_scales(a) -> None:
    """Each scaled arm's scale per half of the sessions (the median of its rows' ratios); G2's floor
    scale (the median over the half's anchored frames of rendered to metric-model floor height: the
    metric model's scale on objects, G0's, misreads the floor's) and its height fallback (the median
    of the half's anchored frames' heights at that floor scale)."""
    per = {0: {arm: [] for arm in SCALED}, 1: {arm: [] for arm in SCALED}}
    hraw = {0: [], 1: []}
    hrat = {0: [], 1: []}
    for p in sorted((Path(a.out) / "ratios").glob("*.json")):
        d = json.loads(p.read_text())
        for rec in d["rows"]:
            for arm in SCALED:
                if arm in rec:
                    per[d["fold"]][arm].append(rec[arm])
        hraw[d["fold"]] += [v["h_raw"] for v in d["floor"].values() if v is not None]
        hrat[d["fold"]] += [v["h_gt"] / v["h_raw"] for v in d["floor"].values()
                            if v is not None and v["h_gt"] is not None and np.isfinite(v["h_gt"]) and v["h_raw"] > 0]
    out = {}
    for f in (0, 1):
        sc = {arm: float(np.median(v)) for arm, v in per[f].items() if v}
        sc["floor"] = float(np.median(hrat[f])) if hrat[f] else sc["G0"]
        sc["h_fallback"] = float(np.median(np.array(hraw[f]) * sc["floor"])) if hraw[f] else 1.6
        sc["n"] = {arm: len(v) for arm, v in per[f].items()}
        sc["floor_frames"] = len(hraw[f])
        out[str(f)] = sc
    (Path(a.out) / "scales.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# -- the tables, their checks, and the cross-fitted calls ---------------------------------------------------------

class Table:
    def __init__(self, root: Path):
        cols, metas, prov, self.files = {}, [], {}, {}
        for p in sorted(Path(root).glob("*/features.npz")):
            with np.load(p) as z:
                for k in z.files:
                    if k in ("meta", "provenance"):
                        continue
                    cols.setdefault(k, []).append(z[k])
                metas += json.loads(str(z["meta"]))
                prov[p.parent.name] = json.loads(str(z["provenance"]))
            self.files[p.parent.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        self.c = {k: np.concatenate(v) for k, v in cols.items()}
        self.meta, self.prov = metas, prov
        bad = [k for k, v in self.c.items() if len(v) != len(metas)]
        if bad:
            raise SystemExit(f"{root}: columns {bad[:3]} do not have one entry a row")
        folds = unit_folds()
        self.unit_names = sorted({m["session_unit"] for m in metas})
        self.unit = np.array([self.unit_names.index(m["session_unit"]) for m in metas])
        self.fold = np.array([folds[m["session_unit"]] for m in metas])
        self.event = np.array([f"{m['seq']}:{m['event']}" for m in metas])
        self.label = self.c["label"].astype(int)
        self.eligible = np.ones(len(self.label), bool)       # checked against the manifest (`validate`)
        self.ident = [(m["seq"], m["row"], m["L"], m["t"], m["label"]) for m in metas]


def validate(T0: Table, T1: Table, need_mps: bool, scales: dict | None = None) -> dict:
    """The reading's inputs are what the design reads: the 115 development sequences, exactly the
    manifest's eligible rows (index, frames, label), the same rows in both feature sets, every pass
    present, the features made by this code, the model snapshots the GPU stage pinned, and (for
    G3) every sequence's points. Problems found; empty when sound."""
    import revisit_geometry_gpu as GG
    man = json.loads(ROWS.read_text())["sequences"]
    split = json.loads((ROOT / "experiments" / "adt_census_split.json").read_text())["sequences"]
    dev = {s for s, v in split.items() if v["share"] == "development"}
    want = [(s, i, L, t, lab) for s in sorted(man) for i, L, t, lab in
            zip(man[s]["rows"], man[s]["L"], man[s]["t"], man[s]["label"])]
    bad = []
    if set(man) != dev:
        bad.append("the manifest is not the development share")
    for sset, name, T in (("0", "feat-0", T0), ("1", "feat-1", T1)):
        if set(T.prov) != dev:
            bad.append(f"{name}: {len(dev - set(T.prov))} development sequences missing, {len(set(T.prov) - dev)} others")
        if sorted(T.ident) != sorted(want):
            bad.append(f"{name}: its rows are not the manifest's eligible rows")
        for s, p in T.prov.items():
            if s not in man:
                continue                      # flagged above: not a development sequence
            if p["code_sha256"] != code_sha():
                bad.append(f"{name} {s}: features made by other code")
            if not p.get("inputs_checked"):
                bad.append(f"{name} {s}: features made without the input check")
            if scales is not None and json.dumps(p["scales"], sort_keys=True) != json.dumps(scales[sset], sort_keys=True):
                bad.append(f"{name} {s}: features made with other constants than half {sset}'s in scales.json")
            gi = p["g_ident"]
            for key, repo in (("da3", GG.DA3), ("floor", GG.SEG)):
                pin = GG.REVISION.get(repo)
                if not pin or gi[key]["commit"] != pin:
                    bad.append(f"{name} {s}: {key} snapshot {gi[key].get('commit')} not the pinned {pin}")
            n_rc = sum(1 for m in man[s]["label"] if m in ("removed", "covered"))
            n_all = len(man[s]["rows"])
            if p["passes"].get("0") != n_all or p["passes"].get("5") != n_all or p["passes"].get("1") != n_rc:
                bad.append(f"{name} {s}: passes {p['passes']} for {n_all} rows ({n_rc} removed or covered)")
            if p["paint"] is None or p["paint"] != p["change_rows"]:
                bad.append(f"{name} {s}: the painted frames' floor missing")
            if need_mps and p["mps"] is None:
                bad.append(f"{name} {s}: G3's points missing")
    if T0.ident != T1.ident:
        bad.append("the two feature sets' rows differ in order")
    return {"problems": bad[:40], "n_problems": len(bad), "sound": not bad}


def counts_grid(T: Table, prefix: str, sel) -> np.ndarray:
    """(NAB x len(U_GRID_T), U, 4): per operating point, per session unit, (removed called,
    removed, covered called, covered) over the rows in `sel`."""
    u = T.c[f"{prefix}/u_ab"]
    has = T.c[f"{prefix}/has_foot"] > 0
    U = len(T.unit_names)
    out = np.zeros((NAB * len(SR.U_GRID_T), U, 4))
    rem = sel & (T.label == SR.LABELS["removed"])
    cov = sel & (T.label == SR.LABELS["covered"])
    nr = np.bincount(T.unit[rem], minlength=U)
    nc = np.bincount(T.unit[cov], minlength=U)
    for k in range(NAB):
        for j, thr in enumerate(SR.U_GRID_T):
            called = has & np.isfinite(u[:, k]) & (u[:, k] >= thr)
            q = k * len(SR.U_GRID_T) + j
            out[q, :, 0] = np.bincount(T.unit[rem & called], minlength=U)
            out[q, :, 1] = nr
            out[q, :, 2] = np.bincount(T.unit[cov & called], minlength=U)
            out[q, :, 3] = nc
    return out


def J_from(c) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return c[..., 0] / c[..., 1] - c[..., 2] / c[..., 3]


class Arm:
    """An arm's cross-fitted calls: for each half f, its operating point fitted on half f's rows in
    the features made with half f's constants, applied to the other half's rows in the same
    features. `test_counts(w)` gives the pooled test counts (U-resample weights w), with the points
    refitted on w if `refit`."""

    def __init__(self, T: dict, prefix: str):
        self.grid = {f: {"train": counts_grid(T[f], prefix, T[f].fold == f),
                         "test": counts_grid(T[f], prefix, T[f].fold != f)} for f in (0, 1)}
        self.points = {}
        for f in (0, 1):
            Jtr = J_from(self.grid[f]["train"].sum(1))
            q = int(np.flatnonzero(Jtr >= np.nanmax(Jtr) - SR.TIE)[0])
            k, j = divmod(q, len(SR.U_GRID_T))
            self.points[f] = {"q": q, "ab": k, "a_rad": SR.AB_GRID[k][0], "b_sd": SR.AB_GRID[k][1],
                              "thr": SR.U_GRID_T[j], "train_J": float(Jtr[q])}

    def test_counts(self, W: np.ndarray, refit: bool = False) -> np.ndarray:
        """(B, 4) pooled test counts for resample weights W (B, U)."""
        tot = 0
        for f in (0, 1):
            if refit:
                Jtr = J_from(np.einsum("bu,quk->bqk", W, self.grid[f]["train"]))      # (B, Q)
                Jtr = np.where(np.isfinite(Jtr), Jtr, -np.inf)
                q = np.argmax(Jtr >= Jtr.max(1, keepdims=True) - SR.TIE, axis=1)     # the first best
                te = np.einsum("bu,buk->bk", W, self.grid[f]["test"][q])
            else:
                te = W @ self.grid[f]["test"][self.points[f]["q"]]
            tot = tot + te
        return tot


def outcome(pt: float, ci) -> str:
    lo, hi = ci
    if pt >= MARGIN and lo > 0:
        return "promising"
    if hi < MARGIN:
        return "unpromising"
    return "unresolved"


def frozen_ok(commit: str) -> None:
    import subprocess
    r = subprocess.run(["git", "show", f"{commit}:{DESIGN}"], cwd=ROOT, capture_output=True)
    if r.returncode or "FROZEN" not in r.stdout.decode("utf-8").splitlines()[2]:
        raise SystemExit(f"{commit}: {DESIGN} is not marked FROZEN there; the arms are not read")
    for p in ("experiments/revisit_geometry.py", "experiments/revisit_geometry_gpu.py", "experiments/support_real.py",
              "experiments/revisit_geometry_rows.json"):
        g = subprocess.run(["git", "show", f"{commit}:{p}"], cwd=ROOT, capture_output=True).stdout.replace(b"\r\n", b"\n")
        if g != (ROOT / p).read_bytes().replace(b"\r\n", b"\n"):
            raise SystemExit(f"{p} differs from the frozen commit {commit}")


def cmd_calibrate(a) -> None:
    """--refs-only: the input checks and the references fixed before any arm is read (rendered
    depth at route 8's privileged lookup, 0.952; G0 with route 8's scale at it, 0.615, and at the
    estimated lookup, 0.401; each within REF_TOL), written to refs.json with the features' digests.
    Otherwise, refused unless the design is FROZEN at --frozen, the inputs are sound and refs.json
    passed on these very features: every arm, the deciding comparisons and their outcomes, the
    refitting sensitivity, the diagnostics and the breaks, to calibration.json."""
    out_dir = Path(a.out)
    T = {0: Table(out_dir / "feat-0"), 1: Table(out_dir / "feat-1")}
    digest = hashlib.sha256(json.dumps([T[0].files, T[1].files], sort_keys=True).encode()).hexdigest()
    check = validate(T[0], T[1], need_mps=True, scales=json.loads((out_dir / "scales.json").read_text()))
    if not a.refs_only:
        frozen_ok(a.frozen)
        refs = json.loads((out_dir / "refs.json").read_text())
        if not (refs.get("pass") and refs.get("features_digest") == digest):
            raise SystemExit("refs.json did not pass on these features: the arms are not read")
        if not check["sound"]:
            raise SystemExit("the inputs are not what the design reads: " + "; ".join(check["problems"][:5]))
    T0 = T[0]
    lab = T0.label

    def xc(key):
        """Column `key` with each row read in the features made with the other half's constants
        (rows of half 0 in feat-1, rows of half 1 in feat-0), as the deciding counts read them."""
        v = T[0].c[key].copy()
        m = T[0].fold == 0
        v[m] = T[1].c[key][m]
        return v

    U = len(T0.unit_names)
    W1 = np.ones((1, U))
    W = SR.boot_W(U)
    rng = np.random.default_rng(SEED_REFIT)
    Wr = np.stack([np.bincount(rng.integers(0, U, U), minlength=U) for _ in range(B_REFIT)]).astype(float)
    res = {"units": U, "rows": int(len(lab)), "frozen": a.frozen, "features_digest": digest, "inputs": check,
           "counts": {n_: int((lab == c).sum()) for n_, c in SR.LABELS.items()},
           "scales": json.loads((out_dir / "scales.json").read_text())}
    refs_p = ["priv_R", "priv_G0rec", "G0rec", "priv_G0", "G0"]
    prefixes = refs_p + ([] if a.refs_only else [x for x in ARMS if x not in ("G0rec", "G0")])
    arms, J, jb = {}, {}, {}
    for p in prefixes:
        arms[p] = Arm(T, p)
        J[p] = float(J_from(arms[p].test_counts(W1))[0])
        jb[p] = J_from(arms[p].test_counts(W))
    res["J"] = {p: {"J": J[p], "ci": SR.interval(jb[p]), "points": arms[p].points} for p in prefixes}
    res["refs"] = {p: {"J": J[p], "route8": REFS[p], "pass": abs(J[p] - REFS[p]) <= REF_TOL} for p in REFS}
    res["refs_pass"] = all(v["pass"] for v in res["refs"].values())
    res["pass"] = bool(res["refs_pass"] and check["sound"])
    if a.refs_only:
        res["note"] = "references and input checks only; no arm of the study read"
        (out_dir / "refs.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps({k: res[k] for k in ("rows", "counts", "refs", "pass")}, indent=1, default=float))
        print(json.dumps(check, indent=1)[:2000])
        if not res["pass"]:
            raise SystemExit("the references or the input checks failed (refs.json written): the arms are not read")
        return

    def diff(x, y, refit=False):
        d = J_from(arms[x].test_counts(W)) - J_from(arms[y].test_counts(W))
        out = {"diff": J[x] - J[y], "ci": SR.interval(d), "se": float(np.nanstd(d))}
        dr = J_from(arms[x].test_counts(Wr, refit=True)) - J_from(arms[y].test_counts(Wr, refit=True))
        out["ci_refit"] = SR.interval(dr)
        out["outcome_nominal"] = outcome(out["diff"], out["ci"])
        out["outcome"] = out["outcome_nominal"] if outcome(out["diff"], out["ci_refit"]) == out["outcome_nominal"] \
            else "unresolved"
        return out

    res["deciding"] = {f"{x}-G0": diff(x, "G0") for x in DECIDING}
    dj = diff("G1", "G1s")
    res["deciding"]["G1-G1s"] = dj | {"credited": bool(dj["ci"][0] > 0 and dj["ci_refit"][0] > 0)}
    res["diagnostic"] = {f"{x}-G0": diff(x, "G0") for x in DIAGNOSTIC}
    res["diagnostic"]["G1-G1u"] = diff("G1", "G1u")
    res["diagnostic"]["G1u-G1s"] = diff("G1u", "G1s")
    vis = lab == SR.LABELS["visible"]
    cr = xc("priv_R/cons")
    res["placement_m"] = {p: {"median": float(np.nanmedian(xc(f"{p}/place_err"))),
                              "p90": float(np.nanpercentile(xc(f"{p}/place_err"), 90))} for p in prefixes}
    res["residual_vs_R"] = {p: {"visible": float(np.nanmedian(np.abs(xc(f"{p}/cons") - cr)[vis])),
                                "all": float(np.nanmedian(np.abs(xc(f"{p}/cons") - cr)))} for p in prefixes}
    res["anchored"] = {arm: {"L": float(np.nanmean(xc(f"{arm}/anch_L"))), "t": float(np.nanmean(xc(f"{arm}/anch_t")))}
                       for arm in ("G2", "G2p", "G3")}

    def calls(p, prefix_rows):
        """Each row's call under arm p's cross-fitted points, read on `prefix_rows`' columns."""
        c = np.zeros(len(lab), bool)
        for f in (0, 1):
            pt = arms[p].points[f]
            u = T[f].c[f"{prefix_rows}/u_ab"][:, pt["ab"]]
            has = T[f].c[f"{prefix_rows}/has_foot"] > 0
            m = T[f].fold != f
            c[m] = (has & np.isfinite(u) & (u >= pt["thr"]))[m]
        return c

    res["called"] = {p: {n_: float(calls(p, p)[lab == c].mean()) for n_, c in SR.LABELS.items() if (lab == c).any()}
                     for p in prefixes}
    br = {}
    for kind in ("reg", "corr"):
        for arm in BREAK_ARMS:
            p = f"{kind}_{arm}"
            c = calls(arm, p)
            sel = np.isfinite(xc(f"{p}/u_ab")[:, 0])
            cnt = SR.j_counts(c, T0, sel)
            br[p] = {"J": SR.J_of(cnt), "ci": SR.interval(SR.J_boot(cnt, W)),
                     "J_same_rows_unbroken": SR.J_of(SR.j_counts(calls(arm, arm), T0, sel)),
                     "rows": int(np.sum(sel & ((lab == 0) | (lab == 1))))}
    for arm in CHANGE_ARMS:
        p = f"change_{arm}"
        if f"{p}/delta_local" not in T0.c:
            continue
        dl, gr = xc(f"{p}/delta_local"), xc(f"{p}/global")
        sel = vis & np.isfinite(dl)
        c = calls(arm, p)
        br[p] = {"rows": int(sel.sum()), "noncausal_pairs": int(np.sum(sel & np.array([not m["causal"] for m in T0.meta]))),
                 "called_painted": float(c[sel].mean()) if sel.any() else None,
                 "called_unpainted": float(calls(arm, arm)[sel].mean()) if sel.any() else None,
                 "delta_local_median": float(np.median(dl[sel])) if sel.any() else None,
                 "global_ratio_median": float(np.median(gr[sel])) if sel.any() else None,
                 "share_rising": float(np.mean(dl[sel] > 0.02)) if sel.any() else None}
    if "change_G1/delta_local" in T0.c and "change_G1s/delta_local" in T0.c:
        g1, g1s = xc("change_G1/delta_local"), xc("change_G1s/delta_local")
        ok = vis & np.isfinite(g1) & np.isfinite(g1s) & (g1s > 0.02)
        br["change_G1_kept_vs_solo"] = {"median_ratio": float(np.median(g1[ok] / g1s[ok])) if ok.any() else None,
                                        "share_below_half": float(np.mean(g1[ok] < 0.5 * g1s[ok])) if ok.any() else None,
                                        "rows": int(ok.sum())}
    res["breaks"] = br
    (out_dir / "calibration.json").write_text(json.dumps(res, indent=1, default=float))
    for p in prefixes:
        v = res["J"][p]
        print(f"{p:10s} J {v['J']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    print(json.dumps(res["deciding"], indent=1, default=float))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("ratios", "features"):
        p = sub.add_parser(name)
        p.add_argument("frames")
        p.add_argument("da2")
        p.add_argument("g")
        p.add_argument("out")
        p.add_argument("--mps", default=None)
        p.add_argument("--paint", default=None)
        p.add_argument("--workers", type=int, default=8)
    s = sub.add_parser("scales")
    s.add_argument("out")
    c = sub.add_parser("calibrate")
    c.add_argument("out")
    c.add_argument("--refs-only", dest="refs_only", action="store_true")
    c.add_argument("--frozen", default=None)
    a = ap.parse_args()
    if a.cmd == "ratios":
        run_pool("ratios", a)
    elif a.cmd == "features":
        run_pool("features", a, json.loads((Path(a.out) / "scales.json").read_text()))
    elif a.cmd == "scales":
        cmd_scales(a)
    else:
        if not a.refs_only and not a.frozen:
            raise SystemExit("the arms are read only with --frozen COMMIT (the design marked FROZEN there)")
        cmd_calibrate(a)


if __name__ == "__main__":
    main()
