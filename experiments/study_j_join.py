"""Study J, the join (docs/study-j-join.md): does route 10's pose-conditioned pair keep a
useful hidden-or-gone gain over one view's depth when route 2's store, searching by a photo among the kept frames
of the thing's stay at its place, chooses the stored frame and supplies its own mask?

This module holds the study's pure parts, used on the rented machines and the project's own card alike:

- the kept-frame grid at route 2's rate (its run 7 on Ego4D: stride 2 on a 5-a-second grid, so one kept frame
  every 12 of ADT's 30-a-second frames, from frame 0) and A1's threshold there (0.55);
- the window, the one privilege the design adds: the census rest containing the row's stored frame L
  (`adt_census.rests`), cut before the test frame t; and L_k, its latest kept frame on which the census counts
  the thing seen;
- the lookups: route 2's `store_seen.lookup`, unchanged, on the window's entries only (P-store's) or on every
  entry before t (the literal join's), with the best entry at f*, whose mask the store keeps;
- retrieval truth from ADT's rendered instance map at f*, and the literal join's classes;
- the photo rule (route 2's A1 photo, from a kept frame of another session unit);
- a perfect store for the known-perfect check.

Nothing here reads an ADT file; the extraction (study_j_extract.py), the GPU stages (study_j_gpu.py) and the
reading build on it.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

import store_seen as S

ROOT = Path(__file__).resolve().parents[1]
DESIGN = "docs/study-j-join.md"

SIZE = 512                 # route 8's rectified frames: a 512-pixel square pinhole, focal 256
FPS = 30                   # ADT's RGB stream
STEP = 12                  # route 2's run 7: stride 2 on its 5-a-second grid = 2.5 kept frames a second
TAU = 0.55                 # A1's tau as route 2's development rule set it in run 7
PROMPT_GRID = 32           # run 7's automatic-mask prompt grid
TRUTH_IOU = 0.5            # an entry is the thing when its box overlaps the thing's visible box this much
TRUTH_MIN_PX = 25          # ... and the thing shows at least this many pixels (study G's lifting-mask floor)
PHOTO_VIS = 0.8            # the photo: the thing at least this visible (ADT's visibility ratio)
PHOTO_MIN_SIDE = 48        # ... its visible box at least this many pixels on its shorter side
PHOTO_EDGE = 4             # ... and this many pixels clear of every edge of the 512 frame
CLASSES = ("thing", "other", "nothing", "no query")
LITERAL = ("thing in the window", "thing at its place, outside the window", "thing elsewhere", "other", "nothing",
           "no query")
MOVED_M = 0.10             # the census's change of place (adt_census.MOVED_M)


def kept_grid(n_frames: int, step: int = STEP) -> np.ndarray:
    """The kept frames of a sequence of `n_frames` frames: 0, step, 2 step, ... below n_frames."""
    return np.arange(0, max(int(n_frames), 0), step, dtype=np.int64)


def stay_window(rest_id: np.ndarray, L: int, t: int) -> tuple[int, int] | None:
    """The census rest containing L (frames of `rest_id` equal to rest_id[L], which `adt_census.rests` makes
    contiguous), cut at t - 1; None when L lies in no rest or nothing of the rest comes before t."""
    rest_id = np.asarray(rest_id)
    r = int(rest_id[L])
    if r < 0:
        return None
    idx = np.flatnonzero(rest_id == r)
    first, last = int(idx.min()), min(int(idx.max()), int(t) - 1)
    if np.any(np.diff(idx) != 1):
        raise ValueError("a census rest is not contiguous")
    return (first, last) if first <= last else None


def window_kept(window: tuple[int, int], step: int = STEP) -> np.ndarray:
    """The kept frames inside a window (both ends included)."""
    a, b = window
    first = -(-a // step) * step
    return np.arange(first, b + 1, step, dtype=np.int64)


def last_seen_kept(window: tuple[int, int], seen: np.ndarray, step: int = STEP) -> int | None:
    """L_k: the latest kept frame in the window on which the census counts the thing seen."""
    k = [int(f) for f in window_kept(window, step) if f < len(seen) and seen[f]]
    return k[-1] if k else None


def box_iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in a)
    bx1, by1, bx2, by2 = (float(v) for v in b)
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def visible_box(inst: np.ndarray, k: int) -> tuple[tuple | None, int]:
    """The thing's visible pixels in a rectified instance map (index k): their box in pixel edges
    (x1, y1, x2, y2), and their count."""
    ys, xs = np.nonzero(inst == k)
    if not len(xs):
        return None, 0
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)), int(len(xs))


def retrieval_class(entry_box, inst: np.ndarray, k: int) -> str:
    """'thing' when the entry's box overlaps the thing's visible box at IoU >= TRUTH_IOU and the thing shows at
    least TRUTH_MIN_PX pixels; 'other' otherwise."""
    box, n = visible_box(inst, k)
    if box is None or n < TRUTH_MIN_PX:
        return "other"
    return "thing" if box_iou(entry_box, box) >= TRUTH_IOU - 1e-12 else "other"


def _answer(store: S.Store, qvec: np.ndarray, q: int, tau: float, read_outside: int) -> dict | None:
    a = S.lookup(store, qvec, q, tau)
    if a.fstar is None:
        return None
    # the entry route 2's frame scoring kept for f*: the best similarity, the last entry on ties (its stable
    # lexsort keeps the later of equal scores; Codex design round, point 3), computed exactly as it computes them
    before = np.flatnonzero(store.frame < q)
    sims = store.vec[before].astype(np.float32) @ S.unit(qvec).reshape(-1)
    at = store.frame[before] == a.fstar
    e = int(before[at][np.flatnonzero(sims[at] == sims[at].max())[-1]])
    return {"fstar": int(a.fstar), "entry": e, "score": float(a.score), "confident": bool(a.confident),
            "box": tuple(float(v) for v in store.box[e]), "read_outside": int(read_outside + a.read_after_q)}


def windowed_lookup(store: S.Store, qvec: np.ndarray, window: tuple[int, int], t: int,
                    tau: float = TAU) -> dict | None:
    """P-store's lookup: route 2's `lookup`, unchanged, on the entries inside the window and before t only. Returns
    f*, the best entry there (its index in `store`, so its mask can be fetched), the score, whether it reached tau,
    its box, and the count of entries outside the window or at or after t that reached a similarity (0 by
    construction; K5). None when the window holds no entry."""
    a, b = window
    keep = (store.frame >= a) & (store.frame <= b) & (store.frame < t)
    if not keep.any():
        return None
    idx = np.flatnonzero(keep)
    sub = store.take(idx)
    got = _answer(sub, qvec, min(int(t), b + 1), tau, 0)
    if got is not None:
        got["entry"] = int(idx[got["entry"]])
    return got


def literal_lookup(store: S.Store, qvec: np.ndarray, t: int, tau: float = TAU) -> dict | None:
    """The literal join: route 2's `lookup` over every entry before t."""
    return _answer(store, qvec, int(t), tau, 0)


def literal_class(got: dict | None, inst: np.ndarray | None, window: tuple[int, int] | None,
                  k: int | None = None, moved_m: float | None = None) -> str:
    """The literal join's class (Codex design round, point 8: placed by ADT's object position, not by time
    alone): the thing inside the window; the thing outside the window but within MOVED_M of its place at L (an
    earlier or later stay there); the thing elsewhere (`moved_m`, its centre's distance at f* from its place at L,
    MOVED_M or more: in a hand, at another place); another region; or nothing."""
    if got is None:
        return "nothing"
    if retrieval_class(got["box"], inst, k) != "thing":
        return "other"
    if window is not None and window[0] <= got["fstar"] <= window[1]:
        return "thing in the window"
    if moved_m is None or not np.isfinite(moved_m):
        raise ValueError("the thing's displacement at f* is needed to place a sighting outside the window")
    return "thing at its place, outside the window" if moved_m < MOVED_M else "thing elsewhere"


def seed_of(*parts) -> int:
    return int(hashlib.sha256(":".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def photo_ok(c: dict) -> bool:
    x1, y1, x2, y2 = c["box"]
    return (c["vis"] >= PHOTO_VIS and min(x2 - x1, y2 - y1) >= PHOTO_MIN_SIDE and x1 >= PHOTO_EDGE
            and y1 >= PHOTO_EDGE and x2 <= SIZE - PHOTO_EDGE and y2 <= SIZE - PHOTO_EDGE)


def choose_photo(cands: list[dict], uid: int, unit: str) -> dict | None:
    """The photo of thing `uid` for rows of session unit `unit`: drawn uniformly, by a seed of (uid, unit), among
    the kept frames of other session units on which it passes `photo_ok`. Candidates are dicts with seq, frame,
    unit, vis and box (its visible box in the rectified frame). None when there is none."""
    ok = sorted((c for c in cands if c["unit"] != unit and photo_ok(c)), key=lambda c: (c["seq"], c["frame"]))
    if not ok:
        return None
    return ok[int(np.random.default_rng(seed_of(uid, unit)).integers(len(ok)))]


ROWS = ROOT / "experiments" / "study_j_rows.json"
MANIFEST = ROOT / "experiments" / "revisit_geometry_rows.json"
DECIDING = ("removed", "covered")


def build_rows(units_root: Path) -> dict:
    """The rows file: study G2's 3,754 deciding rows (`revisit_geometry_rows.json`) with what the rented stages
    need from route 8's units.json -- the thing, its session unit, its event and its box at L (whose centre the
    lookup is read against) -- and, per sequence, route 8's own frames and masks (every row's L and t, the mask
    of the row's thing at L), against which the extraction's check 7 compares."""
    import json
    man = json.loads(MANIFEST.read_text())["sequences"]
    split = json.loads((ROOT / "experiments" / "adt_census_split.json").read_text())["sequences"]
    seqs, r8 = {}, {}
    for s in sorted(man):
        if split[s]["share"] != "development":
            raise SystemExit(f"{s} is not development material: refused")
        u = json.loads((Path(units_root) / s / "units.json").read_text())
        rows, v = u["rows"], man[s]
        recs = []
        for i, L, t, lab in zip(v["rows"], v["L"], v["t"], v["label"]):
            if lab not in DECIDING:
                continue
            r = rows[i]
            if (int(r["L"]), int(r["t"]), r["label"]) != (L, t, lab):
                raise SystemExit(f"{s} row {i}: units.json does not match the manifest")
            recs.append({"row": int(i), "uid": int(r["uid"]), "L": int(L), "t": int(t), "label": lab,
                         "event": r["event"], "box": [r["box_aabb"], r["box_R"], r["box_t"]]})
        seqs[s] = {"unit": u["record"]["session_unit"], "rows": recs}
        r8[s] = {"idx": sorted({int(r["L"]) for r in rows} | {int(r["t"]) for r in rows}),
                 "masks": sorted({(int(r["L"]), int(r["uid"])) for r in rows})}
    return {"status": "CURRENT -- study J's rows (docs/study-j-join.md, section 1): study G2's 3,754 deciding rows "
                      "(revisit_geometry_rows.json) with their thing, unit, event and box from route 8's units.json; "
                      "`route8` lists route 8's frames and masks per sequence for the extraction's check 7",
            "sequences": seqs, "route8": r8}


def load_rows(path: Path = ROWS) -> dict:
    import json
    return json.loads(Path(path).read_text())


def row_list(rows: dict) -> list[dict]:
    """Every deciding row, in study G's order (sequences sorted, rows in manifest order), with its sequence."""
    return [{"seq": s, "unit": v["unit"], **r} for s, v in sorted(rows["sequences"].items()) for r in v["rows"]]


PHOTOS = ROOT / "experiments" / "study_j_photos.json"


def build_photos(records: Path) -> dict:
    """The photo manifest (section 3), committed before the store stage: for every (thing, session unit) the rows
    ask about, `choose_photo` among the extraction's candidates (every row thing on every kept frame ADT gives it at
    least 80% visible, from every development sequence)."""
    import json
    cands: dict = {}
    for p in sorted(Path(records).glob("*.j.json")):
        j = json.loads(p.read_text())
        rec = j["record"]
        for c in j["cands"]:
            cands.setdefault(int(c["uid"]), []).append({"seq": rec["sequence"], "unit": rec["session_unit"],
                                                        "frame": int(c["frame"]), "vis": c["vis"], "box": c["box"]})
    need = sorted({(r["uid"], r["unit"]) for r in row_list(load_rows())})
    photos = []
    for uid, unit in need:
        c = choose_photo(cands.get(uid, []), uid, unit)
        photos.append({"uid": uid, "unit": unit} | ({k: c[k] for k in ("seq", "frame", "vis", "box")} if c else {"seq": None}))
    return {"status": "CURRENT -- study J's photo manifest (docs/study-j-join.md, section 3), frozen before the store "
                      "stage: one photo per thing and session unit, from a kept frame of another unit "
                      "(study_j_join.choose_photo)",
            "sequences_read": len(list(Path(records).glob("*.j.json"))), "pairs": len(need),
            "without_photo": sum(p["seq"] is None for p in photos), "photos": photos}


def check7(records: Path, route8_frames: Path) -> dict:
    """Check 7 on real data: every frame and mask of J's extraction that route 8 also made is byte for byte route
    8's (SHA-256 of the JPEG and of the packed mask), and the kept frames' time offsets lie within route 8's."""
    import hashlib
    import json
    sha = lambda b: hashlib.sha256(bytes(b)).hexdigest()   # noqa: E731
    out = {"sequences": 0, "rgb": [0, 0], "mask": [0, 0], "kept_rgb": [0, 0], "kept_mask": [0, 0], "dt_over": [],
           "bad": []}
    for p in sorted(Path(records).glob("*.j.json")):
        j = json.loads(p.read_text())
        seq = j["record"]["sequence"]
        z = np.load(Path(route8_frames) / seq / "frames.npz")
        off = z["rgb_off"]
        r8rgb = {int(f): sha(z["rgb"][off[n]:off[n + 1]]) for n, f in enumerate(z["idx"])}
        r8m = {f"{int(f)}:{int(u)}": sha(b) for (f, u), b in zip(z["mask_key"], z["mask_bits"])}
        h = j["hashes"]
        for key, ref, mine in (("rgb", r8rgb, h["frames_rgb"]), ("mask", r8m, h["frames_mask"]),
                               ("kept_rgb", r8rgb, h["kept_rgb"]), ("kept_mask", r8m, h["kept_mask"])):
            for k, v in mine.items():
                k2 = int(k) if key.endswith("rgb") else k
                if k2 not in ref:
                    continue
                out[key][1] += 1
                out[key][0] += int(ref[k2] == v)
                if ref[k2] != v and len(out["bad"]) < 20:
                    out["bad"].append(f"{seq} {key} {k}")
        r8rec = json.loads((Path(route8_frames) / seq / "units.json").read_text())["record"]["max_dt_ns"]
        for s, v in j["record"]["kept_max_dt_ns"].items():
            if v is not None and v > max(r8rec[s], 1_000_000 if s == "rgb" else 34_000_000):
                out["dt_over"].append(f"{seq} {s} {v}")
        out["sequences"] += 1
    out["pass"] = all(a == b and b > 0 for a, b in (out["rgb"], out["mask"])) and \
        all(a == b for a, b in (out["kept_rgb"], out["kept_mask"])) and not out["dt_over"]
    return out


def perfect_store(window: tuple[int, int], seen: np.ndarray, inst: dict, k: int, qvec: np.ndarray,
                  step: int = STEP) -> S.Store:
    """The known-perfect store: one entry on every kept frame of the window on which the thing is seen, its box the
    thing's visible box there and its vector the query's."""
    fr, bx, vc = [], [], []
    for f in window_kept(window, step):
        f = int(f)
        if f < len(seen) and seen[f] and f in inst:
            box, n = visible_box(inst[f], k)
            if box is not None:
                fr.append(f), bx.append(box), vc.append(S.unit(qvec))
    if not fr:
        return S.Store.empty(stride=step, dim=len(qvec))
    return S.Store(fr, bx, vc, stride=step)


# -- the reading (section 5) and its calibration (section 6), on the project's processors ----------------------------

DESIGN_COMMIT = "9b8a42e3"                 # the frozen design's commit
# The measuring code the reading compares, byte for byte, with the frozen commit it is given (`read --frozen`), in
# the tree and in the calibration's own commit (study L's pattern; adopted 21 November
# after a code review): a changed byte refuses the reading.
CODE = ("experiments/study_j_join.py", "experiments/study_j_gpu.py", "experiments/cue_balance.py",
        "experiments/cue_balance_weights.json", "experiments/revisit_geometry.py", "experiments/support_real.py",
        "experiments/store_seen.py", "experiments/study_j_rows.json", "experiments/study_j_photos.json")
B, B_REFIT = 10_000, 400


class Tab:
    """Study J's feature columns for one half over the deciding rows in study G's order, with what study G's
    `Table` gives the counting (`cue_balance.grid_arm`): unit, label (0 removed, 1 covered), fold, unit names."""

    def __init__(self, cols: dict, meta: list):
        import revisit_geometry as RG
        self.c, self.meta = cols, meta
        folds = RG.unit_folds()
        self.unit_names = sorted({m["session_unit"] for m in meta})
        self.unit = np.array([self.unit_names.index(m["session_unit"]) for m in meta])
        self.fold = np.array([folds[m["session_unit"]] for m in meta])
        self.label = np.array([{"removed": 0, "covered": 1}[m["label"]] for m in meta])
        self.ident = [(m["seq"], int(m["row"]), int(m["L"]), int(m["t"])) for m in meta]


def j_tables(home: Path, seqs: list | None = None) -> dict:
    """Both halves' features, refused unless their rows are the rows file's (or `seqs`' rows), in its order."""
    import json
    want = [(r["seq"], r["row"], r["L"], r["t"]) for r in row_list(load_rows()) if seqs is None or r["seq"] in seqs]
    T = {}
    for h in (0, 1):
        cols, meta = {}, []
        for s in sorted({w[0] for w in want}):
            with np.load(Path(home) / f"feat-{h}" / s / "features.npz") as z:
                for k in z.files:
                    if k not in ("meta", "perfect", "scales"):
                        cols.setdefault(k, []).append(z[k])
                meta += json.loads(str(z["meta"]))
        T[h] = Tab({k: np.concatenate(v) for k, v in cols.items()}, meta)
        if T[h].ident != want:
            raise SystemExit(f"half {h}: the features' rows are not the rows file's")
    return T


def import_priv(T: dict) -> dict:
    """P-priv and G0-priv, imported row for row from study G2's and study G's features (never recomputed)."""
    import revisit_geometry as RG
    src = {"Ppriv_g2": (ROOT / "runs" / "revisit_geometry_g2" / "adt", "G1M"),
           "G0priv": (ROOT / "runs" / "revisit_geometry" / "gpu-3", "G0")}
    for name, (d, arm) in src.items():
        for h in (0, 1):
            t = RG.Table(Path(d) / f"feat-{h}")
            ix = {(m["seq"], int(m["row"]), int(m["L"]), int(m["t"])): n for n, m in enumerate(t.meta)}
            pick = np.array([ix[k] for k in T[h].ident])
            for c in ("u_ab", "has_foot"):
                T[h].c[f"{name}/{c}"] = t.c[f"{arm}/{c}"][pick]
    return T


def sel_rows(home: Path, seqs: list | None = None) -> list[dict]:
    import json
    out = []
    for s in sorted({r["seq"] for r in row_list(load_rows()) if seqs is None or r["seq"] in seqs}):
        out += json.loads((Path(home) / "store" / s / "sel.json").read_text())["rows"]
    return out


def store_cues(rows: list[dict], sel: list[dict]) -> np.ndarray:
    """The retrieval's own cues per row (section 2): log(time from f* to t in seconds + 0.01) and log(the store
    mask's area in pixels), both 0 on a row with no view, and the no-view indicator."""
    X = np.zeros((len(rows), 3))
    for n, (r, s) in enumerate(zip(rows, sel)):
        g = s.get("win")
        if g is None:
            X[n, 2] = 1.0
            continue
        X[n, 0] = np.log((int(r["t"]) - int(g["fstar"])) / FPS + 0.01)
        X[n, 1] = np.log(max(float(g.get("area512", 0)), 1.0))
    return X


def weightings(T: dict, sel: list[dict]) -> dict:
    """w1, study V's committed overlap weights on the privileged view's cues; w2, the predeclared second set on
    those cues, the retrieval's own and the no-view indicator, fitted once on all deciding rows; ones, all rows."""
    import cue_balance as CB
    rows = [r for r in row_list(load_rows()) if (r["seq"], r["row"], r["L"], r["t"]) in set(T[0].ident)]
    rec = CB.load()
    w1 = CB.weights_for(T[0].meta, rec)
    gap, area = CB.cues_for(T[0].meta, rec)
    X = np.c_[CB.cue_matrix(gap, area), store_cues(rows, sel)]
    keep = X.std(0) > 0                         # a column constant over the rows (no row without a view) carries nothing
    try:
        w2, e2, coef = CB.overlap_weights(X[:, keep], T[0].label)
    except np.linalg.LinAlgError:               # separation (a pilot's few rows): said, and w2 left undefined
        w2, e2, coef = np.full(len(rows), np.nan), np.full(len(rows), np.nan), {"failed": "singular"}
    return {"w1": w1, "w2": w2, "ones": np.ones(len(rows)), "e2": e2, "X": X, "coef2": coef, "cols2": keep.tolist()}


def kish(w) -> float:
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if (w > 0).any() else 0.0


def weighting_report(T: dict, W: dict) -> dict:
    """For each weighting: the fitted propensity's range, the Kish effective rows by label overall and within each
    half, and the weighted standardised mean difference of the store's own cues between the labels."""
    lab, fold = T[0].label, T[0].fold
    out = {}
    for name in ("w1", "w2"):
        w = W[name]
        if not np.isfinite(w).all():
            out[name] = {"failed": True}
            continue
        e = W["e2"] if name == "w2" else np.where(lab == 0, 1 - w, w)
        r = {"propensity_range": [float(np.nanmin(e)), float(np.nanmax(e))]}
        for part, m in (("all", np.ones(len(w), bool)), ("half0", fold == 0), ("half1", fold == 1)):
            r[f"kish_{part}"] = {"removed": kish(w[m & (lab == 0)]), "covered": kish(w[m & (lab == 1)])}
        smd = {}
        for j, cue in enumerate(("log_gap_store", "log_area_store", "no_view")):
            x = W["X"][:, 2 + j]
            a, b = x[lab == 0], x[lab == 1]
            sd = float(np.sqrt((a.var() + b.var()) / 2)) or 1.0
            smd[cue] = float((np.average(a, weights=w[lab == 0]) - np.average(b, weights=w[lab == 1])) / sd)
        r["store_cue_smd"] = smd
        out[name] = r
    return out


def make_arms(T: dict, w, names) -> dict:
    import cue_balance as CB
    return {n: CB.grid_arm(T, n, w) for n in names}


def J_point(A) -> float:
    import cue_balance as CB
    return float(CB.J_from(A.test_counts(np.ones((1, len(A.grid[0]["train"][0]))))[0]))


def J_ci(A, W) -> list:
    import cue_balance as CB
    return CB.interval(CB.J_from(A.test_counts(W)))


def diff(A: dict, W, Wr, x: str, y: str) -> dict:
    """G2's paired difference: fixed points over the unit resamples W, refitted over Wr; the class, and
    unresolved when the refitted interval puts it in another class."""
    import cue_balance as CB
    import revisit_geometry as RG
    d = CB.J_from(A[x].test_counts(W)) - CB.J_from(A[y].test_counts(W))
    dr = CB.J_from(A[x].test_counts(Wr, refit=True)) - CB.J_from(A[y].test_counts(Wr, refit=True))
    o = {"diff": J_point(A[x]) - J_point(A[y]), "ci": CB.interval(d), "se": float(np.nanstd(d)),
         "ci_refit": CB.interval(dr)}
    o["outcome_nominal"] = RG.outcome(o["diff"], o["ci"])
    o["outcome"] = o["outcome_nominal"] if RG.outcome(o["diff"], o["ci_refit"]) == o["outcome_nominal"] else "unresolved"
    return o


def class_table(T: dict, sel: list[dict], w, key: str = "class_win") -> dict:
    """Retrieval classes by label and by tercile of the thing's mask area at L: counts and weighted shares."""
    import cue_balance as CB
    _, area = CB.cues_for(T[0].meta, CB.load())
    cuts = np.percentile(area, [100 / 3, 200 / 3])
    terc = np.digitize(area, cuts)
    lab = T[0].label
    out = {}
    for ln, lv in (("removed", 0), ("covered", 1)):
        for tt in (None, 0, 1, 2):
            m = (lab == lv) & (np.ones(len(lab), bool) if tt is None else terc == tt)
            cls = np.array([s[key] for s in sel], object)[m]
            ww = np.asarray(w, float)[m]
            out[ln + ("" if tt is None else f"/tercile{tt}")] = {
                c: {"n": int((cls == c).sum()), "weighted_share": float(ww[cls == c].sum() / max(ww.sum(), 1e-12))}
                for c in sorted(set(cls))}
    out["area_tercile_cuts_px"] = cuts.tolist()
    return out


def subset(T: dict, m: np.ndarray) -> dict:
    """Both halves' tables on the rows `m` only (a conditional diagnostic)."""
    out = {}
    for h in (0, 1):
        t = Tab.__new__(Tab)
        t.c = {k: v[m] for k, v in T[h].c.items()}
        t.meta = [x for x, k in zip(T[h].meta, m) if k]
        t.unit_names, t.unit, t.fold, t.label = T[h].unit_names, T[h].unit[m], T[h].fold[m], T[h].label[m]
        t.ident = [x for x, k in zip(T[h].ident, m) if k]
        out[h] = t
    return out


def c_arm(T: dict, sel: list[dict], w):
    """C: the current view alone, called gone when its best cosine with the query is low (at or below a threshold
    cross-fitted on the halves); a row with no query is never called."""
    import cue_balance as CB
    score = np.array([-s["C"] if s.get("C") is not None else np.nan for s in sel], float)
    return CB.ThresholdArm(score, T[0].unit, T[0].label, T[0].fold, w, len(T[0].unit_names))


def shares_called(A, T: dict, w) -> dict:
    calls = A.calls()
    lab = T[0].label
    w = np.asarray(w, float)
    return {n: float((w * calls)[lab == v].sum() / max(w[lab == v].sum(), 1e-12)) for n, v in (("removed", 0), ("covered", 1))}


def check8(T: dict, w1) -> dict:
    """Study V's two values for G2's pair reproduced through this study's counting: balanced J 0.741 at G2's own
    operating points (fitted on all-rows J) and 0.732 with its points fitted on balanced J."""
    import cue_balance as CB
    import revisit_geometry as RG
    G2T = {h: RG.Table(ROOT / "runs" / "revisit_geometry_g2" / "adt" / f"feat-{h}") for h in (0, 1)}
    A = RG.Arm(G2T, "G1M")
    calls = CB.study_g_calls(G2T, A, "G1M")
    ix = {(m["seq"], int(m["row"]), int(m["L"]), int(m["t"])): n for n, m in enumerate(G2T[0].meta)}
    pick = np.array([ix[k] for k in T[0].ident])
    at_g2 = CB.J_of(CB.counts(calls[pick], T[0].unit, T[0].label, w1, len(T[0].unit_names)))
    fitted = J_point(CB.grid_arm(T, "Ppriv_g2", w1))
    return {"at_g2_points": at_g2, "fitted_balanced": fitted, "want": [0.741, 0.732],
            "pass": abs(at_g2 - 0.741) <= 0.001 and abs(fitted - 0.732) <= 0.001}


def checks_from_runs(home: Path, sel: list[dict], seqs) -> dict:
    """Checks 1 (the perfect store), 5 (causality and the window) and 6 (emptied masks), from the pod's records."""
    import json
    perf = {"rows": 0, "same_fstar": 0, "same_R": 0}
    for s in seqs:
        with np.load(Path(home) / "feat-0" / s / "features.npz") as z:
            p = json.loads(str(z["perfect"]))
        for k in perf:
            perf[k] += p[k]
    recs = [json.loads((Path(home) / "store" / s / "DONE").read_text()) for s in seqs]
    rows = [r for r in row_list(load_rows()) if r["seq"] in set(seqs)]
    late = sum(1 for r, s in zip(rows, sel) for key in ("win", "win_L") if s.get(key) and
               not (s[key]["fstar"] < r["t"] and s["window"][0] <= s[key]["fstar"] <= (s["window"][1] if key == "win"
                                                                                         else s["window_L"][1])))
    photos = json.loads(PHOTOS.read_text())["photos"] if PHOTOS.exists() else []
    return {"perfect_store": perf | {"pass": perf["same_fstar"] == perf["rows"] == perf["same_R"]},
            "read_outside": sum(r["read_outside"] for r in recs), "windows_not_before_t":
                sum(1 for s, r in zip(sel, rows) if s["window"] and s["window"][1] >= r["t"]),
            "fstar_outside_window_or_late": late, "emptied_masks": sum(r["emptied"] for r in recs),
            "photos_from_own_unit": sum(1 for p in photos if p.get("seq") and
                                        load_rows()["sequences"][p["seq"]]["unit"] == p["unit"])}


def cmd_calibrate(a) -> None:
    """Section 6, after the run and before any deciding arm's J: the record the reading refuses without."""
    import json
    import subprocess
    import cue_balance as CB
    home = Path(a.home)
    seqs = sorted(s for s in load_rows()["sequences"] if (home / "feat-1" / s / "DONE").exists() and
                  load_rows()["sequences"][s]["rows"])
    want = sorted(s for s, v in load_rows()["sequences"].items() if v["rows"])
    if seqs != want and not a.partial:
        raise SystemExit(f"{len(want) - len(seqs)} sequences have no features: refused (--partial for a pilot)")
    T = import_priv(j_tables(home, seqs))
    sel = sel_rows(home, seqs)
    W = weightings(T, sel)
    U = len(T[0].unit_names)
    Wb = CB.boot_W(U, B, 0)
    rec = {"design_commit": DESIGN_COMMIT, "code_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
           capture_output=True, text=True).stdout.strip(), "code_dirty": code_changes("HEAD"), "rows": len(sel),
           "sequences": len(seqs),
           "partial": seqs != want}
    rec["classes"] = {k: class_table(T, sel, W["w1"], f"class_{k}") for k in ("win", "win_L", "lit")}
    win = [s["win"] for s in sel if s.get("win")]
    rec["fallback"] = {"rows_with_view": len(win), "not_confident": sum(not g["confident"] for g in win)}
    rows = [r for r in row_list(load_rows()) if r["seq"] in set(seqs)]
    before = np.array([(r["L"] - s["win"]["fstar"]) / FPS for r, s in zip(rows, sel) if s.get("win")])
    rec["fstar_before_L_s"] = {"median": float(np.median(before)) if len(before) else None,
                               "p10_p90": np.percentile(before, [10, 90]).tolist() if len(before) else None,
                               "after_L": int((before < 0).sum())}
    mv = [s["mask_win"] for s in sel if s.get("mask_win")]
    rec["store_mask_vs_adt_on_thing_rows"] = {k: float(np.median([x[k] for x in mv])) if mv else None
                                              for k in ("iou", "precision", "recall")}
    rec["weightings"] = weighting_report(T, W) | {"w2_columns_used": W["cols2"], "w2_coef": W["coef2"]}
    cal = {}
    for wname in ("w1", "ones"):
        A = make_arms(T, W[wname], ("Rstore", "Rgrid", "G0store", "Rperfect"))
        A["C"] = c_arm(T, sel, W[wname])
        cal[wname] = {n: {"J": J_point(x), "ci": J_ci(x, Wb)} for n, x in A.items()}
        d = CB.J_from(A["Rstore"].test_counts(Wb)) - CB.J_from(A["G0store"].test_counts(Wb))
        cal[wname]["Rstore-G0store"] = {"diff": cal[wname]["Rstore"]["J"] - cal[wname]["G0store"]["J"],
                                        "ci": CB.interval(d), "se": float(np.nanstd(d))}
    rec["calibration_arms"] = cal
    rec["precision"] = {"planning_se_range": [0.034, 0.044],
                        "se_J_G0store_w1": float(np.nanstd(CB.J_from(make_arms(T, W["w1"], ("G0store",))["G0store"].test_counts(Wb)))),
                        "note": "D's own standard error is not computed before the reading; the planning range "
                                "(section 6) stands, with J(G0-store)'s spread beside it"}
    rec["checks"] = checks_from_runs(home, sel, seqs) | {"check8": check8(T, W["w1"])}
    for f in ("check1.json", "check2.json", "check7.json"):
        p = home / f
        rec["checks"][f[:-5]] = json.loads(p.read_text()) if p.exists() else None
    Path(a.out).write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps({k: rec[k] for k in ("rows", "fallback", "calibration_arms")}, indent=1, default=float)[:3000])


def _tree(p: str) -> bytes:
    return (ROOT / p).read_bytes().replace(b"\r\n", b"\n")


def _at(commit: str, p: str) -> bytes | None:
    import subprocess
    r = subprocess.run(["git", "show", f"{commit}:{p}"], cwd=ROOT, capture_output=True)
    return None if r.returncode else r.stdout.replace(b"\r\n", b"\n")


def code_changes(frozen: str, against: str | None = None) -> list[str]:
    """The measuring files whose bytes differ between the frozen commit and `against` (a commit; the tree when
    None), line endings aside."""
    out = []
    for p in CODE:
        ref = _at(frozen, p)
        if ref is None or ref != (_tree(p) if against is None else _at(against, p)):
            out.append(p)
    return out


def _cal_committed(cal: Path) -> None:
    import subprocess
    rel = Path(cal).resolve().relative_to(ROOT).as_posix()
    st = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=ROOT, capture_output=True, text=True).stdout
    known = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    if not known or st.strip():
        raise SystemExit(f"{rel}: the calibration record is not committed as it stands: the reading refuses")


def frozen_ok(cal: Path, frozen: str) -> None:
    """The design FROZEN at its commit; the calibration record committed as it stands and made on a clean tree; and
    every measuring file, in the tree and in the calibration's commit, byte for byte the frozen commit's."""
    import json
    import subprocess
    r = subprocess.run(["git", "show", f"{DESIGN_COMMIT}:{DESIGN}"], cwd=ROOT, capture_output=True)
    if r.returncode or "FROZEN" not in r.stdout.decode("utf-8").split("\n")[2]:
        raise SystemExit(f"{DESIGN} is not FROZEN at {DESIGN_COMMIT}: refused")
    _cal_committed(cal)
    bad = code_changes(frozen)
    if bad:
        raise SystemExit(f"measuring code differs from the frozen commit {frozen}: {', '.join(bad)}: the reading refuses")
    rec = json.loads(Path(cal).read_text())
    if rec.get("code_dirty") is None or rec["code_dirty"]:
        raise SystemExit(f"the calibration ran on changed measuring code ({rec.get('code_dirty')}): the reading refuses")
    bad = code_changes(frozen, rec["code_commit"])
    if bad:
        raise SystemExit(f"the calibration's commit {rec['code_commit']} differs from the frozen commit {frozen}: "
                         f"{', '.join(bad)}: the reading refuses")


def cmd_read(a) -> None:
    """Section 5: D under both weightings, the deciding class, and everything reported beside."""
    import json
    import cue_balance as CB
    home = Path(a.home)
    frozen_ok(Path(a.calibration), a.frozen)
    cal = json.loads(Path(a.calibration).read_text())
    if cal["partial"]:
        raise SystemExit("the calibration record is a pilot's: refused")
    seqs = sorted(s for s, v in load_rows()["sequences"].items() if v["rows"])
    T = import_priv(j_tables(home, seqs))
    sel = sel_rows(home, seqs)
    W = weightings(T, sel)
    U = len(T[0].unit_names)
    Wb, Wr = CB.boot_W(U, B, 0), CB.boot_W(U, B_REFIT, 1)
    names = ("Pstore", "G0store", "Rstore", "Rgrid", "Pgrid", "PstoreL", "G0storeL", "Ppriv_g2", "G0priv")
    res = {"design_commit": DESIGN_COMMIT, "frozen_code_commit": a.frozen, "calibration": a.calibration,
           "rows": len(sel)}
    for wname in ("w1", "w2", "ones"):
        A = make_arms(T, W[wname], names)
        A["C"] = c_arm(T, sel, W[wname])
        r = {"J": {n: {"J": J_point(x), "ci": J_ci(x, Wb)} for n, x in A.items()},
             "D": diff(A, Wb, Wr, "Pstore", "G0store"),
             "D_L": diff(A, Wb, Wr, "PstoreL", "G0storeL"),
             "Pstore-Ppriv": diff(A, Wb, Wr, "Pstore", "Ppriv_g2"),
             "Pgrid-Ppriv": diff(A, Wb, Wr, "Pgrid", "Ppriv_g2"),
             "priv_gain": diff(A, Wb, Wr, "Ppriv_g2", "G0priv"),
             "called": {n: shares_called(x, T, W[wname]) for n, x in A.items()}}
        r["gain_kept"] = r["D"]["diff"] / r["priv_gain"]["diff"] if r["priv_gain"]["diff"] else None
        res[wname] = r
    res["deciding_class"] = res["w1"]["D"]["outcome"] if res["w1"]["D"]["outcome"] == res["w2"]["D"]["outcome"] \
        else "unresolved"
    res["all_rows_class"] = res["ones"]["D"]["outcome"]
    thing = np.array([s["class_win"] == "thing" for s in sel])
    Ts = subset(T, thing)
    At = make_arms(Ts, W["w1"][thing], ("Pstore", "G0store"))
    res["thing_rows_only"] = {"rows": int(thing.sum()), "J": {n: J_point(x) for n, x in At.items()}}
    curve = {}
    for s in sel:
        for tau, c in (s.get("tau_curve") or {}).items():
            curve.setdefault(tau, [0, 0])
            curve[tau][0] += int(c == "thing")
            curve[tau][1] += 1
    res["tau_curve_thing_share"] = {k: v[0] / max(v[1], 1) for k, v in sorted(curve.items(), key=lambda x: float(x[0]))}
    res["literal_classes"] = cal["classes"]["lit"]
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({"deciding_class": res["deciding_class"], "w1_D": res["w1"]["D"], "w2_D": res["w2"]["D"],
                      "all_rows_D": res["ones"]["D"]}, indent=1, default=float))


def cmd_check1(a) -> None:
    """Check 1 on real data: J's adapter (study G's `look`, called as the pod's features call it) on route 8's frames
    with ADT's mask at L reproduces study G's R columns with rendered depth and its G0 columns with route 8's Depth
    Anything maps and each half's G0 scale, row for row; and their J (study G's counting) 0.952 and 0.454."""
    import json
    import revisit_geometry as RG
    import support_real as SR
    G = {h: RG.Table(ROOT / "runs" / "revisit_geometry" / "gpu-3" / f"feat-{h}") for h in (0, 1)}
    sc = json.loads((ROOT / "runs" / "revisit_geometry" / "gpu-3" / "scales.json").read_text())
    ix = {(m["seq"], int(m["row"])): n for n, m in enumerate(G[0].meta)}
    same = {"R": [0, 0], "G0_0": [0, 0], "G0_1": [0, 0]}
    for s, v in sorted(load_rows()["sequences"].items()):
        if not v["rows"]:
            continue
        Sq = SR.Seq(Path(a.frames) / s, Path(a.depth) / s)
        for r in v["rows"]:
            n = ix[(s, r["row"])]
            L, t, uid = r["L"], r["t"], r["uid"]
            centre = SR.grid_world(*(np.array(x) for x in r["box"])).mean(0)
            mk, cL, cT = Sq.mask(L, uid), Sq.c2w[Sq.pos[L]], Sq.c2w[Sq.pos[t]]
            for key, DL, Dt, h in (("R", Sq.gt(L), Sq.gt(t), 0),
                                   ("G0_0", Sq.est(L, sc["0"]["G0"]), Sq.est(t, sc["0"]["G0"]), 0),
                                   ("G0_1", Sq.est(L, sc["1"]["G0"]), Sq.est(t, sc["1"]["G0"]), 1)):
                d = RG.look(mk, DL, Sq.K, cL, Dt, Sq.K, cT, centre)
                arm = "R" if key == "R" else "G0"
                ok = bool(d["has_foot"]) == bool(G[h].c[f"{arm}/has_foot"][n]) and \
                    np.array_equal(np.asarray(d["u_ab"], float), G[h].c[f"{arm}/u_ab"][n], equal_nan=True)
                same[key][0] += int(ok)
                same[key][1] += 1
    Jg = {p: J_point_studyg(G, p) for p in ("R", "G0")}
    out = {"rows_identical": same, "J_study_g_counting": Jg,
           "pass": all(x[0] == x[1] for x in same.values()) and abs(Jg["R"] - 0.9517684074270512) < 1e-9
           and abs(Jg["G0"] - 0.4537946500924517) < 1e-9}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def J_point_studyg(G: dict, prefix: str) -> float:
    import revisit_geometry as RG
    A = RG.Arm(G, prefix)
    return float(RG.J_from(A.test_counts(np.ones((1, len(G[0].unit_names))))[0]))


def cmd_check2(a) -> None:
    """Check 2 on the pod's outputs: the pair on (L, t) with ADT's mask for check 2's 50 seeded rows, through J's
    code, against study G2's own features -- the call at G2's operating points (each row read in the half whose
    point applies to it) on at least 48 of 50 rows and a median free-share difference at that margin of at most 0.02;
    and Depth Anything V2 on the rows' test frames against route 8's saved maps, a median relative difference of at
    most 1%."""
    import json
    import revisit_geometry as RG
    import study_j_gpu as JG
    home = Path(a.home)
    G2T = {h: RG.Table(ROOT / "runs" / "revisit_geometry_g2" / "adt" / f"feat-{h}") for h in (0, 1)}
    A = RG.Arm(G2T, "G1M")
    ix = {(m["seq"], int(m["row"])): n for n, m in enumerate(G2T[0].meta)}
    rows = {(r["seq"], r["row"]): r for r in row_list(load_rows())}
    agree, du, n = 0, [], 0
    folds = RG.unit_folds()
    for seq, row in sorted(JG.check2_rows()):
        f = 1 - folds[rows[(seq, row)]["unit"]]           # the half whose point is applied to this row
        pt = A.points[f]
        with np.load(home / f"feat-{f}" / seq / "features.npz") as z:
            meta = json.loads(str(z["meta"]))
            k = next(i for i, m in enumerate(meta) if int(m["row"]) == row)
            uj, hj = z["Ppriv/u_ab"][k], bool(z["Ppriv/has_foot"][k])
        g = ix[(seq, row)]
        ug, hg = G2T[f].c["G1M/u_ab"][g], bool(G2T[f].c["G1M/has_foot"][g])
        cj = hj and np.isfinite(uj[pt["ab"]]) and uj[pt["ab"]] >= pt["thr"]
        cg = hg and np.isfinite(ug[pt["ab"]]) and ug[pt["ab"]] >= pt["thr"]
        agree += int(cj == cg)
        if np.isfinite(uj[pt["ab"]]) and np.isfinite(ug[pt["ab"]]):
            du.append(abs(float(uj[pt["ab"]]) - float(ug[pt["ab"]])))
        n += 1
    out = {"pair": {"rows": n, "same_call": agree, "median_free_share_diff": float(np.median(du)) if du else None,
                    "pass": agree >= 48 and du and float(np.median(du)) <= 0.02}}
    p = home / "check2_da2.npz"
    if p.exists():
        rel = []
        with np.load(p) as z:
            for key in z.files:
                seq, t = key.rsplit(":", 1)
                d = np.load(Path(a.route8_depth) / seq / "depth.npz")
                ref = d["met"][[int(x) for x in d["idx"]].index(int(t))].astype(np.float32)
                x = z[key].astype(np.float32)
                ok = np.isfinite(x) & np.isfinite(ref) & (ref > 0.05)
                rel.append(float(np.median(np.abs(x[ok] - ref[ok]) / ref[ok])))
        out["da2"] = {"frames": len(rel), "median_rel_diff_median": float(np.median(rel)) if rel else None,
                      "median_rel_diff_max": float(np.max(rel)) if rel else None,
                      "pass": bool(rel) and float(np.median(rel)) <= 0.01}
    out["pass"] = bool(out["pair"]["pass"] and out.get("da2", {}).get("pass"))
    (home / "check2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


def main():
    import argparse
    import json
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rows")
    p.add_argument("units_root", help="route 8's frames folder (its units.json per sequence)")
    p = sub.add_parser("photos")
    p.add_argument("records", help="the extraction's records (<seq>.j.json)")
    p = sub.add_parser("check7")
    p.add_argument("records")
    p.add_argument("route8_frames")
    p.add_argument("out")
    p = sub.add_parser("calibrate")
    p.add_argument("home", help="the pod's outputs here (store/, feat-0/, feat-1/, check json)")
    p.add_argument("out")
    p.add_argument("--partial", action="store_true", help="a pilot's sequences only (never read)")
    p = sub.add_parser("read")
    p.add_argument("home")
    p.add_argument("calibration")
    p.add_argument("out")
    p.add_argument("--frozen", required=True, help="the commit whose measuring code (CODE) the reading must match")
    p = sub.add_parser("check1")
    p.add_argument("frames")
    p.add_argument("depth")
    p.add_argument("out")
    p = sub.add_parser("check2")
    p.add_argument("home")
    p.add_argument("route8_depth")
    a = ap.parse_args()
    if a.cmd in ("calibrate", "read", "check1", "check2"):
        {"calibrate": cmd_calibrate, "read": cmd_read, "check1": cmd_check1, "check2": cmd_check2}[a.cmd](a)
    elif a.cmd == "rows":
        ROWS.write_text(json.dumps(build_rows(Path(a.units_root)), separators=(",", ":")))
    elif a.cmd == "photos":
        rec = build_photos(Path(a.records))
        PHOTOS.write_text(json.dumps(rec, indent=0))
        print({k: rec[k] for k in ("sequences_read", "pairs", "without_photo")})
    elif a.cmd == "check7":
        rec = check7(Path(a.records), Path(a.route8_frames))
        Path(a.out).write_text(json.dumps(rec, indent=1))
        print(json.dumps({k: v for k, v in rec.items() if k != "bad"}), rec["bad"][:5])


if __name__ == "__main__":
    main()
