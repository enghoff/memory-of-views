"""Route 2's store of what was seen: the pure parts (docs/route-store-seen.md, sections 4-10).

A store is one clip's entries -- a kept frame's index at Ego4D VQ2D's 5 frames a second, a
region's box in the clip's original pixels, the region's unit-length feature vector, its area
as a share of the frame and the segmenter's predicted IoU -- written as the clip streams past.
A query at query frame `q` reads only entries before `q` (section 4); its vector is read from
its photo -- the crop widened by a declared margin, on a mean-colour canvas (arm A1; arm A5
reads it from the crop's whole frame, as RELOCATE does) -- and it is answered by the latest
kept frame whose best entry matches it at `tau` or more (`tau` set on the development queries
by `choose_tau`), widened over
neighbouring kept frames that score at least `rho` of it, and filled to every frame with
interpolated boxes, because the official evaluator takes one contiguous run of boxes
(section 6). The arms (section 7), the instrument's perfect, empty and broken stores
(section 10), the bootstrap over videos (section 9) and the pilot's stride rule (section 11)
are here too. Nothing here loads a model or reads Ego4D: the segmenter, the features and the
offline reference's tracker are in store_seen_models.py, and scoring in store_seen_eval.py.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TAU = 0.70                    # RELOCATE's candidate threshold on DINO ViT-B/8 region tokens (its section 3.2), for a
                              # query encoded in its own frame as video regions are; the base of the rule below
TAU_GRID = tuple(round(0.30 + 0.05 * i, 2) for i in range(13))   # the development rule's values, 0.30 .. 0.90
TAU_MIN_GAIN = 2              # development queries a grid value must answer beyond TAU's to replace it
PAD = 1.0                     # A1's photo: the crop box widened by this times its own width and height on each side
K8_SHARE = 0.80               # K8: the share of object-sized regions that must find their own entry (and, for the
                              # whole frame, reach TAU with it)
RHO = 0.80                    # RELOCATE's suppression extent: neighbours down to 80% of the peak
STRIDES = (2, 3, 5)           # the pilot rule's choices, densest first: 2.5, 1.67 and 1 kept frames a second
GRID_FALLBACK = 24            # the prompt grid if stride 5 at 32 x 32 is over budget
PROJECTED_LIMIT_USD = 4.50    # the decision's limit on the projected total: the $5.00 ceiling less a $0.50 reserve
HANDLING_USD = 0.15           # the decision's allowance for the card's time on transfers, results home and scoring
MAX_ENTRIES = 200             # entries kept per kept frame at most, the highest predicted IoU first (section 5)
SEED = 20261117


@dataclass
class Store:
    """One clip's entries; every array has one row per entry, in write order."""
    frame: np.ndarray                      # int32, the kept frame's index at 5 frames a second
    box: np.ndarray                        # float32 (n, 4), x1 y1 x2 y2 in the clip's original pixels
    vec: np.ndarray                        # float16 (n, d), unit length
    area: np.ndarray | None = None         # float16, the mask's share of the frame
    iou: np.ndarray | None = None          # float16, the segmenter's predicted IoU
    stride: int = 1                        # the kept-frame grid: frames 0, stride, 2 * stride, ...

    def __post_init__(self):
        self.frame = np.asarray(self.frame, np.int32).reshape(-1)
        self.box = np.asarray(self.box, np.float32).reshape(-1, 4)
        n = len(self.frame)
        self.vec = np.asarray(self.vec, np.float16).reshape(n, -1) if n else np.zeros((0, 1), np.float16)
        if len(self.box) != n:
            raise ValueError("a store's boxes and frames differ in number")
        if n and np.any(self.frame % self.stride):
            raise ValueError("an entry lies off the store's kept-frame grid")

    def __len__(self) -> int:
        return len(self.frame)

    def nbytes(self) -> int:
        """Memory as stored: every array the entries carry (frames, boxes, vectors, areas, IoUs)."""
        return sum(a.nbytes for a in (self.frame, self.box, self.vec, self.area, self.iou) if a is not None)

    def take(self, keep: np.ndarray, stride: int | None = None) -> "Store":
        sub = lambda a: None if a is None else a[keep]
        return Store(self.frame[keep], self.box[keep], self.vec[keep], sub(self.area), sub(self.iou),
                     stride or self.stride)

    def save(self, path: Path) -> None:
        extra = {k: v for k, v in (("area", self.area), ("iou", self.iou)) if v is not None}
        np.savez(path, frame=self.frame, box=self.box, vec=self.vec, stride=np.int32(self.stride), **extra)

    @staticmethod
    def load(path: Path) -> "Store":
        z = np.load(path)
        return Store(z["frame"], z["box"], z["vec"], z["area"] if "area" in z else None,
                     z["iou"] if "iou" in z else None, int(z["stride"]))

    @staticmethod
    def empty(stride: int = 1, dim: int = 768) -> "Store":
        return Store(np.zeros(0, np.int32), np.zeros((0, 4), np.float32), np.zeros((0, dim), np.float16),
                     stride=stride)


@dataclass
class Answer:
    """One query's answer: a contiguous run of frames with one box each, and a score."""
    frames: list[int]
    boxes: np.ndarray                      # (len(frames), 4) x1 y1 x2 y2
    score: float
    fstar: int | None = None               # the latest confident kept frame (None: no entry before q)
    run: tuple[int, int] | None = None     # the first and last kept frames of the run
    read_after_q: int = 0                  # entries at or after q that reached the similarity (K5: must be 0)
    confident: bool = False                # whether fstar reached tau (False: the best-scoring fallback)

    def to_official(self) -> dict:
        """The evaluator's prediction for one query set: {"bboxes": [...], "score": s}."""
        return {"bboxes": [{"fno": int(f), "x1": float(b[0]), "y1": float(b[1]), "x2": float(b[2]),
                            "y2": float(b[3])} for f, b in zip(self.frames, self.boxes)],
                "score": float(self.score)}


EMPTY = Answer([], np.zeros((0, 4), np.float32), 0.0)


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


def frame_scores(store: Store, qvec: np.ndarray, q: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Each kept frame before q, its best entry's cosine with the query, and that entry's box.

    Returns (grid frames before q, their scores (-inf where a kept frame holds no entry), their
    boxes, entries at or after q that reached the similarity). Only entries before q are read.
    """
    grid = np.arange(0, max(q, 0), store.stride, dtype=np.int64)
    scores = np.full(len(grid), -np.inf, np.float32)
    boxes = np.zeros((len(grid), 4), np.float32)
    before = store.frame < q
    read_after = int(np.count_nonzero(store.frame[before] >= q))          # by construction 0; counted for K5
    if not np.any(before) or not len(grid):
        return grid, scores, boxes, read_after
    sims = store.vec[before].astype(np.float32) @ unit(qvec).reshape(-1)
    fr, bx = store.frame[before], store.box[before]
    slot = fr // store.stride
    order = np.lexsort((sims, slot))                                       # by slot, best last
    last_of_slot = np.r_[slot[order][1:] != slot[order][:-1], True]
    best = order[last_of_slot]
    scores[slot[best]] = sims[best]
    boxes[slot[best]] = bx[best]
    return grid, scores, boxes, read_after


def fill(first: int, last: int, kept: list[int], kept_boxes: np.ndarray, stride: int, q: int
         ) -> tuple[list[int], np.ndarray]:
    """Every frame from half a stride before `first` to half a stride after `last`, inside [0, q - 1],
    with boxes interpolated linearly between kept frames and held beyond the ends."""
    lo, hi = max(0, first - stride // 2), min(q - 1, last + stride // 2)
    if hi < lo:
        return [], np.zeros((0, 4), np.float32)
    frames = list(range(lo, hi + 1))
    k = np.asarray(kept, np.float64)
    out = np.stack([np.interp(frames, k, kept_boxes[:, j]) for j in range(4)], axis=1).astype(np.float32)
    return frames, out


def lookup(store: Store, qvec: np.ndarray, q: int, tau: float = TAU, rho: float = RHO) -> Answer:
    """Section 6: the latest confident kept frame, its run of neighbours, filled to every frame."""
    grid, scores, boxes, read_after = frame_scores(store, qvec, q)
    if not np.isfinite(scores).any():
        return Answer([], np.zeros((0, 4), np.float32), 0.0, read_after_q=read_after)
    confident = np.flatnonzero(scores >= tau)
    if len(confident):
        i = int(confident[-1])
    else:                                                                  # always answer: the best, latest on ties
        i = int(len(scores) - 1 - np.argmax(scores[::-1]))
    s = float(scores[i])
    floor = rho * s if s > 0 else np.inf                                   # a non-positive best stands alone
    a = b = i
    while a - 1 >= 0 and scores[a - 1] >= floor:
        a -= 1
    while b + 1 < len(scores) and scores[b + 1] >= floor:
        b += 1
    kept = [int(f) for f in grid[a:b + 1]]
    frames, out = fill(kept[0], kept[-1], kept, boxes[a:b + 1], store.stride, q)
    return Answer(frames, out, s, int(grid[i]), (kept[0], kept[-1]), read_after, bool(len(confident)))


def choose_tau(successes: dict[float, int], base: float = TAU, min_gain: int = TAU_MIN_GAIN) -> float:
    """Section 6's rule for an arm's threshold, fixed before any development query is read: `successes` maps
    each value of TAU_GRID to the development queries the arm answers successfully at it. The threshold stays
    at `base` unless some value answers at least `min_gain` more queries; then the value answering most is
    taken, the nearest `base` on ties, then the lower."""
    best = max(successes.values())
    if best < successes[base] + min_gain:
        return base
    return min((t for t, k in successes.items() if k == best), key=lambda t: (abs(t - base), t))


def k8_summary(rows: list[dict], arm: str, tau: float = TAU) -> dict:
    """One arm's K8 readings: each row is one object-sized region queried from its own frame, with its cosine
    against the store's own entry for it (`self`) and whether that entry is the frame's best match."""
    n = len(rows)
    selfs = [r[arm]["self"] for r in rows]
    return {"n": n, "tau": tau, "median_self": float(np.median(selfs)) if n else None,
            "share_at_tau": float(np.mean([s >= tau for s in selfs])) if n else 0.0,
            "share_own_best": float(np.mean([bool(r[arm]["own_is_best"]) for r in rows])) if n else 0.0}


def k8_verdict(rows: list[dict], tau: float = TAU, share: float = K8_SHARE) -> dict:
    """K8, the query encoding's known answer (section 10). Passed when (a) the whole-frame query (A5), which
    shares every step with the store's writer but the mask's prompt, reaches `tau` with its own entry for at
    least `share` of the regions -- the shared path is intact -- and (b) A1's photo finds its own entry the
    frame's best for at least `share` of them -- the photo keeps the region apart from its neighbours. A1's
    median cosine is reported against `tau`, the base of the development rule, without a bar: each arm's
    threshold is set on development, so the photo's absolute scale does not decide the answer."""
    a1, a5 = k8_summary(rows, "A1", tau), k8_summary(rows, "A5", tau)
    ok = bool(rows) and a5["share_at_tau"] >= share and a1["share_own_best"] >= share
    return {"A1": a1, "A5": a5, "share": share, "passed": ok}


def half_rate(store: Store) -> Store:
    """Arm A2: the same store with every other kept frame dropped (the grid's stride doubled)."""
    return store.take(store.frame % (2 * store.stride) == 0, 2 * store.stride)


def query_seed(qid: str, salt: str = "") -> int:
    return int.from_bytes(hashlib.sha256(f"{SEED}:{salt}:{qid}".encode()).digest()[:8], "little")


def random_answer(store: Store, q: int, qid: str) -> Answer:
    """Arm A3: a uniformly random kept frame before q holding entries, a random entry in it, answered as
    that single frame (no padding)."""
    before = np.flatnonzero(store.frame < q)
    if not len(before):
        return Answer([], np.zeros((0, 4), np.float32), 0.0)
    rng = np.random.default_rng(query_seed(qid, "random"))
    frames = np.unique(store.frame[before])
    f = int(rng.choice(frames))
    pick = int(rng.choice(before[store.frame[before] == f]))
    return Answer([f], store.box[pick:pick + 1].astype(np.float32), 0.0, f, (f, f))


def track_answer(boxes: dict[int, list[float] | None], fstar: int, score: float) -> Answer:
    """Arm A4's answer from the tracker's per-frame boxes (None where the mask is empty) around `fstar`:
    the run ends at the last non-empty frame before two consecutive empty ones (or the window's end),
    and a single empty frame inside the run takes a box interpolated between its neighbours."""
    if boxes.get(fstar) is None:
        return Answer([], np.zeros((0, 4), np.float32), score, fstar)

    def reach(step: int) -> int:
        f, last = fstar, fstar
        while True:
            a, b = f + step, f + 2 * step
            if a not in boxes:
                return last
            if boxes[a] is not None:
                f = last = a
            elif b in boxes and boxes[b] is not None:
                f = last = b
            else:
                return last

    lo, hi = reach(-1), reach(+1)
    have = [f for f in range(lo, hi + 1) if boxes.get(f) is not None]
    hb = np.array([boxes[f] for f in have], np.float64)
    frames = list(range(lo, hi + 1))
    out = np.stack([np.interp(frames, have, hb[:, j]) for j in range(4)], axis=1).astype(np.float32)
    return Answer(frames, out, score, fstar, (lo, hi))


def perfect_store(truth: list[tuple[int, list[float]]], qvec: np.ndarray, stride: int = 1) -> Store:
    """K2: entries only on the true track's boxes (on kept frames when stride > 1), each the query's vector."""
    rows = [(f, b) for f, b in truth if f % stride == 0]
    if not rows:
        return Store.empty(stride, len(np.asarray(qvec).reshape(-1)))
    v = np.repeat(unit(qvec).reshape(1, -1), len(rows), 0)
    return Store(np.array([f for f, _ in rows]), np.array([b for _, b in rows]), v, stride=stride)


def time_shuffled(store: Store, salt: str) -> Store:
    """K4a: the kept frames' indices permuted within the clip; every entry keeps its contents."""
    frames = np.unique(store.frame)
    if len(frames) < 2:
        return store
    rng = np.random.default_rng(query_seed(salt, "shuffle"))
    perm = dict(zip(frames.tolist(), rng.permutation(frames).tolist()))
    return Store(np.array([perm[int(f)] for f in store.frame], np.int32), store.box, store.vec,
                 store.area, store.iou, store.stride)


def foreign(stores: dict[str, Store], sizes: dict[str, tuple[int, int]] | None = None) -> dict[str, Store]:
    """K4b: each clip's entries replaced by another clip's (a rotation of the sorted clip ids), the foreign
    frames kept as they were and, given the clips' sizes (w, h), the boxes scaled to the receiving clip."""
    ids = sorted(stores)
    if len(ids) < 2:
        raise ValueError("a foreign store needs at least two clips")
    out = {}
    for i, cid in enumerate(ids):
        src = ids[(i + 1) % len(ids)]
        st = stores[src]
        if sizes is not None:
            sx, sy = sizes[cid][0] / sizes[src][0], sizes[cid][1] / sizes[src][1]
            st = Store(st.frame, st.box * np.array([sx, sy, sx, sy], np.float32), st.vec, st.area, st.iou, st.stride)
        out[cid] = st
    return out


def bootstrap_by_video(success: np.ndarray, video: list[str], n: int = 10_000, seed: int = SEED
                       ) -> tuple[float, float, float]:
    """Section 9: the mean success (0-100) and its 95% percentile interval, resampling parent videos."""
    success = np.asarray(success, np.float64)
    vids = sorted(set(video))
    idx = {v: i for i, v in enumerate(vids)}
    g = np.array([idx[v] for v in video])
    hits = np.bincount(g, weights=success, minlength=len(vids))
    counts = np.bincount(g, minlength=len(vids)).astype(np.float64)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(vids), size=(n, len(vids)))
    means = hits[draw].sum(1) / counts[draw].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return 100.0 * success.mean(), 100.0 * lo, 100.0 * hi


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """A binomial proportion's 95% Wilson interval, in per cent (ESOM's own uncertainty, section 9)."""
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100.0 * (c - h), 100.0 * (c + h)


MEAN_RGB = (124, 116, 104)    # the feature network's normalisation mean (0.485, 0.456, 0.406) x 255, rounded


def crop_pixels(box: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    """The annotated crop box as whole pixels inside the frame: x1, y1 down, x2, y2 up, clipped."""
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
    x2, y2 = min(width, int(math.ceil(x2))), min(height, int(math.ceil(y2)))
    return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


def photo_window(box, width: int, height: int, pad: float = PAD) -> tuple[int, int, int, int]:
    """The query photo's declared window: the crop box widened by `pad` times its width and height on each
    side, rasterised outwards and clipped to the frame."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    return crop_pixels((box[0] - pad * bw, box[1] - pad * bh, box[2] + pad * bw, box[3] + pad * bh), width, height)


def query_canvas(frame: np.ndarray, box: tuple[float, float, float, float], pad: float = 0.0
                 ) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """The query's photo (sections 4 and 7): the crop box widened by `pad` times its own width and height on
    each side, rasterised outwards and clipped to the frame -- the declared window -- pasted at the centre of
    a canvas the size of its frame filled with the feature network's mean colour. Returns the canvas and the
    crop's own pixels on it (the segmenter's prompt). No pixel of `frame` outside the window is read (K7).
    `pad` 0 is the crop alone."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = photo_window(box, w, h, pad)
    win = frame[y1:y2, x1:x2]
    ch, cw = win.shape[:2]
    canvas = np.empty_like(frame)
    canvas[...] = np.asarray(MEAN_RGB, frame.dtype)
    oy, ox = (h - ch) // 2, (w - cw) // 2
    canvas[oy:oy + ch, ox:ox + cw] = win
    c1, d1, c2, d2 = crop_pixels(box, w, h)
    return canvas, (c1 - x1 + ox, d1 - y1 + oy, c2 - x1 + ox, d2 - y1 + oy)


def entry_bytes(dim: int = 768) -> int:
    """One entry as stored: frame (int32), box (4 float32), vector (dim float16), area and IoU (float16)."""
    return 4 + 16 + 2 * dim + 2 + 2


def memory_bound(clip_frames: int, stride: int, dim: int = 768, cap: int = MAX_ENTRIES) -> int:
    """Section 8: the most a whole clip's store can hold -- its kept frames times the cap on entries per
    kept frame times an entry's bytes. Enforced by the writer's cap, so it holds for any clip."""
    return math.ceil(clip_frames / stride) * cap * entry_bytes(dim)


def whole_clip_bytes(store: Store, processed: int, clip_frames: int) -> float:
    """Descriptive only: a store written over `processed` kept frames (with or without entries), projected
    to the whole clip at the same bytes per processed kept frame."""
    if processed <= 0:
        return 0.0
    return store.nbytes() / processed * math.ceil(clip_frames / store.stride)


def check_contiguous(answer: Answer) -> None:
    """The evaluator's rule, enforced before scoring: one box per frame over one unbroken run."""
    f = answer.frames
    if len(f) != len(answer.boxes):
        raise ValueError("an answer's frames and boxes differ in number")
    if f and f != list(range(f[0], f[0] + len(f))):
        raise ValueError(f"an answer's frames are not one unbroken run: {f[:5]}...")


def frames_needed(last_query: dict[str, int], stride: int) -> int:
    """Kept frames a set of clips needs: frames 0, stride, ... before each clip's last query frame."""
    return sum(math.ceil(q / stride) for q in last_query.values())


def choose_plan(sec_per_frame: dict[int, float], last_query: dict[str, int], n_queries: int,
                sec_per_query: float, a4_sec_per_query: float | None, usd_per_hour: float, spent: float,
                limit: float = PROJECTED_LIMIT_USD, handling: float = HANDLING_USD) -> dict | None:
    """Section 11's decision, made once the development stores, answers and checks have run (so `spent`, the
    bill then, covers them). The projected total is `spent` + the test stores (kept frames x measured seconds
    per kept frame) + the test queries' encoding and lookup (queries x measured seconds) + A4 if kept
    (queries x its measured seconds) + `handling`, at the card's price. Tried in order, the first within
    `limit` is taken: stride 2, 3, 5 at the 32 x 32 grid, each with A4 and then without it; then stride 5 at
    the 24 x 24 grid without A4. Without a measured A4 time (None) the options with A4 are not open.
    None: stop and report."""
    usd = lambda sec: sec * usd_per_hour / 3600.0
    options = [(s_, 32, a4) for s_ in STRIDES for a4 in (True, False)] + [(STRIDES[-1], GRID_FALLBACK, False)]
    for stride, grid, a4 in options:
        if grid not in sec_per_frame or (a4 and a4_sec_per_query is None):
            continue
        total = (spent + usd(frames_needed(last_query, stride) * sec_per_frame[grid])
                 + usd(n_queries * (sec_per_query + (a4_sec_per_query if a4 else 0.0))) + handling)
        if total <= limit:
            return {"stride": stride, "grid": grid, "a4": a4, "projected_usd": total}
    return None


@dataclass
class Query:
    """One valid query set, with the fields the study reads (section 4); `truth` only at scoring."""
    qid: str                               # "<annotation_uid>_<query_set>"
    clip_uid: str
    video_uid: str
    q: int                                 # the query frame, 5 a second
    crop_frame: int
    crop_box: tuple[float, float, float, float]
    truth: list[tuple[int, list[float]]] = field(default_factory=list)


def queries_from_vq(vq: dict, clip_uids: set[str] | None = None, with_truth: bool = False) -> list[Query]:
    """The valid query sets of a vq_<split>.json, in file order; the response track only if asked."""
    out = []
    for v in vq["videos"]:
        for c in v["clips"]:
            if c.get("clip_uid") is None or (clip_uids is not None and c["clip_uid"] not in clip_uids):
                continue
            for a in c["annotations"]:
                for key, qs in a["query_sets"].items():
                    if not qs.get("is_valid"):
                        continue
                    vc = qs["visual_crop"]
                    truth = ([(int(r["frame_number"]), [r["x"], r["y"], r["x"] + r["width"], r["y"] + r["height"]])
                              for r in qs["response_track"]] if with_truth else [])
                    out.append(Query(f"{a['annotation_uid']}_{key}", c["clip_uid"], v["video_uid"],
                                     int(qs["query_frame"]), int(vc["frame_number"]),
                                     (vc["x"], vc["y"], vc["x"] + vc["width"], vc["y"] + vc["height"]), truth))
    return out


FIELD_TOLERANCE = 2   # parent frames at 30 a second: release v2_1's (annotations 1.0.5) 30 fps fields lag the
                      # mapping by one or two frames on about a sixth of its queries (the design's Ego4D log, 20 Nov)


def alignment_faults(vq: dict, clip_uids: set[str] | None = None, ratio: int = 6,
                     tol: int = FIELD_TOLERANCE) -> list[str]:
    """K0 on the annotation fields of query and crop frames only (no response track): each 30 fps
    video frame must equal the clip's first video frame plus `ratio` times its 5-a-second frame, within `tol`
    frames. The mapping itself is Ego4D's own (VQ2D/convert_videos_to_clips.py takes every `ratio`-th parent
    frame from video_start_frame); the 30 fps fields are a separately rounded copy, read only by this check."""
    bad = []
    for v in vq["videos"]:
        for c in v["clips"]:
            if c.get("clip_uid") is None or (clip_uids is not None and c["clip_uid"] not in clip_uids):
                continue
            start = c.get("video_start_frame")
            for a in c["annotations"]:
                for key, qs in a["query_sets"].items():
                    if not qs.get("is_valid"):
                        continue
                    pairs = [("query", qs["query_frame"], qs.get("query_video_frame")),
                             ("crop", qs["visual_crop"]["frame_number"], qs["visual_crop"].get("video_frame_number"))]
                    for name, f, vf in pairs:
                        if start is None or vf is None or abs(int(vf) - int(start) - ratio * int(f)) > tol:
                            bad.append(f"{c['clip_uid']} {a['annotation_uid']}_{key} {name}: {f} -> {vf} "
                                       f"(clip starts at video frame {start})")
    return bad


def truth_alignment_faults(vq: dict, clip_uids: set[str], ratio: int = 6, tol: int = FIELD_TOLERANCE) -> list[str]:
    """K0 at the reading: the response tracks' own 30 fps fields against the mapping, within `tol` frames as
    `alignment_faults`. Reported, never corrected."""
    bad = []
    for v in vq["videos"]:
        for c in v["clips"]:
            if c.get("clip_uid") not in clip_uids:
                continue
            for a in c["annotations"]:
                for key, qs in a["query_sets"].items():
                    if not qs.get("is_valid"):
                        continue
                    for r in qs["response_track"]:
                        vf = r.get("video_frame_number")
                        if vf is None or abs(int(vf) - int(c["video_start_frame"]) - ratio * int(r["frame_number"])) > tol:
                            bad.append(f"{c['clip_uid']} {a['annotation_uid']}_{key} {r['frame_number']} -> {vf}")
    return bad


def draw_clips(clip_uids: list[str], n: int, seed: int = SEED) -> list[str]:
    """A uniform random choice of n clips by seed, from the sorted list (the fallback test set, section 3)."""
    ids = sorted(set(clip_uids))
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(ids, size=min(n, len(ids)), replace=False).tolist())


# ======================================================================================================================
# The fallback benchmark, `--bench amb` (docs/route-store-seen.md, "Fallback data if Ego4D does not come"): AMB's
# template Q4, "Where did I take/leave [this object]?", on EPIC-KITCHENS-100. Everything above is the Ego4D path as
# frozen and is not changed by what follows; what follows reuses its store, `frame_scores`, `choose_tau`, the
# random arm and the bootstrap. A question's `q` is the video's end: each video's store is written once and every
# question of it answered from that store. Frames are addressed on the 5-a-second grid by `k` (the store's frame
# index); kept sample j is k = j * stride, at k / 5 seconds.
# ======================================================================================================================

from fractions import Fraction  # noqa: E402

GRID_RATE = 5                               # the study's grid: 5 samples a second
AMB_LADDER = ((2, 32), (3, 32), (5, 32), (5, 24), (10, 32), (10, 24))   # point 8: (stride, prompt grid), in order
AMB_CLAIM = 48.3                            # point 6: A1c's lower 95% bound must reach this (AMEGO-L's 38.3 + 10)
AMB_AMEGO = 38.3                            # AMEGO-L on all 1,266 questions (its Table 3); below it: stop
AMB_AMEGO_TEST_MAX = 100.0 * 485 / 1155     # the most AMEGO could score on the 1,155 test questions: 42.0
AMB_DEV_VIDEOS = 8                          # point 1: development videos, drawn by SEED
AMB_DEV_MIN_Q, AMB_DEV_MAX_S = 5, 900       # ... from videos with at least 5 Q4 questions and at most 15 minutes
EXT_RATES = (50, 60)                        # EPIC's frame numbering: its frames were extracted at 50 or 60 a second
EXT_TOLERANCE = 1.5                         # frames: an action's start_frame against its timestamp at that rate


def fps_of(x) -> Fraction:
    """A frame rate as an exact fraction: '60000/1001' as ffprobe gives it, or EPIC's decimal (59.9400599400599
    -> 60000/1001, 29.97002997002997 -> 30000/1001, 50.0 -> 50)."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, str) and "/" in x:
        return Fraction(x)
    return Fraction(str(x)).limit_denominator(1001)


def round_half_down(x) -> int:
    """The nearest whole number, halves rounded down (exact on fractions)."""
    return math.ceil(Fraction(x) - Fraction(1, 2))


def grid_native(k: int, fps) -> int:
    """Point 2: the native 0-based frame of grid index k (k / 5 seconds): round(t * fps), halves down."""
    return round_half_down(Fraction(int(k), GRID_RATE) * fps_of(fps))


def grid_end(n_frames: int, fps) -> int:
    """The first grid index whose native frame lies past the video's last frame: the video's `q`."""
    f = fps_of(fps)
    k = max(0, int(n_frames * GRID_RATE / f) - 2)
    while grid_native(k, f) < n_frames:
        k += 1
    while k > 0 and grid_native(k - 1, f) >= n_frames:
        k -= 1
    return k


def kept_grid(n_frames: int, fps, stride: int) -> list[int]:
    """The kept samples of a video of `n_frames` native frames: grid indices 0, stride, ... inside it."""
    return list(range(0, grid_end(n_frames, fps), stride))


def amb_native(n: int, fps, ext: int) -> int:
    """AMB's (EPIC's) 1-based frame number n, numbered at EPIC's extraction rate `ext` (60 for EPIC-55's videos,
    whatever their own rate, 50 for the extension's), to the native 0-based frame nearest its time (n - 1) / ext,
    halves down. Where `ext` equals the video's rate this is n - 1 exactly. Where it does not (59.94 or 29.97
    a second numbered at 60), EPIC's extractor repeated frames, and which native frame it showed at a repeat
    is within one native frame of this (at most 1/30 s)."""
    if n < 1:
        raise ValueError(f"AMB's frame numbers start at 1: {n}")
    return round_half_down(Fraction(int(n) - 1, int(ext)) * fps_of(fps))


def snap_to_grid(n: int, ext: int) -> tuple[int, float]:
    """R1's frame: EPIC's frame number n (at `ext` a second) to the nearest grid index, halves down, and the
    snap's displacement in seconds (at most 0.1)."""
    t = Fraction(int(n) - 1, int(ext))
    k = max(0, round_half_down(t * GRID_RATE))
    return k, float(abs(Fraction(k, GRID_RATE) - t))


def extraction_rate(actions: list[tuple[int, float]]) -> int | None:
    """EPIC's numbering rate for one video from its actions' (start_frame, start seconds): the rate of EXT_RATES
    whose frames agree with every timestamp within EXT_TOLERANCE frames (the closer if both), else None."""
    if not actions:
        return None
    err = {r: max(abs(f - t * r) for f, t in actions) for r in EXT_RATES}
    r = min(err, key=err.get)
    return r if err[r] <= EXT_TOLERANCE else None


def frac_box(box, size: tuple[int, int]) -> list[float]:
    """AMB's box, fractions [x0, y0, x1, y1] of the frame, in the pixels of an image of `size` (w, h)."""
    w, h = size
    return [float(box[0]) * w, float(box[1]) * h, float(box[2]) * w, float(box[3]) * h]


@dataclass
class Places:
    """One video's place vectors: each kept frame's DINO ViT-B/8 class token (unit length), whether or not the
    frame holds any entry (point 4)."""
    frame: np.ndarray                       # int32, grid index of each kept frame, ascending
    vec: np.ndarray                         # float16 (n, d), unit length

    def __post_init__(self):
        self.frame = np.asarray(self.frame, np.int32).reshape(-1)
        n = len(self.frame)
        self.vec = np.asarray(self.vec, np.float16).reshape(n, -1) if n else np.zeros((0, 1), np.float16)

    def nbytes(self) -> int:
        return self.frame.nbytes + self.vec.nbytes

    def between(self, a: int, b: int) -> np.ndarray:
        """The class tokens of the kept frames from grid index a to b inclusive."""
        return self.vec[(self.frame >= a) & (self.frame <= b)].astype(np.float32)


@dataclass
class AmbQuestion:
    """One Q4 question as the arms read it: the object's crops (EPIC frame number, fractional box), the five
    options {location id: [EPIC frame numbers]}, and whether it asks where the object was left (the last
    interaction) or taken (the first). The right answer is not here: it is read only when scoring."""
    qid: str
    video: str
    leave: bool
    noun: str
    crops: list[tuple[int, list[float]]]
    options: dict[str, list[int]]
    slot: dict[str, str] = field(default_factory=dict)      # location id -> the option's number in the file (1-5)


def amb_questions(q4: dict) -> list[AmbQuestion]:
    """AMB's Q4.json (columns of {row: value}) as questions, in row order, with no answers."""
    out = []
    for i in sorted(q4["id"], key=int):
        text = q4["question"][i]
        if text not in ("Where did I leave [VQ]?", "Where did I take [VQ]?"):
            raise ValueError(f"not a Q4 question: {text!r}")
        (noun, crops), = q4["question_image"][i].items()
        options, slot = {}, {}
        for number, loc in sorted(q4["answers"][i].items(), key=lambda kv: int(kv[0])):
            (lid, frames), = loc.items()
            options[lid] = [int(f) for f, _ in frames]
            slot[lid] = number
        if len(options) != 5:
            raise ValueError(f"{q4['id'][i]}: {len(options)} distinct places among its options, not 5")
        out.append(AmbQuestion(q4["id"][i], q4["video_id"][i], "leave" in text, noun,
                               [(int(f), [float(x) for x in b]) for f, b in crops], options, slot))
    return out


def amb_truth(q4: dict, only: set[str] | None = None) -> dict[str, str]:
    """The right answer of each question named in `only` (every question if None), as its location id: read
    only by the scoring stages, each for its own set's questions."""
    out = {}
    for i, qid in q4["id"].items():
        if only is not None and qid not in only:
            continue
        (lid, _), = q4["answers"][i][str(q4["correct"][i])].items()
        out[qid] = lid
    return out


def amb_split(questions: list[AmbQuestion], durations: dict[str, float]) -> tuple[list[str], list[str]]:
    """Point 1: development is 8 videos drawn by `random.Random(SEED).sample` over the sorted ids of the videos
    with at least 5 questions and at most 15 minutes; the test set is every other video."""
    import random
    n: dict[str, int] = {}
    for q in questions:
        n[q.video] = n.get(q.video, 0) + 1
    pool = sorted(v for v in n if n[v] >= AMB_DEV_MIN_Q and durations[v] <= AMB_DEV_MAX_S)
    dev = sorted(random.Random(SEED).sample(pool, AMB_DEV_VIDEOS))
    return dev, sorted(set(n) - set(dev))


def amb_lookup(store: Store, qvec: np.ndarray, q: int, take: bool, tau: float = TAU, rho: float = RHO) -> Answer:
    """Point 4: for "leave" the latest kept frame scoring `tau` or more, for "take" the earliest; either falls back
    to the best-scoring kept frame (the latest on ties for "leave", the earliest for "take"); the run around it as
    in section 6, step 4. The answer carries `fstar` and the run's first and last kept frames, no boxes."""
    grid, scores, _, read_after = frame_scores(store, qvec, q)
    if not np.isfinite(scores).any():
        return Answer([], np.zeros((0, 4), np.float32), 0.0, read_after_q=read_after)
    confident = np.flatnonzero(scores >= tau)
    if len(confident):
        i = int(confident[0] if take else confident[-1])
    else:
        i = int(np.argmax(scores)) if take else int(len(scores) - 1 - np.argmax(scores[::-1]))
    s = float(scores[i])
    floor = rho * s if s > 0 else np.inf
    a = b = i
    while a - 1 >= 0 and scores[a - 1] >= floor:
        a -= 1
    while b + 1 < len(scores) and scores[b + 1] >= floor:
        b += 1
    return Answer([], np.zeros((0, 4), np.float32), s, int(grid[i]), (int(grid[a]), int(grid[b])), read_after,
                  bool(len(confident)))


def tie_break(tied: list[str], qid: str) -> str:
    """One of several equally scored location ids, by a choice seeded by the question's id over the sorted ids,
    so that the order the options are listed in never matters."""
    tied = sorted(tied)
    return tied[0] if len(tied) == 1 else tied[int(np.random.default_rng(query_seed(qid, "tie")).integers(len(tied)))]


def random_option(options, qid: str) -> str:
    """K3: the answer with nothing to go on, a seeded choice among the location ids."""
    return tie_break(list(options), qid)


def option_scores(seen: np.ndarray, options: dict[str, np.ndarray]) -> dict[str, float]:
    """Each option's score: the highest cosine between any of its frames' vectors and any row of `seen`."""
    seen = np.asarray(seen, np.float32)
    s = unit(seen.reshape(-1, seen.shape[-1]))
    return {lid: float((unit(np.asarray(v, np.float32).reshape(-1, s.shape[1])) @ s.T).max())
            for lid, v in options.items()}


def choose_option(seen, options: dict[str, np.ndarray], qid: str) -> str:
    """The place chooser (point 4): the option scoring highest against `seen`, ties broken by `tie_break`; with
    nothing seen, the seeded random option."""
    if seen is None or not len(seen):
        return random_option(options, qid)
    sc = option_scores(seen, options)
    best = max(sc.values())
    return tie_break([lid for lid, v in sc.items() if v == best], qid)


def place_answer(answer: Answer, places: Places, options: dict[str, np.ndarray], qid: str) -> str:
    """An arm's place: the chooser over the class tokens of every kept frame of the answer's run (a single kept
    frame for A3); an answer with no run (an empty store) takes the seeded random option."""
    if answer.run is None:
        return random_option(options, qid)
    return choose_option(places.between(*answer.run), options, qid)


def mean_query(vecs: np.ndarray) -> np.ndarray:
    """Point 3: a question's one query vector, the normalised mean of its 1-3 crops' (unit) vectors."""
    return unit(unit(np.asarray(vecs, np.float32)).mean(0))


def nearest_in_time(q: AmbQuestion) -> str:
    """C2, the timing shortcut (a diagnostic of the benchmark): the option one of whose frames lies nearest in
    frame number to one of the crops' frames; ties by `tie_break`."""
    d = {lid: min(abs(a - b) for a, _ in q.crops for b in fs) for lid, fs in q.options.items()}
    best = min(d.values())
    return tie_break([lid for lid, v in d.items() if v == best], q.qid)


def r1_frame(q: AmbQuestion, actions: list[dict]) -> int | None:
    """R1's moment, EPIC's 0-based action frame index (its README: "All frame indices are 0 indexed"; the plan
    adds one to read it as AMB's 1-based numbers are read): the end of the last ("leave") or the start of the first ("take") of
    the video's EPIC-100 actions whose noun is the question's object -- the main noun, else any of the
    action's nouns; None if no action names it. `actions` are the video's rows with `noun`, `all_nouns` (a
    list), `start_frame` and `stop_frame`."""
    main = [a for a in actions if a["noun"] == q.noun]
    rows = main or [a for a in actions if q.noun in a["all_nouns"]]
    if not rows:
        return None
    return int(max(a["stop_frame"] for a in rows)) if q.leave else int(min(a["start_frame"] for a in rows))


def snap_down(k: int, stride: int, end: int) -> int:
    """A grid index snapped to the nearest kept frame of a store of `stride` (halves down), inside [0, end)."""
    j = round_half_down(Fraction(int(k), int(stride))) * stride
    return int(min(max(0, j), (end - 1) // stride * stride))


def amb_perfect_store(kept: list[int], qvec: np.ndarray, stride: int = 1, box=(0.0, 0.0, 1.0, 1.0)) -> Store:
    """K2 on development (a diagnostic): entries carrying the query's own vector only on the kept frames `kept`
    (those nearest the right option's frames)."""
    ks = sorted({int(k) for k in kept})
    if not ks:
        return Store.empty(stride, len(np.asarray(qvec).reshape(-1)))
    return Store(np.array(ks), np.array([box] * len(ks), np.float32),
                 np.repeat(unit(qvec).reshape(1, -1), len(ks), 0), stride=stride)


def amb_memory_bound(n_kept: int, dim: int = 768, cap: int = MAX_ENTRIES) -> int:
    """Point 6's memory bound for one video: its kept frames times (the cap's entries + one class token and its
    frame index)."""
    return n_kept * (cap * entry_bytes(dim) + 2 * dim + 4)


def amb_verdict(mean: float, lo: float, diff_lo: float) -> str:
    """Point 6: 'claim' when A1c's lower bound reaches 48.3 and the lower bound of its paired difference from
    its own C1 is above zero; 'stop' when its point estimate is below AMEGO-L's 38.3; else 'between'."""
    if lo >= AMB_CLAIM and diff_lo > 0:
        return "claim"
    return "stop" if mean < AMB_AMEGO else "between"


AMB_AHEAD = 4                 # videos on the pod's disk at once: a folder holds its place from its fetch's start to its deletion


def amb_hours(videos: list[dict], stride: int, sec_per_kept: float, decode_fps: float, sec_per_question: float,
              bytes_per_sec: float, ahead: int = AMB_AHEAD) -> dict:
    """One rung's hours on the card for `videos` (in the order the pod takes them), each {"frames": native
    frames, "fps": its rate, "bytes": its file, "questions": n}. A video's one decoding pass gives both its kept
    frames and its questions' frames, so its work is the longer of its kept frames at `sec_per_kept` and decoding
    its every native frame at `decode_fps`, then its questions at `sec_per_question` each. The schedule is the
    pod's: videos fetched one at a time in order at `bytes_per_sec`, a fetch starting only when fewer than
    `ahead` videos are on the disk (a video leaves it when its work is done), each video's work starting once it
    is fetched and the one before is done. From an empty disk: videos fetched before the decision only shorten
    it, so for them this is an upper bound."""
    fetch_end: list[float] = []
    done: list[float] = []
    work_total = fetch_total = 0.0
    for i, v in enumerate(videos):
        work = (max(len(kept_grid(v["frames"], v["fps"], stride)) * sec_per_kept, v["frames"] / decode_fps)
                + v["questions"] * sec_per_question)
        fetch = v["bytes"] / bytes_per_sec
        start = max(fetch_end[-1] if fetch_end else 0.0, done[i - ahead] if i >= ahead else 0.0)
        fetch_end.append(start + fetch)
        done.append(max(fetch_end[-1], done[-1] if done else 0.0) + work)
        work_total, fetch_total = work_total + work, fetch_total + fetch
    return {"work_hours": work_total / 3600.0, "fetch_hours": fetch_total / 3600.0,
            "card_hours": (done[-1] if done else 0.0) / 3600.0}


def amb_choose_plan(sec_per_kept: dict[int, float], videos: list[dict], sec_per_question: float,
                    decode_fps: float, bytes_per_sec: float | None, usd_per_hour: float, spent: float,
                    disk_usd_per_hour: float = 0.0, limit: float = PROJECTED_LIMIT_USD,
                    handling: float = HANDLING_USD) -> dict | None:
    """Point 8's decision, made once the development stores, answers and checks have run: for each rung of
    AMB_LADDER in order, the test videos' card hours by `amb_hours` from the measured seconds per kept frame,
    decoding rate, seconds a question and fetch rate (no rate measured: refused, None); the projected total is
    `spent` + those hours at the card's and the disk's price + `handling`, and the first rung within `limit` is
    taken, else None (stop and report)."""
    if not bytes_per_sec or bytes_per_sec <= 0 or not decode_fps or decode_fps <= 0:
        return None
    for stride, grid in AMB_LADDER:
        if grid not in sec_per_kept:
            continue
        h = amb_hours(videos, stride, sec_per_kept[grid], decode_fps, sec_per_question, bytes_per_sec)
        total = spent + h["card_hours"] * (usd_per_hour + disk_usd_per_hour) + handling
        if total <= limit:
            return {"stride": stride, "grid": grid, "projected_usd": total, **h}
    return None
