"""The store of the memory of views (docs/memory-of-views.md, sections 2 and 3): the regions the camera saw on
each kept frame, each with a box, a descriptor vector, a score and a mask, and the kept frame's own picture (the
remembered view the comparison needs). It is written one kept frame at a time and never tracks: an entry is a
region on a frame, nothing links entries across frames.

**Lookups** score entries by the cosine of their vector with a query photo's vector and are threshold-free:
`best` returns the kept frame whose best candidate scores highest (the latest on ties) and that candidate (the
later entry on ties). What restricts the candidates is the caller's: `window_candidates` (kept frames inside a
supplied search window), `at_place` (regions on the line of sight of a remembered place), and `seen_elsewhere`
(study W's rule for a later sighting away from the place). They are pure functions of arrays, ported from the
studies (experiments/store_coverage.py `best_entry`; experiments/study_j2.py `choose`; experiments/study_w.py
`project_frames`, `at_place`, `place_lookup`, `seen_elsewhere`) and held to them by tests/test_views_golden.py.

**Masks** are kept zlib-packed, one per entry that has one. Where they came from is the store's `mask_source`:
"writer" (the proposer's own mask for every region) or "regenerated" (a study segmented the kept frame again and
matched the stored box; an entry it could not match is listed in `unmatched` and has no mask).

**Memory** is reported by component (`nbytes`): the kept frames' JPEGs, the vectors, the boxes and scores, the
masks, the whole-view vectors.

**Frames-only mode** (step S7, docs/s7-relocalisation.md section 3): a kept frame may be written with no regions and
one added field, its **whole-view vector** (the store's own encoder on the whole frame, `descriptor.D3.describe_view`:
unit length, half precision), under the same frame identity and retention as every other field. The store indexes
things; finding a place needs a vector of the whole view, and `find_view` is that lookup: the K kept frames whose
whole-view vectors score highest against a query's, by cosine, ties to the earlier frame. A store written this way
says so in `meta["mode"]`; a lookup never reads a kept frame without a whole-view vector silently (`find_view`
refuses a store where some kept frame lacks one).
"""
from __future__ import annotations

import json
import os
import zlib
from pathlib import Path

import numpy as np

NOT_FOUND = -1
Z_MIN = 0.10          # metres in front of the camera for a frame to hold candidates at a place
ELSE_FACTOR = 2.0     # "clearly away" from the place: not a candidate at this many margins


def unit(v) -> np.ndarray:
    v = np.asarray(v, np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.0)


# -- lookups (pure) ------------------------------------------------------------------------------------------------

def best(frames: np.ndarray, sims: np.ndarray, cand: np.ndarray | None = None) -> int:
    """The threshold-free lookup: the kept frame whose best region scores highest (the latest on ties), and that
    frame's best region (the later on ties). A position in `frames`; with `cand`, only candidates are scored
    unless there are none. NOT_FOUND for no entry."""
    if not len(frames):
        return NOT_FOUND
    pos = np.arange(len(frames))
    if cand is not None and cand.any():
        pos = pos[cand]
    f, s = frames[pos], sims[pos]
    top = s.max()
    fbest = f[s == top].max()
    at = pos[(f == fbest) & (s == top)]
    return int(at[-1])


def window_candidates(frames: np.ndarray, window, t: int) -> np.ndarray:
    """Positions of the entries on kept frames inside the window (both ends included) and before t."""
    if window is None:
        return np.zeros(0, np.int64)
    a, b = window
    return np.flatnonzero((frames >= a) & (frames <= b) & (frames < t))


def project(X, c2w: np.ndarray, K: np.ndarray) -> tuple[float, float, float]:
    """A world point's pixel (u, v) in a pinhole frame, in the boxes' units (pixel edges: pixel u spans [u, u + 1],
    its centre u + 0.5), and its depth z along the optical axis; u and v are NaN at or behind the camera."""
    c2w = np.asarray(c2w, float)
    p = c2w[:3, :3].T @ (np.asarray(X, float) - c2w[:3, 3])
    if p[2] <= 1e-6:
        return float("nan"), float("nan"), float(p[2])
    return float(K[0, 0] * p[0] / p[2] + K[0, 2]), float(K[1, 1] * p[1] / p[2] + K[1, 2]), float(p[2])


def project_frames(X, c2w: np.ndarray, K: np.ndarray) -> np.ndarray:
    """X's pixel and depth in each pose of c2w (n, 4, 4): (n, 3) of u, v, z, with u and v NaN where z <= Z_MIN."""
    out = np.full((len(c2w), 3), np.nan)
    for n, c in enumerate(c2w):
        u, v, z = project(X, c, K)
        out[n] = (u, v, z) if z > Z_MIN else (np.nan, np.nan, z)
    return out


def at_place(boxes: np.ndarray, uvz: np.ndarray, r: float, focal: float) -> np.ndarray:
    """Whether each box, widened by focal r / z pixels on each side, contains its frame's projection of the place
    (`uvz` per box, from `project_frames`); False where the place is not in front of the camera."""
    u, v, z = uvz[:, 0], uvz[:, 1], uvz[:, 2]
    ok = np.isfinite(u) & np.isfinite(v) & (z > Z_MIN)
    m = np.where(ok, focal * r / np.where(ok, z, 1.0), 0.0)
    return ok & (boxes[:, 0] - m <= u) & (u <= boxes[:, 2] + m) & (boxes[:, 1] - m <= v) & (v <= boxes[:, 3] + m)


def place_lookup(frames: np.ndarray, sims: np.ndarray, cand: np.ndarray) -> int:
    """`best` among the candidates only; NOT_FOUND when no entry is a candidate (no fallback to the unrestricted
    best: that would be a lookup anywhere)."""
    if not len(frames) or not cand.any():
        return NOT_FOUND
    return best(frames, sims, cand)


def top_views(frames: np.ndarray, sims: np.ndarray, k: int) -> np.ndarray:
    """Positions of the k best-scoring kept frames, best first, ties to the earlier frame (pure)."""
    o = np.lexsort((np.asarray(frames, np.int64), -np.asarray(sims, np.float64)))
    return o[:int(k)]


def seen_elsewhere(frames: np.ndarray, sims: np.ndarray, far: np.ndarray, near: np.ndarray, start: int, sp: float,
                   t: int) -> int:
    """Study W's seen-elsewhere rule: the memory's latest sighting at least as good as its place view (score >=
    sp), after `start` (the later of the sighting the question refers to and the place view's frame) and before t,
    is clearly away from the place (`far`), not at it (`near`). On that latest frame the best such region decides
    (the later on ties); a later sighting at the place cancels an earlier one elsewhere. The deciding region's
    position when it is elsewhere, else NOT_FOUND."""
    g = (far | near) & (frames > start) & (frames < t) & (sims >= sp)
    if not g.any():
        return NOT_FOUND
    last = g & (frames == frames[g].max())
    e = best(frames, sims, last)
    return e if bool(far[e]) and not bool(near[e]) else NOT_FOUND


# -- the store -----------------------------------------------------------------------------------------------------

def pack_mask(mask: np.ndarray) -> bytes:
    return zlib.compress(np.packbits(np.asarray(mask, bool).reshape(-1)).tobytes(), 6)


def unpack_mask(blob: bytes, shape: tuple) -> np.ndarray:
    n = int(shape[0]) * int(shape[1])
    return np.unpackbits(np.frombuffer(zlib.decompress(blob), np.uint8))[:n].reshape(shape).astype(bool)


class Store:
    """One video's entries in write order, and its kept frames."""

    def __init__(self, dim: int = 768, size: tuple = (512, 512), meta: dict | None = None):
        self.dim, self.size = int(dim), (int(size[0]), int(size[1]))        # size: (width, height)
        self._frame, self._box, self._vec, self._score = [], [], [], []
        self.frame = np.zeros(0, np.int32)
        self.box = np.zeros((0, 4), np.float32)
        self.vec = np.zeros((0, self.dim), np.float16)
        self.score = np.zeros(0, np.float16)
        self.has_vec = np.zeros(0, bool)
        self.masks: dict = {}                 # entry -> packed mask
        self.unmatched: set = set()           # entries a regeneration could not match (no mask)
        self.jpeg: dict = {}                  # kept frame -> its JPEG bytes
        self.view_vec: dict = {}              # kept frame -> its whole-view vector (frames-only mode), float16
        self.meta = dict(meta or {})          # origin, mask source, kept-frame rate, the parts' identities

    def __len__(self) -> int:
        return len(self.frame)

    # across a break (docs/break-test.md)
    @property
    def visit_frames(self) -> int | None:
        """The camera frames the stored visit spans, when the store declares the visit closed (`meta
        ["visit_frames"]`, written by an adapter whose questions come from a later visit); None on continuous video."""
        n = self.meta.get("visit_frames")
        return None if n is None else int(n)

    def after_break(self, index: int) -> int:
        """A later visit's frame `index` (its own numbering, from 0) on this store's clock: after every stored
        frame, so that the whole stored visit is before the question."""
        if self.visit_frames is None:
            raise ValueError("this store declares no closed visit (meta 'visit_frames'): a question is numbered on "
                             "the store's own clock")
        return self.visit_frames + int(index)

    def check_question(self, index: int) -> None:
        """Refuses a question numbered inside a closed visit: across a break its frame comes after the stored
        frames (`after_break`), or the lookups, which read only frames before the question, cut the store."""
        n = self.visit_frames
        if n is not None and int(index) < n:
            raise ValueError(f"the store holds a closed visit of {n} frames: a question after the break is numbered "
                             f"after them (Store.after_break), not {int(index)}")

    # writing
    def write(self, frame_index: int, jpeg: bytes, boxes, vectors, scores, masks=None, view_vec=None) -> np.ndarray:
        """One kept frame: its picture and its regions (boxes in frame pixels, unit vectors, scores, and each
        region's mask when the proposer gives one), and, in frames-only mode, its whole-view vector (no regions
        then). Frames are written in order. Returns the new entries."""
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        n, n0 = len(boxes), len(self)
        if n0 and int(frame_index) <= int(self.frame[-1]):
            raise ValueError("kept frames are written in order, each once")
        if self.jpeg and int(frame_index) <= max(self.jpeg):
            raise ValueError("kept frames are written in order, each once")
        vectors = np.asarray(vectors, np.float16).reshape(n, self.dim)
        if view_vec is not None:
            self.view_vec[int(frame_index)] = unit(np.asarray(view_vec, np.float32).reshape(self.dim)).astype(np.float16)
        self.jpeg[int(frame_index)] = bytes(jpeg)
        self.frame = np.concatenate([self.frame, np.full(n, int(frame_index), np.int32)])
        self.box = np.concatenate([self.box, boxes])
        self.vec = np.concatenate([self.vec, vectors])
        self.score = np.concatenate([self.score, np.asarray(scores, np.float16).reshape(n)])
        self.has_vec = np.concatenate([self.has_vec, np.ones(n, bool)])
        if masks is not None:
            for i in range(n):
                self.masks[n0 + i] = pack_mask(masks[i])
        return np.arange(n0, n0 + n)

    # reading
    def mask(self, entry: int) -> np.ndarray | None:
        b = self.masks.get(int(entry))
        return None if b is None else unpack_mask(b, (self.size[1], self.size[0]))

    def sims(self, idx: np.ndarray, qvec) -> np.ndarray:
        """The cosines of the entries `idx` with a query vector. An entry with no vector is refused: a lookup
        never silently skips part of the memory."""
        idx = np.asarray(idx, np.int64)
        if len(idx) and not self.has_vec[idx].all():
            raise ValueError(f"{int((~self.has_vec[idx]).sum())} entries the lookup reads have no vector")
        return self.vec[idx].astype(np.float32) @ unit(qvec).reshape(-1)

    def view(self, entry: int, sim: float) -> dict:
        return {"entry": int(entry), "frame": int(self.frame[entry]), "box": [float(x) for x in self.box[entry]],
                "score": float(sim)}

    def find_view(self, qvec, k: int = 5) -> list[dict]:
        """Frames-only mode's lookup: the k kept frames whose whole-view vectors score highest against the query's
        whole-view vector (cosine), best first, ties to the earlier frame; each {rank, frame, score}. Refused when a
        kept frame has no whole-view vector: the lookup never skips part of the memory silently."""
        missing = sorted(set(self.jpeg) - set(self.view_vec))
        if missing:
            raise ValueError(f"{len(missing)} kept frames have no whole-view vector")
        frames = np.array(sorted(self.view_vec), np.int64)
        if not len(frames):
            return []
        V = np.stack([self.view_vec[int(f)] for f in frames]).astype(np.float32)
        sims = V @ unit(qvec).reshape(-1)
        return [{"rank": r, "frame": int(frames[i]), "score": float(sims[i])}
                for r, i in enumerate(top_views(frames, sims, k))]

    def nbytes(self) -> dict:
        out = {"frames_jpeg": sum(len(b) for b in self.jpeg.values()), "vectors": int(self.vec.nbytes),
               "boxes_scores": int(self.box.nbytes + self.score.nbytes + self.frame.nbytes),
               "masks": sum(len(b) for b in self.masks.values())}
        if self.view_vec:
            out["view_vectors"] = sum(int(v.nbytes) for v in self.view_vec.values())
        return out | {"total": sum(out.values())}

    # disk
    def save(self, path: Path) -> None:
        """Written whole under a temporary name beside it, then moved into place, so that a file under the final
        name is always complete (a stage that resumes by the stores that exist never meets a partial one)."""
        path = Path(path)
        if path.suffix != ".npz":
            path = path.with_name(path.name + ".npz")             # np.savez's own naming
        me = np.array(sorted(self.masks), np.int64)
        mb = [self.masks[int(e)] for e in me]
        jf = np.array(sorted(self.jpeg), np.int64)
        jb = [self.jpeg[int(f)] for f in jf]
        off = lambda xs: np.concatenate([[0], np.cumsum([len(x) for x in xs])]).astype(np.int64)   # noqa: E731
        cat = lambda xs: np.frombuffer(b"".join(xs), np.uint8)                                        # noqa: E731
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        extra = {}
        if self.view_vec:
            vf = np.array(sorted(self.view_vec), np.int64)
            extra = {"view_frame": vf, "view_vec": np.stack([self.view_vec[int(f)] for f in vf]).astype(np.float16)}
        tmp = path.with_name(path.stem + ".part.npz")
        np.savez(tmp, frame=self.frame, box=self.box, vec=self.vec, score=self.score, has_vec=self.has_vec,
                 mask_entry=me, mask_off=off(mb), mask_bytes=cat(mb), unmatched=np.array(sorted(self.unmatched), np.int64),
                 jpeg_frame=jf, jpeg_off=off(jb), jpeg_bytes=cat(jb), size=np.array(self.size, np.int64),
                 meta=np.array(json.dumps(self.meta)), **extra)
        os.replace(tmp, path)

    @staticmethod
    def load(path: Path) -> "Store":
        z = np.load(path)
        st = Store(int(z["vec"].shape[1]), tuple(int(x) for x in z["size"]), json.loads(str(z["meta"])))
        st.frame, st.box, st.vec, st.score, st.has_vec = z["frame"], z["box"], z["vec"], z["score"], z["has_vec"]
        mo, mb = z["mask_off"], z["mask_bytes"]
        st.masks = {int(e): mb[mo[i]:mo[i + 1]].tobytes() for i, e in enumerate(z["mask_entry"])}
        st.unmatched = {int(e) for e in z["unmatched"]}
        jo, jb = z["jpeg_off"], z["jpeg_bytes"]
        st.jpeg = {int(f): jb[jo[i]:jo[i + 1]].tobytes() for i, f in enumerate(z["jpeg_frame"])}
        if "view_frame" in z.files:
            st.view_vec = {int(f): np.asarray(v, np.float16) for f, v in zip(z["view_frame"], z["view_vec"])}
        return st

    @staticmethod
    def imported(frame, box, score, vec, has_vec, jpeg: dict, size: tuple, meta: dict) -> "Store":
        """A store a study wrote, brought in whole: its entries' frames, boxes and scores, the vectors that exist
        for them, and the kept frames. Declared as imported in `meta`."""
        st = Store(int(np.asarray(vec).shape[1]), size, meta)
        st.frame, st.box = np.asarray(frame, np.int32), np.asarray(box, np.float32).reshape(-1, 4)
        st.vec, st.score = np.asarray(vec, np.float16), np.asarray(score, np.float16)
        st.has_vec, st.jpeg = np.asarray(has_vec, bool), {int(f): bytes(b) for f, b in jpeg.items()}
        return st
