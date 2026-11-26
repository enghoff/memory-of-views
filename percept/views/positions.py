"""Step S3: the lookup without the dataset's camera positions (docs/own-positions.md, sections 2, 4 and 6).

The lookup never needs a map of the whole video: it carries one point, the remembered place, from the sighting's
frame into a candidate stored frame, so it needs only **the pose of one frame relative to another**. `Relative` is
that pose (frame b's camera in frame a's camera coordinates, OpenCV axes), and a positions source gives it:

  - `DatasetPositions`: the dataset's poses (help c), today's behaviour, declared;
  - `PairPositions`: the two-view model's own pose from one pass on the two frames, given the intrinsics and no
    positions (candidate b), cached by frame pair; the same pass's depth of the first frame comes with it, so that a
    place lifted from it and the pose are at one scale, and the share-a-view statistic of the gate;
  - `SavedPositions`: poses and places a pass made earlier, for replay and tests.

The lookups here sit behind the same `find` interface as `system.PlaceLookup`, which stays the default:

  - `RecentLookup` (a2): the best-scoring region on kept frames in the `tau_s` seconds ending at the sighting's frame.
    No positions; it rests on the supplied sighting's time.
  - `SightingRegionLookup` (a3): on the kept frame nearest at or before the sighting (at most 0.4 s earlier), the
    stored region whose box overlaps the box of the sighting's outline most, at an intersection over union of at
    least 0.5. No search and no positions.
  - `WalkLookup` (b, and T_k with the dataset's positions): the regions before the test frame in the descriptor's
    order; at each new kept frame its pose relative to the sighting's, the place carried into it and study W's test
    (the box widened by focal x r / depth holds the place's projection); the first region that passes is returned, at
    most `cap` kept frames visited. Uncapped, in rank order, with the dataset's positions and the same place, it
    returns study W's place search's entry (checked by tests/test_views_positions.py and, on all rows, by
    experiments/own_positions_reading.py's parity check).

Each lookup's `declared` names its positions (none, the dataset's, or which model estimated them) for the answer's
manifest, and `WalkLookup.last` logs the frames a query walked, the poses and places it used and why it stopped.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from percept.views import rule as RL
from percept.views import store as ST
from percept.views.inputs import Frame, Help, Query
from percept.views.system import Found, _jpeg_rgb

NEAR_S = 40.0          # a2's window and the near-first walk's first tier: seconds ending at the sighting
A3_IOU = 0.5           # a3: the stored box against the outline's box (the scoring's own bar for "boxes the thing")
A3_MAX_S = 0.4         # a3: the kept frame at most this long before the sighting
GATE_GRID = 32         # the share-a-view gate: a lattice of GATE_GRID x GATE_GRID of the first frame's pixels
GATE_TOL = 0.10        # ... agreeing with the second frame's own depth within this share
ORDERS = ("rank", "near-first")
LIFTS = ("one-view", "pass")


def box_of(mask) -> tuple | None:
    """A mask's box in pixel edges (x1, y1, x2, y2); None for an empty mask."""
    if mask is None:
        return None
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def relative_of(c2w_a, c2w_b) -> np.ndarray:
    """Frame b's camera in frame a's camera coordinates, from two camera-to-world poses."""
    return np.linalg.inv(np.asarray(c2w_a, float)) @ np.asarray(c2w_b, float)


def shared_view(depth_a, depth_b, T, K, size: tuple, grid: int = GATE_GRID, tol: float = GATE_TOL,
                K_b=None, size_b: tuple | None = None) -> float:
    """The gate's statistic (section 2): of a grid x grid lattice of frame a's pixels with depth, the share that,
    carried into frame b by T (b's camera in a's coordinates), land inside b's picture in front of it and agree with
    b's own depth there within `tol`. 0 when a has no depth on the lattice. `K` and `size` are frame a's; frame b's
    are `K_b` and `size_b` when it has its own (step S7: two recordings), else the same."""
    w, h = int(size[0]), int(size[1])
    K = np.asarray(K, float)
    Kb = K if K_b is None else np.asarray(K_b, float)
    wb, hb = (w, h) if size_b is None else (int(size_b[0]), int(size_b[1]))
    U, V = np.meshgrid((np.arange(grid) + 0.5) * w / grid, (np.arange(grid) + 0.5) * h / grid)
    z = np.asarray(depth_a, np.float32)[V.astype(int), U.astype(int)].astype(float)
    ok = np.isfinite(z) & (z > 0)
    if not ok.any():
        return 0.0
    p = np.stack([(U[ok] - K[0, 2]) / K[0, 0] * z[ok], (V[ok] - K[1, 2]) / K[1, 1] * z[ok], z[ok]])
    T = np.asarray(T, float)
    q = T[:3, :3].T @ (p - T[:3, 3:4])
    zb = q[2]
    front = zb > ST.Z_MIN
    ub = np.where(front, Kb[0, 0] * q[0] / np.where(front, zb, 1.0) + Kb[0, 2], -1.0)
    vb = np.where(front, Kb[1, 1] * q[1] / np.where(front, zb, 1.0) + Kb[1, 2], -1.0)
    inside = front & (ub >= 0) & (ub < wb) & (vb >= 0) & (vb < hb)
    db = np.full(len(zb), np.nan)
    db[inside] = np.asarray(depth_b, np.float32)[vb[inside].astype(int), ub[inside].astype(int)]
    with np.errstate(invalid="ignore"):
        agree = inside & np.isfinite(db) & (db > 0) & (np.abs(zb - db) <= tol * db)
    return float(agree.sum() / ok.sum())


def lift_in_camera(outline, depth, K) -> np.ndarray | None:
    """The remembered place lifted from an outline and a depth map in that view's own camera coordinates (the lift
    study W uses, `rule.lift`, with the view as the frame of reference); None when it cannot be lifted."""
    if outline is None or depth is None:
        return None
    got = RL.lift(outline, np.asarray(depth, np.float32), np.asarray(K, float), np.eye(4))
    return None if got is None else np.asarray(got[0], float)


# -- positions sources ---------------------------------------------------------------------------------------------

@dataclass
class Relative:
    T: np.ndarray                         # 4 x 4: frame b's camera in frame a's camera coordinates
    depth_a: np.ndarray | None = None     # frame a's depth from the same pass, at the pass's scale (pair source)
    place: np.ndarray | None = None       # a place already lifted with that depth (a saved source)
    shared: float | None = None           # the share-a-view statistic, where the source computes it
    info: dict = field(default_factory=dict)


class DatasetPositions:
    """The dataset's camera poses (help c) as relative poses."""
    name = "dataset"
    needs_pixels = False

    def __init__(self, poses):
        self.poses = poses
        self.declared = {"source": "the dataset's", "from": getattr(poses, "source", "")}

    def relative(self, a: Frame, b: Frame, camera) -> Relative:
        return Relative(relative_of(self.poses.at(int(a.index)), self.poses.at(int(b.index))))


class PairPositions:
    """The two-view model's own relative pose, one pass per frame pair with the intrinsics and no positions, cached by
    the pair's frame numbers until `forget`. `seconds` lists each pass's time."""
    name = "pair"
    needs_pixels = True

    def __init__(self, twoview, grid: int = GATE_GRID, tol: float = GATE_TOL):
        if getattr(twoview, "needs_poses", True):
            raise ValueError(f"{getattr(twoview, 'name', twoview)} estimates no camera: it cannot supply positions")
        self.twoview, self.grid, self.tol = twoview, int(grid), float(tol)
        self.declared = {"source": "estimated on demand", "model": getattr(twoview, "name", ""),
                         "ident": getattr(twoview, "ident", None), "given": "the intrinsics, no positions"}
        self.forget()

    def forget(self) -> None:
        self._memo, self.seconds = {}, []

    def relative(self, a: Frame, b: Frame, camera, camera_a=None) -> Relative:
        """Frame b's camera in frame a's coordinates. `camera` is b's; `camera_a`, where given, is a's own (two
        recordings: step S7), passed to the pair as the remembered view's camera."""
        key = (int(a.index), int(b.index))
        if key not in self._memo:
            t0 = time.perf_counter()
            if camera_a is None:
                rec = self.twoview.reconstruct(a, b, camera, None)
            else:
                rec = self.twoview.reconstruct(a, b, camera, None, camera_remembered=camera_a)
            dt = time.perf_counter() - t0
            if rec.priors_used.get("poses"):
                raise RuntimeError("the pair was given positions where it must estimate them")
            T = relative_of(rec.c2w[0], rec.c2w[1])
            d0, d1 = rec.depth
            shared = None if d0 is None or d1 is None else shared_view(d0, d1, T, rec.K[0], rec.size, self.grid, self.tol,
                                                                       K_b=rec.K[1])
            self.seconds.append(dt)
            self._memo[key] = Relative(T, None if d0 is None else np.asarray(d0, np.float32), None, shared,
                                       {"seconds": dt, "metric_factor": rec.ident.get("metric_factor"),
                                        "invalid": rec.invalid})
        return self._memo[key]


class SavedPositions:
    """Relative poses (and, optionally, places lifted in the same pass and the gate's statistic) made earlier, by the
    candidate frame's number, from one sighting frame."""
    needs_pixels = False

    def __init__(self, T: dict, place: dict | None = None, shared: dict | None = None, name: str = "saved",
                 declared: dict | None = None):
        self.name, self._T, self._place, self._shared = name, T, place or {}, shared or {}
        self.declared = dict(declared or {"source": "saved"})

    def relative(self, a: Frame, b: Frame, camera) -> Relative:
        f = int(b.index)
        if f not in self._T:
            raise KeyError(f"no saved pose for frame {f}")
        return Relative(np.asarray(self._T[f], float), None, self._place.get(f), self._shared.get(f))


# -- lookups without the dataset's positions ---------------------------------------------------------------------------

class RecentLookup:
    """a2: the threshold-free best region on kept frames in the `tau_s` seconds ending at the supplied sighting's frame
    (and before the test frame). Needs help (b), for its time only."""
    name = "recent"

    def __init__(self, tau_s: float = NEAR_S, fps: float = 30.0):
        self.tau_s, self.fps = float(tau_s), float(fps)
        self.declared = {"lookup": f"recent: the best-scoring region in the {self.tau_s:g} s ending at the supplied "
                                   "sighting, threshold-free", "positions": "none"}

    def find(self, store: ST.Store, qvec, query: Query, help: Help, cal=None) -> Found:
        sighting = help.need("sighting", "the recent lookup")
        if sighting is None:
            return Found("no sighting")
        L, t = int(sighting.frame.index), int(query.frame.index)
        frame = store.frame.astype(np.int64)
        idx = np.flatnonzero((frame >= L - self.tau_s * self.fps) & (frame <= L) & (frame < t))
        if not len(idx):
            return Found("no candidate")
        sims = np.asarray(store.sims(idx, qvec), np.float32)
        k = ST.best(frame[idx], sims)
        return Found("view", store.view(int(idx[k]), float(sims[k])), n_candidates=len(idx))


class SightingRegionLookup:
    """a3: on the kept frame nearest at or before the supplied sighting (at most `max_s` earlier), the stored region
    whose box overlaps the box of the sighting's outline most, at an intersection over union of at least `iou` (the
    better descriptor score on ties, then the later region); none is no candidate. Needs help (b)."""
    name = "sighting-region"

    def __init__(self, iou: float = A3_IOU, max_s: float = A3_MAX_S, fps: float = 30.0):
        self.iou, self.max_s, self.fps = float(iou), float(max_s), float(fps)
        self.declared = {"lookup": f"sighting-region: the stored region boxing the supplied sighting's outline at IoU "
                                   f">= {self.iou:g} on its kept frame", "positions": "none"}

    def find(self, store: ST.Store, qvec, query: Query, help: Help, cal=None) -> Found:
        sighting = help.need("sighting", "the sighting-region lookup")
        if sighting is None:
            return Found("no sighting")
        L, t = int(sighting.frame.index), int(query.frame.index)
        frame = store.frame.astype(np.int64)
        before = frame[(frame <= L) & (frame < t)]
        if not len(before) or L - int(before.max()) > self.max_s * self.fps + 1e-9:
            return Found("no candidate")
        idx = np.flatnonzero(frame == before.max())
        target = box_of(sighting.outline)
        if target is None:
            return Found("no candidate")
        iou = np.array([box_iou(b, target) for b in store.box[idx].astype(float)])
        if iou.max() < self.iou - 1e-12:
            return Found("no candidate", n_candidates=len(idx))
        sims = np.asarray(store.sims(idx, qvec), np.float32)
        top = np.flatnonzero(iou == iou.max())
        k = int(top[np.lexsort((top, sims[top]))[-1]])
        return Found("view", store.view(int(idx[k]), float(sims[k])), n_candidates=len(idx))


def walk_order(frames: np.ndarray, sims: np.ndarray, order: str = "rank", L: int | None = None,
               near: float | None = None) -> np.ndarray:
    """Positions in walk order. "rank": the best score first, then the later frame, then the later region (so that the
    first candidate met is `store.best`'s among the candidates); "near-first": the same order on the kept frames within
    `near` frames ending at L first, then the rest."""
    o = np.lexsort((np.arange(len(frames)), frames, sims))[::-1]
    if order == "rank":
        return o
    if order == "near-first":
        tier = (frames[o] >= L - near) & (frames[o] <= L)
        return np.concatenate([o[tier], o[~tier]])
    raise ValueError(f"walk order {order!r}: one of {ORDERS}")


class WalkLookup:
    """Candidate (b)'s walk; with the dataset's positions, T_k (and, uncapped in rank order, study W's place search).

    positions: "dataset" (help c, read by this lookup) or a source with `relative(a, b, camera)`.
    lift: "one-view" (the sighting's one-view depth x the calibration's `lift_scale`, as `PlaceLookup` lifts it, or
          `place_of(query)`'s world place, carried into the sighting camera's frame by the dataset's pose) or "pass"
          (each pair's own depth of the sighting, or the place its source lifted: the place is lifted again for each
          candidate frame, at that pass's scale).
    gate: None (off), or the least share-a-view statistic at which a candidate frame is tested at all.
    fps: the camera's frame rate, the clock the store's frame numbers count (ADT's 30, MultiScan's 60); None takes the
          store's own (`meta["fps"]`). The near-first window is `near_s` seconds at that rate; a walk with no rate from
          either refuses, as does one whose rate the store contradicts (docs/break-test.md: a walk that assumed 30
          on MultiScan's 60 a second searched a 20 s window)."""
    name = "walk"

    def __init__(self, positions="dataset", cap: int | None = None, r: float = 0.05, order: str = "rank",
                 lift: str = "one-view", depth_of=None, place_of=None, gate: float | None = None, near_s: float = NEAR_S,
                 fps: float | None = None, place_source: str = ""):
        if order not in ORDERS or lift not in LIFTS:
            raise ValueError(f"order in {ORDERS}, lift in {LIFTS}")
        if lift == "pass" and positions == "dataset":
            raise ValueError("a lift inside the pass needs a pair source")
        self.positions, self.cap, self.r, self.order, self.lift = positions, cap, float(r), order, lift
        self.depth_of, self.place_of, self.gate = depth_of, place_of, gate
        self.near_s, self.fps = float(near_s), None if fps is None else float(fps)
        src = {"source": "the dataset's"} if positions == "dataset" else positions.declared
        self.declared = {"lookup": f"walk: the descriptor's ranking ({order}) walked to the first region on the line of "
                                   "sight of the remembered place, threshold-free",
                         "cap_frames": cap, "margin_m": self.r, "lift": lift, "gate": gate, "positions": src,
                         "fps": "the store's (meta 'fps')" if fps is None else float(fps),
                         "remembered_place": place_source or ("lifted by this run from the supplied sighting" if
                                                              lift == "one-view" else "lifted in each pair's own pass")}
        self.last: dict = {}

    def near_frames(self, store: ST.Store) -> float:
        """The near-first tier's length in frames: `near_s` seconds at the camera's rate, the walk's or the store's."""
        own = store.meta.get("fps")
        if self.fps is None and own is None:
            raise ValueError("the walk needs the camera's frame rate: give it (fps=) or write it in the store "
                             "(meta 'fps', the rate its frame numbers count)")
        if self.fps is not None and own is not None and abs(float(own) - self.fps) > 1e-9:
            raise ValueError(f"the walk's frame rate {self.fps} is not the store's {float(own)}")
        return self.near_s * (self.fps if self.fps is not None else float(own))

    def _source(self, help: Help):
        if self.positions == "dataset":
            return DatasetPositions(help.need("poses", "the walk lookup"))
        return self.positions

    def _place_one_view(self, query: Query, help: Help, cal, sighting) -> np.ndarray | None:
        if self.place_of is not None:
            X = self.place_of(query)
            if X is None:
                return None
            c2w = np.asarray(help.need("poses", "the walk lookup's place").at(int(sighting.frame.index)), float)
            return c2w[:3, :3].T @ (np.asarray(X, float) - c2w[:3, 3])
        if cal is None or cal.lift_scale is None:
            raise ValueError("the walk lifts the sighting with a calibrated one-view depth scale")
        D = np.asarray(self.depth_of(sighting.frame), np.float32) * np.float32(cal.lift_scale)
        return lift_in_camera(sighting.outline, D, query.camera.K)

    def find(self, store: ST.Store, qvec, query: Query, help: Help, cal=None) -> Found:
        sighting = help.need("sighting", "the walk lookup")
        src = self._source(help)
        self.last = {"frames": [], "stop": None}
        if sighting is None:
            return Found("no place")
        x1 = None
        if self.lift == "one-view":
            x1 = self._place_one_view(query, help, cal, sighting)
            if x1 is None:
                return Found("no place")
        t, L = int(query.frame.index), int(sighting.frame.index)
        frame = store.frame.astype(np.int64)
        idx = np.flatnonzero(frame < t)
        if not len(idx):
            self.last["stop"] = "no region"
            return Found("no candidate", place=x1)
        sims = np.asarray(store.sims(idx, qvec), np.float32)
        fi, bi = frame[idx], store.box[idx].astype(np.float64)
        K = np.asarray(query.camera.K, float)
        focal = float(K[0, 0])
        cand, seen = np.zeros(len(idx), bool), {}
        log = self.last
        near = self.near_frames(store) if self.order == "near-first" else None
        for j in walk_order(fi, sims, self.order, L, near):
            f = int(fi[j])
            if f not in seen:
                if self.cap is not None and len(seen) >= self.cap:
                    log["stop"] = "cap"
                    return Found("no candidate", place=x1, n_candidates=len(seen))
                rgb = _jpeg_rgb(store.jpeg[f]) if getattr(src, "needs_pixels", False) else None
                rel = src.relative(sighting.frame, Frame(f, rgb), query.camera)
                x = x1
                if self.lift == "pass":
                    x = rel.place if rel.place is not None else lift_in_camera(sighting.outline, rel.depth_a, K)
                ok = x is not None and (self.gate is None or (rel.shared is not None and rel.shared >= self.gate))
                at = fi == f
                if ok:
                    uvz = ST.project_frames(x, np.asarray(rel.T, float)[None], K)
                    cand[at] = ST.at_place(bi[at], np.repeat(uvz, int(at.sum()), 0), self.r, focal)
                seen[f] = None if x is None else np.asarray(x, float)
                log["frames"].append({"frame": f, "T": np.asarray(rel.T, float).tolist(),
                                      "place": None if x is None else [float(v) for v in x],
                                      "shared": rel.shared, "tested": bool(ok)})
            if cand[j]:
                log["stop"] = "found"
                return Found("view", store.view(int(idx[j]), float(sims[j])), place=seen[f], n_candidates=len(seen))
        log["stop"] = "end"
        return Found("no candidate", place=x1, n_candidates=len(seen))
