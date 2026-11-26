"""The system's own sighting (docs/own-sighting.md; the system's step S2): the memory of views picks the
thing's last sighting from the query photo and its own store, where at S0 it was handed the dataset's frame L and
outline (help b).

**Places** (`Places`, written beside each store by `places_for`): each stored region gets a place of its own, lifted
from the writer's mask with one view's depth of its kept frame (`percept.system.loop.lift`: the median of the mask's
back-projected points between its own 25th and 75th percentiles of depth). The table keeps the point in the kept
frame's camera, from the depth model's output unscaled, and the mask's pixel count; the lift's percentile filter does
not depend on the depth's scale and its median scales with it, so a place in the world for a calibrated one-view scale
s is c2w(f) [s p] (`Places.world`), read at query time with the camera positions the run declares (help c). A region
whose mask has under 20 pixels with depth has no place (NaN).

**Lookups**, each implementing the interface of `percept.views.system` (`find(store, qvec, query, help, cal) ->
Found`), all threshold-free and reading only kept frames before the question:

  A  `BestAnywhere`: the store's best match to the photo over every kept frame before the question (`store.best`).
     It reads no help.
  C  `LastGoodHere(rho)`: among regions whose own place is *here* -- it projects inside the current frame at least
     0.10 m in front of the camera -- the latest scoring at least rho times the best score here (rho = 1 is B, the
     best here). Reads the camera positions of the kept frames before the question and of the question's frame.
  T  `Told`: given only the sighting's frame number (help `sighting_time`), the best match on the last three kept
     frames at or before it; that region's own place, then study W's lookup around it (`AroundPlace`).
     `AroundPlace` is W's line-of-sight lookup (`store.at_place`, margin 0.05 m) around a place the system made,
     never the dataset's: `PlaceLookup` asks for the sighting before it consults a place, so no S2 arm goes through it.

The chosen region's own place travels in `Found.place` (the watch's place, and the region's place in the world); its
stored outline is the comparison's mask and its kept frame the remembered view, as at S0.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from percept.views import store as ST
from percept.views.inputs import Calibration, Help, Query
from percept.views.system import Found

HERE_Z = 0.10                     # metres in front of the current camera for a place to be here
TOLD_FRAMES = 3                   # T: the kept frames at or before the told frame it searches
RHOS = (1.00, 0.95, 0.90, 0.80)   # C's settings for the selection (docs/own-sighting.md section 4)
PLACES_VERSION = 1


# -- places --------------------------------------------------------------------------------------------------------

class Places:
    """One store's places: `pc` (n, 3) float32, each entry's point in its kept frame's camera from the unscaled
    one-view depth (NaN: no place), and `area` (n,) its mask's pixels."""

    def __init__(self, pc: np.ndarray, area: np.ndarray, meta: dict | None = None):
        self.pc, self.area = np.asarray(pc, np.float32).reshape(-1, 3), np.asarray(area, np.int64)
        self.meta = dict(meta or {})

    def __len__(self) -> int:
        return len(self.pc)

    def world(self, idx, frames: np.ndarray, poses, scale: float) -> np.ndarray:
        """The entries `idx` placed in the world, (len(idx), 3): c2w(f) applied to `scale` x the camera point, f each
        entry's kept frame (`frames[idx]`), its pose read from `poses` (help c). NaN where the entry has no place."""
        idx = np.asarray(idx, np.int64)
        out = np.full((len(idx), 3), np.nan)
        fi = np.asarray(frames, np.int64)[idx]
        for f in np.unique(fi):
            m = fi == f
            c2w = np.asarray(poses.at(int(f)), float)
            p = float(scale) * self.pc[idx[m]].astype(float)
            out[m] = p @ c2w[:3, :3].T + c2w[:3, 3]
        return out

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".part.npz")
        np.savez(tmp, pc=self.pc, area=self.area, meta=np.array(json.dumps(self.meta)))
        tmp.replace(path)

    @staticmethod
    def load(path: Path) -> "Places":
        z = np.load(path)
        return Places(z["pc"], z["area"], json.loads(str(z["meta"])))


def lift_point(mask: np.ndarray, depth: np.ndarray, K: np.ndarray) -> np.ndarray | None:
    """A mask's place in its own camera from unscaled metric depth: the phase C loop's lift with the identity pose."""
    from percept.system import loop as LP
    got = LP.lift(np.asarray(mask, bool), np.asarray(depth, np.float32), np.asarray(K, float), np.eye(4), LP.Settings())
    return None if got is None else np.asarray(got[0], float)


def places_for(store: ST.Store, depth_of, K: np.ndarray, frames=None) -> tuple[Places, dict]:
    """The places table of a store: `depth_of(frame_index, jpeg) -> (h, w) metric depth` for each kept frame that holds
    regions (or `frames`), each region lifted with its writer mask. Returns the table and the seconds spent."""
    import time
    n = len(store)
    pc, area = np.full((n, 3), np.nan, np.float32), np.zeros(n, np.int64)
    secs = {"depth": 0.0, "lift": 0.0, "frames": 0}
    todo = np.unique(store.frame) if frames is None else np.asarray(frames, np.int64)
    for f in todo:
        idx = np.flatnonzero(store.frame == f)
        if not len(idx):
            continue
        t0 = time.perf_counter()
        D = np.asarray(depth_of(int(f), store.jpeg[int(f)]), np.float32)
        t1 = time.perf_counter()
        for e in idx:
            m = store.mask(int(e))
            if m is None:
                continue
            area[e] = int(m.sum())
            p = lift_point(m, D, K)
            if p is not None:
                pc[e] = p
        secs["depth"] += t1 - t0
        secs["lift"] += time.perf_counter() - t1
        secs["frames"] += 1
    meta = {"version": PLACES_VERSION, "what": "each region's place in its kept frame's camera, from the unscaled one-view "
            "depth of that frame and the writer's mask (percept.views.sighting)", "entries": n,
            "placed": int(np.isfinite(pc).all(1).sum())}
    return Places(pc, area, meta), secs


# -- pure lookups --------------------------------------------------------------------------------------------------

def here(X: np.ndarray, c2w_t: np.ndarray, K: np.ndarray, size: tuple) -> np.ndarray:
    """Whether each world point (n, 3) projects inside the current frame (pixel edges 0..width, 0..height) at least
    HERE_Z in front of its camera. False where the point is NaN."""
    X = np.asarray(X, float).reshape(-1, 3)
    c2w_t = np.asarray(c2w_t, float)
    p = (X - c2w_t[:3, 3]) @ c2w_t[:3, :3]
    z = p[:, 2]
    ok = np.isfinite(z) & (z >= HERE_Z)
    zz = np.where(ok, z, 1.0)
    u = K[0, 0] * p[:, 0] / zz + K[0, 2]
    v = K[1, 1] * p[:, 1] / zz + K[1, 2]
    return ok & (u >= 0) & (u <= size[0]) & (v >= 0) & (v <= size[1])


def last_good(frames: np.ndarray, sims: np.ndarray, cand: np.ndarray, rho: float) -> int:
    """Among the candidates, the latest kept frame holding one that scores at least rho times the best candidate's
    score, and its best such region (the later entry on ties). rho = 1 is `store.best` among the candidates. A
    position in `frames`, NOT_FOUND when no entry is a candidate."""
    cand = np.asarray(cand, bool)
    if not len(frames) or not cand.any():
        return ST.NOT_FOUND
    top = float(sims[cand].max())
    bar = rho * top if top > 0 else top
    ok = cand & (sims >= np.float32(bar))
    if rho >= 1.0:
        ok = cand & (sims == sims[cand].max())
    fl = frames[ok].max()
    pos = np.flatnonzero(ok & (frames == fl))
    s = sims[pos]
    at = pos[s == s.max()]
    return int(at[-1])


def told(frames: np.ndarray, sims: np.ndarray, L: int, k: int = TOLD_FRAMES) -> int:
    """T's region: the best match (`store.best`) on the last k kept frames at or before L. NOT_FOUND when none."""
    kf = np.unique(frames[frames <= int(L)])
    if not len(kf):
        return ST.NOT_FOUND
    cand = frames >= kf[-k:][0]
    cand &= frames <= int(L)
    return ST.best(frames, sims, cand) if cand.any() else ST.NOT_FOUND


# -- lookups behind the system's interface -------------------------------------------------------------------------

def _before(store: ST.Store, t: int) -> tuple[np.ndarray, np.ndarray]:
    frame = store.frame.astype(np.int64)
    idx = np.flatnonzero(frame < int(t))
    return idx, frame[idx]


class BestAnywhere:
    """A: the best match anywhere before the question. Needs no help."""
    name = "own:anywhere"
    declared = {"lookup": "own sighting A: the best-scoring region over every kept frame before the test frame, "
                          "threshold-free (no place, no camera position)"}

    def find(self, store: ST.Store, qvec, query: Query, help: Help, cal: Calibration | None = None) -> Found:
        idx, fi = _before(store, query.frame.index)
        if not len(idx):
            return Found("no candidate")
        sims = np.asarray(store.sims(idx, qvec), np.float32)
        e = ST.best(fi, sims)
        return Found("view", store.view(int(idx[e]), float(sims[e])), n_candidates=len(idx))


class _Placed:
    """A lookup that reads the store's places (`places_of(store)`) and the camera positions (help c)."""

    def __init__(self, places_of=None):
        self.places_of = places_of or (lambda st: st.places)

    def _world(self, store, idx, help: Help, cal: Calibration, by: str) -> np.ndarray:
        if cal is None or cal.lift_scale is None:
            raise ValueError("a place is put in the world with a calibrated one-view depth scale")
        poses = help.need("poses", by)
        return self.places_of(store).world(idx, store.frame, poses, cal.lift_scale)


class LastGoodHere(_Placed):
    """C (B at rho = 1): the latest region here scoring at least rho x the best score here."""

    def __init__(self, rho: float = 1.0, places_of=None):
        super().__init__(places_of)
        self.rho = float(rho)
        self.name = f"own:here@{self.rho:.2f}"
        self.declared = {"lookup": f"own sighting C: among regions whose own place projects inside the current frame at "
                                   f"least {HERE_Z} m in front of the camera, the latest scoring at least rho x the best "
                                   "score there; kept frames before the test frame, threshold-free",
                         "rho": self.rho, "places": "each region's own place, one view's depth of its kept frame",
                         "positions": "the dataset's (help c): the kept frames' and the test frame's"}

    def find(self, store: ST.Store, qvec, query: Query, help: Help, cal: Calibration | None = None) -> Found:
        t = int(query.frame.index)
        idx, fi = _before(store, t)
        if not len(idx):
            return Found("no candidate")
        X = self._world(store, idx, help, cal, "the own-sighting lookup")
        c2w_t = help.need("poses", "the own-sighting lookup").at(t)
        h = here(X, c2w_t, np.asarray(query.camera.K, float), query.camera.size)
        if not h.any():
            return Found("no candidate")
        sims = np.asarray(store.sims(idx, qvec), np.float32)
        e = last_good(fi, sims, h, self.rho)
        return Found("view", store.view(int(idx[e]), float(sims[e])), place=X[e], n_candidates=int(h.sum()))


class AroundPlace:
    """Study W's lookup around a place the system made (margin r, every kept frame before the test frame): the best
    region whose box, widened by focal x r / depth, contains the place's projection. Reads help c."""

    def __init__(self, r: float = 0.05):
        self.r = float(r)

    def find_at(self, store: ST.Store, qvec, X, query: Query, help: Help) -> Found:
        poses = help.need("poses", "the lookup around a place")
        t = int(query.frame.index)
        idx, fi = _before(store, t)
        if X is None or not np.isfinite(np.asarray(X, float)).all() or not len(idx):
            return Found("no place" if X is None or not np.isfinite(np.asarray(X, float)).all() else "no candidate")
        sims = np.asarray(store.sims(idx, qvec), np.float32)
        K = np.asarray(query.camera.K, float)
        fr_u = np.unique(fi)
        uvz = ST.project_frames(np.asarray(X, float), np.stack([poses.at(int(f)) for f in fr_u]), K)[np.searchsorted(fr_u, fi)]
        cand = ST.at_place(store.box[idx].astype(np.float64), uvz, self.r, float(K[0, 0]))
        e = ST.place_lookup(fi, sims, cand)
        if e == ST.NOT_FOUND:
            return Found("no candidate", place=np.asarray(X, float))
        return Found("view", store.view(int(idx[e]), float(sims[e])), place=np.asarray(X, float),
                     n_candidates=int(cand.sum()))


class Told(_Placed):
    """T: told only the sighting's frame number; the best match on the last three kept frames at or before it, its
    own place, then W's lookup around that place."""
    name = "own:told"

    def __init__(self, r: float = 0.05, places_of=None):
        super().__init__(places_of)
        self.around = AroundPlace(r)
        self.declared = {"lookup": "T: told the sighting's frame number (help sighting_time); the best match on the last "
                                   f"{TOLD_FRAMES} kept frames at or before it, that region's own place, then study W's "
                                   "lookup around the place", "margin_m": float(r),
                         "positions": "the dataset's (help c)"}

    def find(self, store: ST.Store, qvec, query: Query, help: Help, cal: Calibration | None = None) -> Found:
        L = help.need("sighting_time", "the told lookup")
        t = int(query.frame.index)
        idx, fi = _before(store, t)
        if L is None or not len(idx):
            return Found("no candidate")
        sims = np.asarray(store.sims(idx, qvec), np.float32)
        e = told(fi, sims, int(L))
        if e == ST.NOT_FOUND:
            return Found("no candidate")
        X = self._world(store, idx[[e]], help, cal, "the told lookup")[0]
        return self.around.find_at(store, qvec, X, query, help)


def attach_places(store: ST.Store, path: Path) -> ST.Store:
    """The store with its places table (`store.places`), refusing a table that does not match its entries."""
    P = Places.load(path)
    if len(P) != len(store):
        raise ValueError(f"{path}: {len(P)} places for {len(store)} entries")
    store.places = P
    return store
