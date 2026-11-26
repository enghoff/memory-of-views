"""The memory of views as one program (docs/memory-of-views.md, sections 2 and 3): `MemoryOfViews.write` turns a
video's kept frames into a store; `MemoryOfViews.answer` takes a query (a photo of a thing and the current view)
and says which remembered view of the thing it found and whether the thing is gone.

    photo -> descriptor -> lookup in the store -> remembered view and region
          -> two-view model on (remembered view, current view) -> rule on the region's mask -> call

`Answerer` is the one interface any method that answers such a query implements, so that a tracker, a
vision-language model or a published method can be scored by the same instrument on the same queries.

A **lookup** is where a search window, a sighting and camera poses are obtained: at S0 from `Help`, by name
(`WindowLookup` needs the search window; `PlaceLookup` needs the sighting and the poses); a later step replaces
the provider, not the interface. With `routing` on, `PlaceLookup` also applies study W's seen-elsewhere rule, a
reported comparator and not part of the system's path.

Every answer carries a manifest: the help supplied and the help read, the calibration, the camera, each part's
name and identity and the store's origin and mask source. A query with nothing to compare (no photo, no candidate
view, no mask, no footprint) is answered with the fixed call "not gone" and says so in `basis`.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from percept.views import rule as RL
from percept.views import store as ST
from percept.views.inputs import Calibration, Frame, Help, Query

FALLBACK = "fallback: "
BRIDGE_GAP_S = 2.0      # seconds: a bridging view at least this far from the remembered view and from one another


def bridge_views(frames, V, vf, vt, f: int, k: int, gap: float) -> list[int]:
    """The stored views that bridge a remembered view and the current frame across a break (docs/break-pose.md):
    greedily, the kept frames with the largest min(cos(v, vf), cos(v, vt)) -- views that look like both ends of the
    pair -- the earlier frame on ties, skipping any frame within `gap` camera frames of the remembered view `f` or of a
    view already chosen. `frames` and `V` (unit whole-view vectors, one row a frame) are the candidates; at most k."""
    frames = np.asarray(frames, np.int64)
    V = np.asarray(V, np.float32)
    s = np.minimum(V @ np.asarray(vf, np.float32).reshape(-1), V @ np.asarray(vt, np.float32).reshape(-1))
    out: list[int] = []
    for i in np.lexsort((frames, -s)):
        if len(out) >= int(k):
            break
        a = int(frames[i])
        if abs(a - int(f)) >= gap and all(abs(a - b) >= gap for b in out):
            out.append(a)
    return out


@dataclass
class Found:
    """A lookup's result: the retrieved view, or why there is none."""
    status: str                          # "view", "seen elsewhere", or the reason for no view
    view: dict | None = None             # {"entry", "frame", "box", "score"}
    elsewhere: dict | None = None        # the deciding later sighting, when routing found one
    place: np.ndarray | None = None      # the remembered place a place lookup lifted
    n_candidates: int = 0


@dataclass
class Answer:
    query: str
    t: int
    gone: bool
    basis: str                           # "comparison", "seen elsewhere", or "fallback: <why>"
    retrieved_view: dict | None
    evidence: dict | None
    manifest: dict
    seconds: dict = field(default_factory=dict)

    def record(self) -> dict:
        return {"query": self.query, "t": int(self.t), "gone": bool(self.gone), "basis": self.basis,
                "retrieved_view": self.retrieved_view, "evidence": self.evidence, "manifest": self.manifest,
                "seconds": {k: float(v) for k, v in self.seconds.items()}}


class Answerer(Protocol):
    """Anything that answers a hidden-or-gone query. `name` identifies the configuration in every record."""
    name: str

    def answer(self, query: Query, help: Help) -> Answer: ...


# -- lookups -------------------------------------------------------------------------------------------------------

class WindowLookup:
    """The threshold-free best region among kept frames inside the supplied search window and before the test
    frame (study J2's). Needs help (a)."""
    name = "window"
    declared = {"lookup": "window: the best-scoring region inside the supplied search window, threshold-free"}

    def find(self, store: ST.Store, qvec, query: Query, help: Help, cal: Calibration | None = None) -> Found:
        window = help.need("search_window", "the window lookup")
        idx = ST.window_candidates(store.frame.astype(np.int64), window, int(query.frame.index))
        if not len(idx):
            return Found("no window" if window is None else "no candidate")
        sims = np.asarray(store.sims(idx, qvec), np.float32)
        k = ST.best(store.frame[idx].astype(np.int64), sims)
        return Found("view", store.view(int(idx[k]), float(sims[k])), n_candidates=len(idx))


class PlaceLookup:
    """Study W's lookup: among regions on every kept frame before the test frame that lie on the line of sight of
    the remembered place (their box, widened by focal x r / depth pixels, contains the place's projection), the
    threshold-free best. The remembered place is lifted from the supplied sighting's outline with one view's
    depth, scaled by the calibration's `lift_scale`. Needs help (b) and (c).

    `depth_of(frame) -> depth map` is the one-view depth source for the sighting; `place_of(query) -> place or
    None`, when given, supplies a place lifted earlier instead (replay), and is declared."""
    name = "place"

    def __init__(self, depth_of=None, r: float = 0.05, routing: bool = False, place_of=None, place_source: str = ""):
        self.depth_of, self.r, self.routing, self.place_of = depth_of, float(r), bool(routing), place_of
        self.declared = {"lookup": "place: the best-scoring region on the line of sight of the remembered place, "
                                   "every kept frame before the test frame, threshold-free",
                         "margin_m": self.r, "margin_chosen_on": "six of the 26 development units (study W)",
                         "routing": "seen-elsewhere rule on (a comparator)" if routing else "off",
                         "remembered_place": place_source or "lifted by this run from the supplied sighting"}

    def place(self, query: Query, help: Help, cal: Calibration):
        sighting = help.need("sighting", "the place lookup")
        poses = help.need("poses", "the place lookup")
        if self.place_of is not None:
            return self.place_of(query)
        if sighting is None:
            return None
        if cal is None or cal.lift_scale is None:
            raise ValueError("the place lookup lifts the sighting with a calibrated one-view depth scale")
        D = np.asarray(self.depth_of(sighting.frame), np.float32) * np.float32(cal.lift_scale)
        got = RL.lift(sighting.outline, D, np.asarray(query.camera.K, float), poses.at(sighting.frame.index))
        return None if got is None else np.asarray(got[0], float)

    def find(self, store: ST.Store, qvec, query: Query, help: Help, cal: Calibration | None = None) -> Found:
        X = self.place(query, help, cal)
        poses = help.need("poses", "the place lookup")
        sighting = help.need("sighting", "the place lookup")
        if X is None:
            return Found("no place")
        t = int(query.frame.index)
        frame = store.frame.astype(np.int64)
        idx = np.flatnonzero(frame < t)
        if not len(idx):
            return Found("no candidate", place=X)
        sims = np.asarray(store.sims(idx, qvec), np.float32)
        fi, bi = frame[idx], store.box[idx].astype(np.float64)
        K = np.asarray(query.camera.K, float)
        fr_u = np.unique(fi)                       # only kept frames before t: no pose at or after it is read
        at_fr = np.searchsorted(fr_u, fi)
        uvz = ST.project_frames(X, np.stack([poses.at(int(f)) for f in fr_u]), K)[at_fr]
        focal = float(K[0, 0])
        cand = ST.at_place(bi, uvz, self.r, focal)
        e = ST.place_lookup(fi, sims, cand)
        if e == ST.NOT_FOUND:
            return Found("no candidate", place=X)
        found = Found("view", store.view(int(idx[e]), float(sims[e])), place=X, n_candidates=int(cand.sum()))
        if self.routing:
            far = ~ST.at_place(bi, uvz, ST.ELSE_FACTOR * self.r, focal)
            start = max(int(sighting.frame.index), int(fi[e]))
            x = ST.seen_elsewhere(fi, sims, far, cand, start, float(sims[e]), t)
            if x != ST.NOT_FOUND:
                found.status, found.elsewhere = "seen elsewhere", store.view(int(idx[x]), float(sims[x]))
        return found


# -- the system ----------------------------------------------------------------------------------------------------

def _jpeg_rgb(buf: bytes) -> np.ndarray:
    import cv2
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _jpeg_of(rgb: np.ndarray, quality: int = 95) -> bytes:
    import cv2
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("the kept frame could not be encoded")
    return buf.tobytes()


class MemoryOfViews:
    """The trunk: a proposer and a descriptor write the store; a lookup, a two-view model and the rule answer."""

    def __init__(self, descriptor, lookup, twoview, proposer=None, name: str | None = None, kept_step: int = 1,
                 compare_positions: bool = True, frames_only: bool = False, bridge: int = 0,
                 bridge_gap_s: float = BRIDGE_GAP_S, break_pose=None):
        """`compare_positions=False` withholds the poses from the comparison whatever the help holds (step S3: the
        help is split by consumer, so the lookup may read positions the comparison does not); the two-view model must
        then estimate the cameras itself. `frames_only=True` is the store's frames-only mode (step S7): each kept
        frame is written with its picture and its whole-view vector and no regions, and `find_views` looks kept
        frames up by the whole view. `bridge=k` (k > 0): across a declared break (the store's `visit_frames`), a
        comparison given no positions takes k more stored views into its pass, those that look like both the
        remembered view and the current frame (`bridge_views`, at least `bridge_gap_s` seconds apart at the store's
        frame rate); on continuous video the pass is the pair as before (docs/break-pose.md). `break_pose`, a pose
        source (`twoview.MASt3RPose`): across a declared break, a comparison given no positions keeps the pass's depth
        and takes its relative pose from the source instead of the pass's own (`twoview.join_pose`, its translation at
        the pass's scale), or the pass's own where the source finds none; on continuous video the source is never
        asked (docs/break-pose.md, section 8). Not combined with `bridge`."""
        if int(bridge) > 0 and break_pose is not None:
            raise ValueError("bridging views and a pose source across a break are not combined")
        self.descriptor, self.lookup, self.twoview, self.proposer = descriptor, lookup, twoview, proposer
        self.kept_step, self.compare_positions = int(kept_step), bool(compare_positions)
        self.frames_only = bool(frames_only)
        self.bridge, self.bridge_gap_s = int(bridge), float(bridge_gap_s)
        self.last_bridge: dict | None = None
        self.break_pose, self.last_break_pose = break_pose, None
        self.name = name or (f"frames-only+{getattr(twoview, 'name', twoview)}" if frames_only else
                             f"{lookup.name}{'+routed' if getattr(lookup, 'routing', False) else ''}+{twoview.name}")

    # writing
    def write_frame(self, store: ST.Store, frame: Frame, jpeg: bytes | None = None) -> dict:
        """One kept frame into the store; returns the seconds each part took."""
        if self.frames_only:
            return self.write_frames(store, [frame], [jpeg])[0]
        t0 = time.perf_counter()
        reg = self.proposer.propose(frame.rgb)
        t1 = time.perf_counter()
        vec = self.descriptor.describe(frame.rgb, reg.box)
        t2 = time.perf_counter()
        store.write(frame.index, jpeg if jpeg is not None else _jpeg_of(frame.rgb), reg.box, vec, reg.score, reg.mask)
        t3 = time.perf_counter()
        return {"proposer": t1 - t0, "descriptor": t2 - t1, "store": t3 - t2, "regions": len(reg.box)}

    def write_frames(self, store: ST.Store, frames: list, jpegs: list | None = None) -> list[dict]:
        """Frames-only mode: kept frames (in order) written with their pictures and whole-view vectors, the vectors
        made in one batch; returns each frame's share of the seconds."""
        if not self.frames_only:
            raise ValueError("write_frames is the frames-only mode's writer")
        t0 = time.perf_counter()
        vecs = self.descriptor.describe_view([f.rgb for f in frames])
        t1 = time.perf_counter()
        for i, fr in enumerate(frames):
            jp = jpegs[i] if jpegs is not None and jpegs[i] is not None else _jpeg_of(fr.rgb)
            store.write(fr.index, jp, np.zeros((0, 4)), np.zeros((0, store.dim)), np.zeros(0), None, view_vec=vecs[i])
        t2 = time.perf_counter()
        n = max(len(frames), 1)
        return [{"descriptor": (t1 - t0) / n, "store": (t2 - t1) / n, "regions": 0}] * len(frames)

    def find_views(self, store: ST.Store, frame: Frame, k: int = 5, qvec=None) -> tuple[list[dict], np.ndarray]:
        """Frames-only mode's search: the current frame's whole-view vector against the store's, the top k kept
        frames (`Store.find_view`). Returns (views, the query's vector)."""
        store.check_question(frame.index)
        if qvec is None:
            qvec = self.descriptor.describe_view([frame.rgb])[0]
        return store.find_view(qvec, k), qvec

    def new_store(self, size: tuple, origin: str = "written by this run", fps: float | None = None,
                  visit_frames: int | None = None) -> ST.Store:
        """`fps`: the camera's frame rate, the clock the frame numbers count (the walk reads it); `visit_frames`: the
        frames the visit spans when its questions come after a break (`Store.after_break`; docs/break-test.md)."""
        meta = {"origin": origin, "mask_source": "writer", "kept_step": self.kept_step,
                "proposer": getattr(self.proposer, "ident", None), "descriptor": getattr(self.descriptor, "ident", None)}
        meta |= ({} if fps is None else {"fps": float(fps)}) | ({} if visit_frames is None else
                                                                {"visit_frames": int(visit_frames)})
        if self.frames_only:
            meta |= {"mask_source": None, "mode": "frames-only",
                     "vectors": "whole-view: the store's encoder on the whole frame, the mean of its patch tokens "
                                "(descriptor.D3.describe_view)"}
        return ST.Store(self.descriptor.dim, size, meta)

    def write(self, frames, size: tuple) -> tuple[ST.Store, list]:
        """Every frame given is a kept frame (the caller keeps the store's rate). Returns the store and each
        frame's timings."""
        store, secs = self.new_store(size), []
        for fr in frames:
            secs.append(self.write_frame(store, fr))
        return store, secs

    # answering, in three steps a harness may run apart
    def retrieve(self, store: ST.Store, query: Query, help: Help, cal: Calibration | None = None, qvec=None) -> Found:
        store.check_question(query.frame.index)
        if query.photo is None and qvec is None:
            return Found("no photo")
        if qvec is None:
            qvec = self.descriptor.describe(query.photo.rgb, np.asarray([query.photo.box], float),
                                            window=query.photo.window)[0]
        return self.lookup.find(store, qvec, query, help, cal)

    def reconstruct(self, store: ST.Store, found: Found, query: Query, help: Help):
        """The two-view model on the retrieved view and the current view, the poses passed as priors."""
        f = int(found.view["frame"])
        need = getattr(self.twoview, "needs_poses", True)     # a source that estimates no camera must be given them
        if not self.compare_positions:
            if need:
                raise ValueError(f"{getattr(self.twoview, 'name', self.twoview)} estimates no camera: the comparison "
                                 "cannot run with the positions withheld")
            prior = None
        else:
            poses = help.need("poses", "the comparison") if (need or help.has("poses")) else None
            prior = None if poses is None else (poses.at(f), poses.at(query.frame.index))
        view = Frame(f, _jpeg_rgb(store.jpeg[f]))
        if prior is None and self.break_pose is not None and store.visit_frames is not None:
            return self.posed_across_break(view, query)
        if prior is None and self.bridge > 0 and store.visit_frames is not None:
            anchors = self.bridges(store, view, query)
            return self.twoview.reconstruct(view, query.frame, query.camera, None,
                                            anchors=[Frame(a, _jpeg_rgb(store.jpeg[a])) for a in anchors])
        return self.twoview.reconstruct(view, query.frame, query.camera, prior)

    def posed_across_break(self, view: Frame, query: Query):
        """The pass on the view and the current frame as before (no positions), its relative pose replaced by the
        pose source's (`twoview.join_pose`); the pass's own where the source finds no pose or the two share no depth."""
        from percept.views.twoview import join_pose
        recon = self.twoview.reconstruct(view, query.frame, query.camera, None)
        t0 = time.perf_counter()
        got = self.break_pose.relative(view, query.frame, query.camera)
        secs = time.perf_counter() - t0
        joined = None if got is None else join_pose(recon, got["T"], got["depth0"])
        c2w = [np.asarray(c, float) for c in recon.c2w]
        self.last_break_pose = {"source": getattr(self.break_pose, "name", str(self.break_pose)),
                                "ident": getattr(self.break_pose, "ident", None), "used": joined is not None,
                                "seconds": secs, "inliers": None if got is None else got.get("inliers"),
                                "c2w_pass": (np.linalg.inv(c2w[0]) @ c2w[1]).tolist(),
                                "rule": "the pass's depth; the source's pose, its translation scaled by the median "
                                        "ratio of the pass's depth of the remembered view to the source's"}
        if joined is None:
            self.last_break_pose["why"] = ("no pose from the source" if got is None else
                                           "no pose: the two depths of the remembered view share too few pixels")
            return recon
        self.last_break_pose |= {k: joined[1][k] for k in ("scale", "pixels", "T_raw", "T_used")}
        return joined[0]

    def view_vectors(self, store: ST.Store) -> None:
        """Every kept frame's whole-view vector (the descriptor's `describe_view`, as the frames-only mode writes
        them), made once a store and kept in it (`store.view_vec`)."""
        missing = sorted(set(store.jpeg) - set(store.view_vec))
        for i in range(0, len(missing), 64):
            part = missing[i:i + 64]
            vecs = self.descriptor.describe_view([_jpeg_rgb(store.jpeg[f]) for f in part])
            for fr, v in zip(part, vecs):
                store.view_vec[int(fr)] = ST.unit(np.asarray(v, np.float32)).astype(np.float16)

    def bridges(self, store: ST.Store, view: Frame, query: Query) -> list[int]:
        """The bridging views for the pass across a break: `bridge_views` over the kept frames before the question."""
        fps = store.meta.get("fps")
        if fps is None:
            raise ValueError("the bridging views need the camera's frame rate (store meta 'fps')")
        self.view_vectors(store)
        t = int(query.frame.index)
        frames = np.array(sorted(f for f in store.view_vec if f < t), np.int64)
        V = np.stack([store.view_vec[int(fr)] for fr in frames]).astype(np.float32)
        vt = ST.unit(np.asarray(self.descriptor.describe_view([query.frame.rgb])[0], np.float32))
        vf = store.view_vec[int(view.index)].astype(np.float32)
        gap = self.bridge_gap_s * float(fps)
        got = bridge_views(frames, V, vf, vt, int(view.index), self.bridge, gap)
        self.last_bridge = {"k": self.bridge, "gap_s": self.bridge_gap_s, "anchors": got,
                            "rule": "min(cos to the view, cos to the current frame), whole-view vectors"}
        return got

    def manifest(self, store: ST.Store, query: Query, help: Help, cal: Calibration | None) -> dict:
        extra = {} if self.last_bridge is None else {"bridge": dict(self.last_bridge)}
        if self.last_break_pose is not None:
            extra["break_pose"] = dict(self.last_break_pose)
        if not self.compare_positions or "positions" in self.lookup.declared:     # step S3's arms say what they used
            extra |= {"positions": {"lookup": self.lookup.declared.get("positions", "the dataset's (help c)"),
                                    "comparison": "the dataset's, when the help holds them" if self.compare_positions
                                    else "withheld: the two-view model's own"}}
        return extra | {"configuration": self.name, "help": help.declared(), "calibration": None if cal is None else cal.declared(),
                "camera": query.camera.declared(), "lookup": self.lookup.declared,
                "descriptor": getattr(self.descriptor, "ident", None), "twoview": getattr(self.twoview, "ident", None),
                "store": {k: store.meta.get(k) for k in ("origin", "mask_source", "kept_step", "fps", "proposer", "vectors")}
                | ({"visit_frames": store.visit_frames} if store.visit_frames is not None else {}),
                "photo": None if query.photo is None else query.photo.source,
                "answer_scope": "gone or not gone; 'not gone' covers hidden and still there, which S0 does not tell apart"}

    def answer(self, store: ST.Store, query: Query, help: Help, cal: Calibration, qvec=None) -> Answer:
        sec, t0 = {}, time.perf_counter()
        self.last_bridge = self.last_break_pose = None
        found = self.retrieve(store, query, help, cal, qvec)
        sec["retrieve"] = time.perf_counter() - t0

        def out(gone, basis, ev=None):
            return Answer(query.id, int(query.frame.index), gone, basis, found.view, ev,
                          self.manifest(store, query, help, cal), sec)
        if found.status == "seen elsewhere":
            return out(True, "seen elsewhere")
        if found.status != "view":
            return out(False, FALLBACK + found.status)
        mask = store.mask(found.view["entry"])
        if mask is None:
            return out(False, FALLBACK + "no mask for the region")
        t1 = time.perf_counter()
        recon = self.reconstruct(store, found, query, help)
        sec["twoview"] = time.perf_counter() - t1
        t2 = time.perf_counter()
        ev = RL.from_reconstruction(mask, recon, cal.depth_scale)
        sec["rule"] = time.perf_counter() - t2
        if not ev.has_foot:
            return out(False, FALLBACK + ev.status, ev.record())
        return out(RL.call(ev, cal.margin_index, cal.threshold), "comparison", ev.record())
