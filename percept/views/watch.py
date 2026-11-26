"""Watching between the sighting and the question, and the rule that chooses between watching and comparing
(docs/tracker-part.md).

The system watches a remembered thing while video continues and compares two views where watching cannot join them.

    sighting (frame L, the thing's outline) -> replay the store's kept frames strictly after L and before t through
    a tracker -> each confident mask judged by the ray rule against the remembered place -> the latest sighting's
    state at t: "away" (called gone), "place", or none (never sighted; not gone)

`Watch` is that replay: SAM 2.1 large through study T's runner settings (bf16 autocast, the predictor's 1,024-pixel
input, the object-score logit), prompted with the sighting's outline on the sighting's own frame. A tracked frame is a
sighting when its mask has at least 25 pixels and its logit reaches the threshold s; it is judged away when the ray
from that frame's camera through the mask's centre passes more than the place's radius plus 0.10 m from the place
(study T's ray rule, `experiments/study_t.py`). The place is the one the system's place lookup lifts; its radius is
the outline's area as a disc at the place's depth in the sighting's camera (S5's arm 6, `experiments/s5_compare.py`).

`Routed` is the rule G(k) chosen in the first reading (k = 2): a question with fewer than k kept frames strictly
between the sighting and the question takes the comparison's call (`MemoryOfViews.answer`, unchanged), every other
question the watch's. It implements `Answerer`. The watch's threshold s is fitted per half on the development rows
like the comparison's operating point (`fit_watch_calibration`) and travels in the calibration's `extra`.

What the watch is given that the finished system will not have (the design's section 1): the dataset's sighting and
its time, and, under the ray rule, the dataset's camera positions. It cannot answer without a sighting or across a
break in the video; those questions go to the comparison.

**Arm 6P, the watch without positions** (the design's section 9). The belief at the question is the latest
sighting's alone, so only that one frame needs judging. 6P judges it by one pass of the two-view model on the
sighting's picture (frame L) and the latest sighting's picture, given the intrinsics and no positions
(`positions.PairPositions`): the place is lifted from the sighting's outline with that pass's depth of L, in L's own
camera coordinates (`positions.lift_in_camera`, as step S3's walk lifts it), its radius is the outline's area as a disc
at that depth, and the ray rule runs unchanged from the latest sighting's camera as the pass placed it
(`judge_in_pair`). A `Watch` given `positions` is 6P; without, it is arm 6 with the dataset's positions.
"""
from __future__ import annotations

import dataclasses
import json
import math
import shutil
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from percept.views.inputs import Calibration, Frame, Help, MissingHelp, Query, Sighting
from percept.views.system import FALLBACK, Answer, MemoryOfViews, _jpeg_of, _jpeg_rgb

PX = 25                                     # study J's count for "the thing shows": a mask under it is no sighting
MOVE_M = 0.10                               # the ray rule's margin beyond the place's radius, metres
S_GRID = (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)   # the tracker's object-score logit thresholds (study T's grid)
K_CHOSEN = 2                                # G(k)'s setting, chosen on the six selection units (270fa21b)
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SEC_FRAME_REF = 0.268                       # study T: seconds of the reference card (RTX 3070) a kept frame a thing
WATCH_CALIBRATION_NAME = "views_watch_calibration.json"


# -- the ray rule and the belief (study T's, copied so the package imports no experiment) -------------------------

def ray_distance(p, K, c2w, c) -> float:
    """Metres from point p to the half-line from the camera's centre through continuous pixel c."""
    K, c2w = np.asarray(K, float), np.asarray(c2w, float)
    v = np.array([(c[0] - K[0, 2]) / K[0, 0], (c[1] - K[1, 2]) / K[1, 1], 1.0])
    r = c2w[:3, :3] @ v
    r = r / np.linalg.norm(r)
    q = np.asarray(p, float) - c2w[:3, 3]
    s = float(q @ r)
    return float(np.linalg.norm(q)) if s < 0 else float(np.linalg.norm(q - s * r))


def is_away(p, radius: float, K, c2w, c, margin: float = MOVE_M) -> bool:
    return ray_distance(p, K, c2w, c) > float(radius) + margin


def radius_of(area_px: float, place, c2w_L, K) -> float:
    """The place's radius in metres: the outline's area as a disc of pixels, at the place's depth in the sighting's
    camera (S5's arm 6). Not positive when the place lies behind that camera."""
    w2c = np.linalg.inv(np.asarray(c2w_L, float))
    z = float((w2c[:3, :3] @ np.asarray(place, float) + w2c[:3, 3])[2])
    return math.sqrt(float(area_px) / math.pi) * z / float(np.asarray(K, float)[0, 0])


@dataclass
class Seen:
    """One tracked frame: the order it was handed (k; 1 is the first after the sighting), its frame number, the
    tracker's object-score logit, and its mask's area in pixels and centre in continuous pixels (None when empty)."""
    k: int
    frame: int
    logit: float
    area: int
    cx: float | None
    cy: float | None
    mask: bytes | None = None         # the mask, bit-packed (np.packbits of the frame's pixels), when kept


def mask_stats(mask: np.ndarray) -> tuple[int, float | None, float | None]:
    area = int(mask.sum())
    if not area:
        return 0, None, None
    ys, xs = np.nonzero(mask)
    return area, float(xs.mean() + 0.5), float(ys.mean() + 0.5)


def away_of(seen: list[Seen], place, radius: float, K, poses) -> list[bool]:
    """Each tracked frame's away by the ray rule; False where the mask is under PX pixels (no sighting)."""
    return [bool(s.area >= PX and is_away(place, radius, K, poses.at(s.frame), (s.cx, s.cy))) for s in seen]


def state_of(seen: list[Seen], away: list[bool], threshold: float) -> tuple[str | None, int | None, int]:
    """The belief at the question: the latest sighting's state ("away" or "place"), None with no sighting; with the
    latest sighting's frame and the number of sightings. Time is the order the tracker was handed the frames."""
    ev = [(s.k, s.frame, a) for s, a in zip(seen, away) if s.area >= PX and s.logit >= threshold]
    if not ev:
        return None, None, 0
    k, f, a = max(ev)
    return ("away" if a else "place"), int(f), len(ev)


def gone_by_threshold(seen: list[Seen], away: list[bool], thresholds=S_GRID) -> np.ndarray:
    """Gone (the latest sighting away) at each logit threshold: arm 6's candidate calls for one row."""
    return np.array([state_of(seen, away, th)[0] == "away" for th in thresholds], bool)


def latest_sighting(seen: list[Seen], threshold: float) -> Seen | None:
    """The latest tracked frame that is a sighting (a mask of at least PX pixels, the logit at the threshold): the one
    frame the belief rests on. `state_of` reads the same frame's state from a list of judgements."""
    ev = [s for s in seen if s.area >= PX and s.logit >= threshold]
    return max(ev, key=lambda s: s.k) if ev else None


# -- arm 6P: the latest sighting judged by one two-view pass, no positions -----------------------------------------

@dataclass
class PairJudgement:
    """One latest sighting judged in one pass's own frame of reference (the sighting's camera at the origin)."""
    status: str                       # "judged", or why not: "no pose", "no depth at the outline", "place behind ..."
    away: bool | None = None
    place: np.ndarray | None = None   # the place in the sighting camera's coordinates, at the pass's scale
    radius_m: float | None = None
    distance_m: float | None = None   # the ray's distance from the place
    T: np.ndarray | None = None       # the latest sighting's camera in the sighting camera's coordinates
    shared: float | None = None       # the pass's share-a-view statistic, recorded, gating nothing

    def record(self) -> dict:
        f = lambda x: None if x is None else [float(v) for v in np.asarray(x, float).reshape(-1)]   # noqa: E731
        return {"status": self.status, "away": self.away, "place_in_sighting_camera": f(self.place),
                "radius_m": self.radius_m, "distance_m": self.distance_m, "shared": self.shared}


def judge_in_pair(rel, outline, K, centre, margin: float = MOVE_M) -> PairJudgement:
    """Arm 6P's judgement of one sighting: `rel` is a `positions.Relative` from the sighting's frame (a) to the latest
    sighting's frame (b); the place is `rel.place` when the source lifted one, else lifted from `outline` with
    `rel.depth_a`; the ray rule is study T's, with the sighting's camera as the world. Never reads a position."""
    from percept.views.positions import lift_in_camera
    T = None if rel is None or rel.T is None else np.asarray(rel.T, float)
    shared = None if rel is None or rel.shared is None else float(rel.shared)
    if T is None or T.shape != (4, 4) or not np.isfinite(T).all():
        return PairJudgement("no pose", shared=shared)
    K = np.asarray(K, float)
    x = rel.place if rel.place is not None else lift_in_camera(outline, rel.depth_a, K)
    if x is None or not np.isfinite(np.asarray(x, float)).all():
        return PairJudgement("no depth at the outline", T=T, shared=shared)
    x = np.asarray(x, float)
    rad = radius_of(float(np.asarray(outline, bool).sum()), x, np.eye(4), K)
    if not rad > 0:
        return PairJudgement("place behind the sighting's camera", place=x, radius_m=rad, T=T, shared=shared)
    d = ray_distance(x, K, T, centre)
    return PairJudgement("judged", bool(d > rad + float(margin)), x, float(rad), float(d), T, shared)


def frames_between(kept, L: int, t: int) -> list[int]:
    """The kept frames strictly after the sighting and before the question, in order: what the watch replays, and n."""
    return sorted(int(f) for f in kept if int(L) < int(f) < int(t))


# -- trackers ------------------------------------------------------------------------------------------------------

class Tracker(Protocol):
    """Anything that follows things from a start frame: given the frames' numbers and JPEG bytes in order (the first
    is the start) and each thing's start mask, returns for each thing one Seen per frame after the first."""
    name: str
    ident: dict

    def track(self, frames: list[int], jpegs: list[bytes], starts: list[np.ndarray]) -> list[list[Seen]]: ...


class Sam21Video:
    """SAM 2.1 large's video predictor, run as study T's runner ran it (`experiments/killcheck_track.Sam21`): one
    state for all things given, prompted with their masks on the first frame, propagated forward under bfloat16
    autocast with the video offloaded to the processor's memory. Several things share one pass of the image encoder
    a frame. Each frame's logit, area and centre are kept, and with `keep_masks` the mask itself, bit-packed."""
    name = "sam2.1-hiera-large"

    def __init__(self, ckpt: str | Path, device: str = "cuda", cfg: str = SAM2_CFG, tmp_root: str | Path | None = None,
                 keep_masks: bool = False):
        from sam2.build_sam import build_sam2_video_predictor
        self.vp = build_sam2_video_predictor(cfg, str(ckpt), device=device)
        self.device, self.tmp_root, self.keep_masks = device, tmp_root, bool(keep_masks)
        self.ident = {"tracker": self.name, "checkpoint": Path(ckpt).name, "config": cfg,
                      "settings": "bf16 autocast, 1,024-pixel input, mask prompt on the first frame, forward only"}

    def track(self, frames: list[int], jpegs: list[bytes], starts: list[np.ndarray]) -> list[list[Seen]]:
        import torch
        out: list[list[Seen]] = [[] for _ in starts]
        if len(jpegs) < 2:
            return out
        tmp = Path(tempfile.mkdtemp(prefix="watch-", dir=self.tmp_root))
        try:
            for k, b in enumerate(jpegs):
                (tmp / f"{k:05d}.jpg").write_bytes(b)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                st = self.vp.init_state(video_path=str(tmp), offload_video_to_cpu=True)
                for j, m in enumerate(starts):
                    self.vp.add_new_mask(st, frame_idx=0, obj_id=j + 1, mask=np.asarray(m, bool))
                for fi, ids, lg in self.vp.propagate_in_video(st, start_frame_idx=0):
                    if fi == 0:
                        continue
                    ms = (lg[:, 0] > 0).cpu().numpy()
                    for kk, oid in enumerate(ids):
                        slot = st["output_dict_per_obj"][st["obj_id_to_idx"][oid]]
                        rec = slot["cond_frame_outputs"].get(fi, slot["non_cond_frame_outputs"].get(fi))
                        if rec is None or "object_score_logits" not in rec:
                            raise RuntimeError(f"frame {fi}: no object_score_logits for object {oid}")
                        out[oid - 1].append(Seen(int(fi), int(frames[fi]),
                                                 float(rec["object_score_logits"].reshape(-1)[0]), *mask_stats(ms[kk]),
                                                 np.packbits(ms[kk]).tobytes() if self.keep_masks else None))
                self.vp.reset_state(st)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return out


class SavedTracks:
    """Study T's saved tracks as a tracker, for parity and card-free use: the records it kept for each thing of the
    track started at frame L (`tmp/s5run/studyt/track/<sequence>.json`, verified against the archive's manifest by
    S5). Which saved thing a start mask is, is found by `mask_of(L, uid)` (the dataset's mask the track was prompted
    with) equalling it; `track` returns the saved records of the frames handed and refuses a frame the track lacks."""
    name = "study T's saved SAM 2.1 tracks"

    def __init__(self, track_file: dict | str | Path, mask_of):
        d = track_file if isinstance(track_file, dict) else json.loads(Path(track_file).read_text())
        self.tracks = {int(tr["key"][0]): tr for tr in d["tracks"] if len(tr["key"]) == 1}
        self.mask_of = mask_of
        self.ident = {"tracker": self.name, "source": "study T's tracks (SAM 2.1 large), as S5 copied and verified them"}

    def uid_of(self, L: int, start: np.ndarray) -> int:
        start = np.asarray(start, bool)
        for u in self.tracks[int(L)]["things"]:
            m = self.mask_of(int(L), int(u))
            if m is not None and np.array_equal(np.asarray(m, bool), start):
                return int(u)
        raise KeyError(f"no saved thing of the track from {L} was prompted with this mask")

    def track(self, frames: list[int], jpegs: list[bytes], starts: list[np.ndarray]) -> list[list[Seen]]:
        tr = self.tracks[int(frames[0])]
        out = []
        for u in (self.uid_of(int(frames[0]), m) for m in starts):
            by = {int(s[1]): s for s in tr["stats"][str(u)]}
            got = []
            for k, f in enumerate(frames[1:], start=1):
                if f not in by:
                    raise KeyError(f"the saved track from {frames[0]} has no record of frame {f}")
                s = by[f]
                got.append(Seen(k, f, float(s[2]), int(s[3]), s[4], s[5]))
            out.append(got)
        return out


# -- the watch over kept features (form C, as the real-time configuration was timed) ---------------------------------

class _Frames:
    """A replay's pictures as SAM 2.1's state holds them, made only when asked (the sighting's frame, and a miss)."""

    def __init__(self, owner, jpegs):
        self.owner, self.jpegs = owner, jpegs

    def __len__(self):
        return len(self.jpegs)

    def __getitem__(self, k):
        return self.owner.tensor(self.jpegs[k])


def same_tensors(a, b) -> bool:
    """Two lists of tensors equal bit for bit, in shape, type and device."""
    import torch
    return len(a) == len(b) and all(isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)
                                    and x.shape == y.shape and x.dtype == y.dtype and x.device == y.device
                                    and bool(torch.equal(x, y)) for x, y in zip(a, b))


class OnePosEnc:
    """One copy of SAM 2.1's positional encodings for every kept frame (docs/s4-realtime.md, "The fit at the full
    replay window").

    SAM 2.1's image encoder returns with each frame's features a positional encoding for each of its three levels,
    which depends on the image's size alone: 46.1 MB of the 56.6 MB a kept frame holds on the card, the same for every
    frame. `share` gives a frame the first frame's tensors in place of its own only where its own equal them bit for
    bit (in shape, type, device and every value); one that differs keeps its own, counted as `unshared`. What a replay
    reads is therefore bitwise what it read before. `intact` holds the copy to a pristine clone taken with it, so a
    reader writing into the shared copy is caught (its owner then drops every kept feature, and sharing stops,
    counted as `share_broken`). Off (`on=False`) it leaves every frame its own, as before."""

    def __init__(self, on: bool = True):
        import threading
        self.on, self.copy, self.pristine = bool(on), None, None
        self.lock = threading.Lock()
        self.counts = {"shared": 0, "unshared": 0, "share_broken": 0}

    def share(self, bo):
        """Called with a frame's encoder output before any replay can read it; returns the copy the frame now
        holds (None when it keeps its own), so its owner can refuse to keep a frame whose copy broke meanwhile."""
        pe = bo.get("vision_pos_enc") if isinstance(bo, dict) else None
        if not self.on or not isinstance(pe, (list, tuple)) or not pe:
            return None
        with self.lock:
            if self.copy is None:
                self.copy, self.pristine = list(pe), [p.clone() for p in pe]
            elif same_tensors(pe, self.copy):
                bo["vision_pos_enc"] = list(self.copy)
            else:
                self.counts["unshared"] += 1
                return None
            self.counts["shared"] += 1
            return self.copy

    def intact(self) -> bool:
        with self.lock:
            return self.copy is None or same_tensors(self.copy, self.pristine)

    def drop(self) -> None:
        """Forget the copy (with the kept features it serves); the next frame's becomes the copy."""
        with self.lock:
            self.copy, self.pristine = None, None

    def stop(self) -> None:
        with self.lock:
            self.on, self.copy, self.pristine = False, None, None
            self.counts["share_broken"] += 1


def kept_bytes(feats: dict) -> int:
    """Bytes the kept features hold, each storage counted once (so a shared copy counts once)."""
    import torch
    seen: dict[int, int] = {}

    def walk(x):
        if isinstance(x, torch.Tensor):
            s = x.untyped_storage()
            seen[s.data_ptr()] = s.nbytes()
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    walk(feats)
    return sum(seen.values())


def make_cached(base):
    """`Sam21Cached`, a subclass of the package's `Sam21Video` made at run time (the package imports SAM 2.1 lazily).

    Each kept frame's image features are computed once (`encode`, called as the frame is written to the store, or on
    a replay's first need of it, counted in `misses`) and handed to SAM 2.1's state for every later replay through
    that frame, in place of the frame loader's pictures; the tracking itself is `Sam21Video`'s. Moved from
    experiments/s4_live.py, where S4 timed it. Since 24 November the kept frames hold one copy of the positional
    encodings (`OnePosEnc`, `share_pos_enc`; off keeps each frame's own, as S4 timed it): no number changes, and a
    replay that wrote into the shared copy is refused, with every kept feature dropped and sharing stopped."""
    import io
    import threading

    import torch

    from percept.views import adt

    class Sam21Cached(base):
        name = "sam2.1-hiera-large, image features kept at write time"

        def __init__(self, ckpt, device="cuda", share_pos_enc: bool = True):
            super().__init__(ckpt, device)
            self.feats: dict = {}
            self.lock = threading.Lock()
            self.mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32)[:, None, None]
            self.std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32)[:, None, None]
            self.placeholder = torch.zeros(1, 3, 1, 1, device=device)
            self.misses = 0
            self.pos_enc = OnePosEnc(share_pos_enc)
            self.ident = dict(self.ident) | {"form": "C: the image encoder's output kept from the write, per kept frame",
                                             "positional_encodings": "one copy for every kept frame, checked bitwise"
                                             if share_pos_enc else "each kept frame's own"}

        def tensor(self, jpeg: bytes):
            """SAM 2.1's own preprocessing of one JPEG (`load_video_frames_from_jpg_images`, offloaded to the
            processor): resized to the model's size, scaled to [0, 1], float32, normalised."""
            from sam2.utils.misc import _load_img_as_tensor
            img = _load_img_as_tensor(io.BytesIO(jpeg), self.vp.image_size)[0].to(torch.float32)
            return (img - self.mean) / self.std

        def encode(self, frame: int, jpeg: bytes) -> None:
            img = self.tensor(jpeg).to(self.device).float().unsqueeze(0)
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                bo = self.vp.forward_image(img)
            got = self.pos_enc.share(bo)                       # before any replay can see the frame
            with self.lock:
                if got is None or self.pos_enc.on:             # not a copy found written into meanwhile
                    self.feats[int(frame)] = bo

        def forget(self) -> None:
            with self.lock:
                self.feats = {}
                self.pos_enc.drop()

        def check_pos_enc(self) -> None:
            """After a replay: a shared copy written into is refused, every kept feature dropped and sharing stopped,
            so no later replay reads it (frames are encoded again on need, each keeping its own)."""
            with self.lock:
                if self.pos_enc.intact():
                    return
                self.feats = {}
                self.pos_enc.stop()
            raise RuntimeError("the replay wrote into the kept frames' shared positional encodings: its numbers may "
                               "differ from each frame's own copies', so it is refused; every kept feature dropped "
                               "and sharing stopped")

        def track(self, frames, jpegs, starts):
            import sam2.sam2_video_predictor as SVP
            from percept.views.watch import Seen, mask_stats
            out = [[] for _ in starts]
            if len(jpegs) < 2:
                return out
            with self.lock:
                have = {k: self.feats.get(int(f)) for k, f in enumerate(frames) if k}
            for k, bo in list(have.items()):                  # a frame not encoded yet is encoded here, counted
                if bo is None:
                    self.misses += 1
                    self.encode(int(frames[k]), jpegs[k])
                    have[k] = self.feats[int(frames[k])]
            real = SVP.load_video_frames
            SVP.load_video_frames = lambda **kw: (_Frames(self, jpegs), adt.SIZE, adt.SIZE)
            try:
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    st = self.vp.init_state(video_path="kept-features", offload_video_to_cpu=True)
                    cache = dict(st["cached_features"])          # the sighting's frame, encoded by init_state
                    for k, bo in have.items():
                        cache[k] = (self.placeholder, bo)
                    st["cached_features"] = cache
                    for j, m in enumerate(starts):
                        self.vp.add_new_mask(st, frame_idx=0, obj_id=j + 1, mask=np.asarray(m, bool))
                    for fi, ids, lg in self.vp.propagate_in_video(st, start_frame_idx=0):
                        if fi == 0:
                            continue
                        if st["cached_features"] is not cache:
                            raise RuntimeError(f"frame {fi}: a kept feature was missed and the cache replaced")
                        ms = (lg[:, 0] > 0).cpu().numpy()
                        for kk, oid in enumerate(ids):
                            slot = st["output_dict_per_obj"][st["obj_id_to_idx"][oid]]
                            rec = slot["cond_frame_outputs"].get(fi, slot["non_cond_frame_outputs"].get(fi))
                            out[oid - 1].append(Seen(int(fi), int(frames[fi]),
                                                     float(rec["object_score_logits"].reshape(-1)[0]),
                                                     *mask_stats(ms[kk])))
                    self.vp.reset_state(st)
            finally:
                SVP.load_video_frames = real
            self.check_pos_enc()
            return out

    return Sam21Cached


# -- the watch -----------------------------------------------------------------------------------------------------

@dataclass
class Watched:
    status: str                       # "watched", or why there was no watch
    n: int                            # kept frames strictly between the sighting and the question
    state: str | None = None          # "away", "place" or None (never sighted)
    latest: int | None = None         # the latest sighting's frame
    sightings: int = 0
    radius_m: float | None = None
    threshold: float | None = None
    seen: list = field(default_factory=list)
    seconds: float = 0.0
    judged_by: str = "the ray rule, the dataset's positions (arm 6)"
    pair: dict | None = None          # 6P: the pass's judgement of the latest sighting
    pair_seconds: float = 0.0

    @property
    def gone(self) -> bool:
        return self.state == "away"

    def record(self) -> dict:
        return {"status": self.status, "n_between": int(self.n), "state": self.state, "latest_sighting": self.latest,
                "sightings": int(self.sightings), "radius_m": self.radius_m, "threshold": self.threshold,
                "tracked_frames": len(self.seen), "judged_by": self.judged_by} | (
            {} if self.pair is None else {"pair": self.pair, "pair_seconds": self.pair_seconds})


JUDGED_6P = "6P: one two-view pass between the sighting and the latest sighting, no positions"


class Watch:
    """The replay at the question. `jpeg_of(frame) -> bytes or None` reads the camera's own picture of the sighting's
    frame when the store does not keep it (the dataset's sighting falls between kept frames); without it the
    sighting's frame is encoded at JPEG quality 95. With `positions` (a source with `relative(a, b, camera)`, in the
    system `positions.PairPositions` on the comparison's own two-view model) the watch is arm 6P (`watch_pair`) and
    reads no position; without, it is arm 6 (`watch`, the ray rule on the dataset's positions)."""

    def __init__(self, tracker: Tracker, jpeg_of=None, positions=None, stride: int = 1):
        if int(stride) < 1:
            raise ValueError("the replay's stride is a whole number of kept frames, at least 1")
        self.tracker, self.jpeg_of, self.positions, self.stride = tracker, jpeg_of, positions, int(stride)
        self.ident = getattr(tracker, "ident", {"tracker": getattr(tracker, "name", "?")}) | (
            {"judged_by": "the ray rule, the dataset's positions (arm 6)"} if positions is None else
            {"judged_by": JUDGED_6P, "positions": getattr(positions, "declared", {"source": "?"})}) | (
            {} if self.stride == 1 else {"stride": f"one kept frame in {self.stride} after the sighting, the first first"})

    def first_jpeg(self, store, sighting: Sighting) -> bytes:
        L = int(sighting.frame.index)
        if L in store.jpeg:
            return store.jpeg[L]
        got = None if self.jpeg_of is None else self.jpeg_of(L)
        return got if got is not None else _jpeg_of(sighting.frame.rgb)

    def replay(self, store, sighting: Sighting, t: int) -> tuple[list[int], list[Seen], float]:
        """The tracker handed the sighting's frame, then every `stride`-th kept frame after it before t (the first
        among them), and what it saw on each. The route's count is every kept frame between, whatever the stride."""
        L = int(sighting.frame.index)
        between = frames_between(store.jpeg, L, t)[::self.stride]
        frames = [L] + between
        jpegs = [self.first_jpeg(store, sighting)] + [store.jpeg[f] for f in between]
        t0 = time.perf_counter()
        seen = self.tracker.track(frames, jpegs, [sighting.outline])[0] if between else []
        return frames, seen, time.perf_counter() - t0

    def watch(self, store, sighting: Sighting | None, t: int, place, poses, K, threshold: float) -> Watched:
        if sighting is None:
            return Watched("no sighting", 0)
        L = int(sighting.frame.index)
        n = len(frames_between(store.jpeg, L, t))
        if place is None or not np.isfinite(np.asarray(place, float)).all():
            return Watched("no place", n)
        rad = radius_of(float(np.asarray(sighting.outline, bool).sum()), place, poses.at(L), K)
        if not rad > 0:
            return Watched("place behind the sighting's camera", n, radius_m=rad)
        _, seen, sec = self.replay(store, sighting, t)
        away = away_of(seen, place, rad, K, poses)
        state, latest, ns = state_of(seen, away, threshold)
        return Watched("watched", n, state, latest, ns, rad, float(threshold), seen, sec)

    def watch_pair(self, store, sighting: Sighting | None, t: int, camera, threshold: float) -> Watched:
        """Arm 6P: the replay, then one pass on (the sighting's picture, the latest sighting's picture) that judges the
        latest sighting. No sighting at the threshold: state None (not gone), and no pass is run. A pass that gives no
        pose or no place: the fixed call "not gone", its reason the status."""
        if self.positions is None:
            raise ValueError("arm 6P needs a positions source (a two-view pair)")
        if sighting is None:
            return Watched("no sighting", 0, judged_by=JUDGED_6P)
        L = int(sighting.frame.index)
        _, seen, sec = self.replay(store, sighting, t)
        n = len(frames_between(store.jpeg, L, t))
        s = latest_sighting(seen, threshold)
        ns = sum(1 for x in seen if x.area >= PX and x.logit >= threshold)
        if s is None:
            return Watched("watched", n, None, None, 0, None, float(threshold), seen, sec, JUDGED_6P)
        if getattr(self.positions, "needs_pixels", True):
            a = Frame(L, _jpeg_rgb(self.first_jpeg(store, sighting)))
            b = Frame(int(s.frame), _jpeg_rgb(store.jpeg[int(s.frame)]))
        else:                                                   # a saved source reads the frames' numbers only
            a, b = Frame(L, None), Frame(int(s.frame), None)
        t0 = time.perf_counter()
        rel = self.positions.relative(a, b, camera)
        j = judge_in_pair(rel, sighting.outline, np.asarray(camera.K, float), (s.cx, s.cy))
        dt = time.perf_counter() - t0
        if j.status != "judged":
            return Watched(j.status, n, None, int(s.frame), ns, j.radius_m, float(threshold), seen, sec, JUDGED_6P,
                           j.record(), dt)
        return Watched("watched", n, "away" if j.away else "place", int(s.frame), ns, j.radius_m, float(threshold),
                       seen, sec, JUDGED_6P, j.record(), dt)


# -- the rule that routes a question -------------------------------------------------------------------------------

BEYOND_LIMIT = "comparison: beyond the replay limit"


def route(n: int | None, k: int, limit: int | None = None) -> str:
    """Where G(k) sends a question with n kept frames strictly between the sighting and it (every kept frame
    counted, whatever the watch's stride): no sighting, or fewer than k, to the comparison; more than `limit` (the
    replay limit, where one is set) to the comparison; otherwise to the watch."""
    if n is None:
        return "comparison: no sighting"
    if n < k:
        return "comparison"
    if limit is not None and n > limit:
        return BEYOND_LIMIT
    return "watch"


class Routed:
    """G(k): fewer than k kept frames strictly between the sighting and the question, the comparison's answer;
    otherwise the watch's (gone when its latest sighting was away). A question without a sighting goes to the
    comparison, and so does one with more than `limit` kept frames between, where a replay limit is set (the
    real-time configuration's 342: a longer replay would not finish within the answer bar). Under the ray rule (arm
    6) the watch reads the place the comparison's place lookup lifts, the sighting, the poses and the calibration's
    `extra["watch_threshold"]`; as arm 6P it reads the sighting and the threshold only, and the comparison may use
    any lookup (step S3's walk on the pair's own poses among them)."""

    def __init__(self, compare: MemoryOfViews, watch: Watch, k: int = K_CHOSEN, limit: int | None = None):
        if watch.positions is None and not hasattr(compare.lookup, "place"):
            raise ValueError("the ray rule's watch needs the place a place lookup lifts")
        self.compare, self.watch_part, self.k = compare, watch, int(k)
        self.limit = None if limit is None else int(limit)
        self.name = f"G({self.k}): {compare.name} | watch {getattr(watch.tracker, 'name', '?')}"

    def router(self, n: int | None, route: str) -> dict:
        lim = {} if self.limit is None else {
            "limit": self.limit, "beyond_the_limit": f"more than {self.limit} kept frames between -> the comparison"}
        return {"rule": f"G({self.k}): fewer than {self.k} kept frames between the sighting and the question -> "
                        "the comparison; otherwise the watch", "k": self.k, "n_between": n, "route": route,
                "watch": self.watch_part.ident} | lim

    def answer(self, store, query: Query, help: Help, cal: Calibration, qvec=None) -> Answer:
        sighting = help.need("sighting", "the router")
        t = int(query.frame.index)
        n = None if sighting is None else len(frames_between(store.jpeg, int(sighting.frame.index), t))
        where = route(n, self.k, self.limit)
        if where != "watch":
            ans = self.compare.answer(store, query, help, cal, qvec)
            ans.manifest["router"] = self.router(n, where)
            return ans
        if "watch_threshold" not in cal.extra:
            raise MissingHelp("the watch needs a fitted logit threshold in the calibration (with_watch)")
        sec, t0 = {}, time.perf_counter()
        if self.watch_part.positions is not None:              # arm 6P: no place lookup, no positions
            w = self.watch_part.watch_pair(store, sighting, t, query.camera, float(cal.extra["watch_threshold"]))
            sec["pair"] = w.pair_seconds
        else:
            place = self.compare.lookup.place(query, help, cal)
            sec["place"] = time.perf_counter() - t0
            poses = help.need("poses", "the watch")
            w = self.watch_part.watch(store, sighting, t, place, poses, np.asarray(query.camera.K, float),
                                      float(cal.extra["watch_threshold"]))
        sec["watch"] = w.seconds
        basis = "watching" if w.status == "watched" else FALLBACK + w.status
        man = self.compare.manifest(store, query, help, cal) | {"router": self.router(n, "watch")}
        return Answer(query.id, t, w.gone, basis, None, w.record(), man, sec)


# -- the watch's calibration ---------------------------------------------------------------------------------------

def watch_calibration_path():
    from percept.views import adt
    return adt.RECORDS / WATCH_CALIBRATION_NAME


def with_watch(cal: Calibration, wcals: dict, unit: str) -> Calibration:
    """The calibration a row of `unit` is answered under, with the watch's logit threshold fitted on the half the
    unit is not in (as `run.calibration_for` does for the comparison)."""
    from percept.views import adt
    f = 1 - adt.unit_folds()[unit]
    c = wcals["halves"][str(f)]
    return dataclasses.replace(cal, extra=dict(cal.extra) | {
        "watch_threshold": float(c["threshold"]), "watch_fitted_on": f"half {f}, w1, {wcals['evidence']}"})


def saved_states(tracks_dir: str | Path, places: np.ndarray, rows=None, thresholds=S_GRID) -> dict:
    """Arm 6's candidate calls on the development rows from study T's saved tracks, computed by this module's own
    watch (the ray rule and the belief), with the system's place for each row (`places`, one a row, NaN where none).
    Returns {"gone": (len(thresholds), n) bool, "n_between": (n,) int, "status": [..]}."""
    from percept.views import adt
    rs = adt.rows() if rows is None else rows
    n = len(rs)
    gone, nb, status = np.zeros((len(thresholds), n), bool), np.zeros(n, int), [""] * n
    by_seq: dict = {}
    for i, r in enumerate(rs):
        by_seq.setdefault(r["seq"], []).append(i)
    for seq, idx in sorted(by_seq.items()):
        U = adt.Unit(seq)
        T = SavedTracks(Path(tracks_dir) / f"{seq}.json", U.adt_mask)
        K = np.asarray(U.camera.K, float)
        for i in idx:
            r = rs[i]
            L, t, uid = int(r["L"]), int(r["t"]), int(r["uid"])
            between = frames_between(U.kept, L, t)
            nb[i] = len(between)
            p = np.asarray(places[i], float)
            mk = U.adt_mask(L, uid)
            if mk is None or not np.isfinite(p).all():
                status[i] = "no sighting" if mk is None else "no place"
                continue
            poses = U.poses([L] + between)
            rad = radius_of(float(mk.sum()), p, poses.at(L), K)
            if not rad > 0:
                status[i] = "place behind the sighting's camera"
                continue
            seen = T.track([L] + between, [b""] * (len(between) + 1), [mk])[0] if between else []
            gone[:, i] = gone_by_threshold(seen, away_of(seen, p, rad, K, poses), thresholds)
            status[i] = "watched"
        del U, T
    return {"gone": gone, "n_between": nb, "status": status}


def fit_watch_calibration(gone: np.ndarray, evidence: str, thresholds=S_GRID) -> dict:
    """Each half's logit threshold, fitted on balanced J under w1 over that half's rows (the instrument's Arm, the
    first best on the grid), from arm 6's candidate calls (`saved_states`)."""
    from percept.views import adt, score as SC
    rs = adt.rows()
    sc = adt.scoring(rs)
    arm = SC.Arm({f: gone for f in (0, 1)}, sc.unit, sc.label, sc.fold, sc.w1, len(sc.unit_names))
    return {"what": "the watch's logit threshold for each fitting half on Aria Digital Twin's development rows under "
                    "w1 (the first best on study T's grid); a row is answered under the threshold its own half did not fit",
            "weighting": "w1 (study V's committed overlap weights)", "thresholds": list(thresholds), "evidence": evidence,
            "halves": {str(f): {"q": int(arm.points[f]["q"]), "threshold": float(thresholds[arm.points[f]["q"]]),
                                "train_J": float(arm.points[f]["train_J"])} for f in (0, 1)},
            "J_w1_cross_fitted": arm.J()}


# -- on Aria Digital Twin's development rows -----------------------------------------------------------------------

def saved_tracks_dir() -> Path:
    from percept.views import adt
    return adt.ROOT / "tmp" / "s5run" / "studyt" / "track"


def load_calibration(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or watch_calibration_path()).read_text())


def routed_for_adt(compare: MemoryOfViews, U, k: int, tracker: str = "sam21", device: str = "cuda",
                   sam_ckpt: str | Path | None = None, positions=None, stride: int = 1, limit: int | None = None,
                   tracks: str | Path | None = None) -> Routed:
    """G(k) on one sequence's extraction: the watch reads the camera's own picture of the sighting's frame
    (`U.jpeg`) and tracks with SAM 2.1 (`sam21`), SAM 2.1 over image features kept once a kept frame and reused by
    every later replay (`cached`, the form the real-time configuration was timed in: `make_cached`), or saved tracks
    (`saved`, no card: study T's, or the file `tracks`). With `positions` (a pair source) the watch is arm 6P. The
    watch replays every `stride`-th kept frame; beyond `limit` kept frames the comparison answers."""
    if tracker == "saved":
        tr = SavedTracks(tracks or saved_tracks_dir() / f"{U.dir.name}.json", U.adt_mask)
    elif tracker in ("sam21", "cached"):
        if sam_ckpt is None:
            raise ValueError("the SAM 2.1 watch needs its checkpoint (sam_ckpt)")
        tr = Sam21Video(sam_ckpt, device) if tracker == "sam21" else make_cached(Sam21Video)(sam_ckpt, device)
    else:
        raise ValueError("tracker is 'sam21', 'cached' or 'saved'")
    return Routed(compare, Watch(tr, jpeg_of=U.jpeg, positions=positions, stride=stride), k, limit)


def calibrate(out: str | Path | None = None) -> dict:
    """The watch's calibration record from study T's saved tracks, judged against the place the executed program
    lifted for each row (`runs/views/exec`, `place/X`), written to `experiments/views_watch_calibration.json`."""
    from percept.views import adt, execute_summary as ES
    rs = adt.rows()
    E, _ = ES.load((ES.EXEC / "first", ES.EXEC / "second"), rs)
    got = saved_states(saved_tracks_dir(), E["place/X"], rs)
    rec = fit_watch_calibration(got["gone"], "study T's saved SAM 2.1 tracks, judged by this module against the "
                                "executed program's place (runs/views/exec, place/X)")
    rec["rows"], rec["rows_watched"] = len(rs), int(sum(s == "watched" for s in got["status"]))
    path = Path(out or watch_calibration_path())
    path.write_text(json.dumps(rec, indent=1))
    return rec


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m percept.views watch", description="the watch and the rule G(k)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("calibrate")
    p.add_argument("--out", default=None)
    p = sub.add_parser("answer", description="G(k) in a configuration (config.py; default realtime, live on a card). "
                                             "`--configuration earlier` is the dataset's positions on study T's saved "
                                             "tracks, card-free, with G(2) unless --k is given")
    p.add_argument("seq")
    from percept.views import config as CF
    CF.add_args(p, calibrations=True)
    p.add_argument("--config", default="place+pair")
    p.add_argument("--models", default=None, choices=("saved", "live"),
                   help="default: live where the configuration has own positions, saved otherwise")
    p.add_argument("--sam", default=None, help="the watch's SAM 2.1 checkpoint (default: its pinned file in the weights folder)")
    p.add_argument("--stores", default=None)
    p.add_argument("--rows", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "calibrate":
        rec = calibrate(a.out)
        print(json.dumps(rec["halves"]), "J (w1, cross-fitted):", round(rec["J_w1_cross_fitted"], 4))
    else:
        from percept.views import run
        rows = [int(x) for x in a.rows.split(",") if x] or None
        from percept.views import weights as WG
        c = CF.from_args(a)
        if c.k is None:                                     # the watch's command always routes
            c = CF.override(c, k=K_CHOSEN)
        c = CF.with_calibration_files(c, a.cals, a.watch_cals)    # files given: recorded as overrides
        cals, wcals = None, None                                  # read by answer_adt, as needed
        sam = a.sam or (None if c.tracker == "saved" else str(WG.checkpoint(WG.SAM21)))
        got = run.answer_adt(a.seq, a.config, rows, cals, a.models or ("live" if c.positions == "own" else "saved"),
                             a.stores, a.device, sam_ckpt=sam, watch_cals=wcals, configuration=c)
        Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in got))
        print(f"{len(got)} answers: {sum(x['gone'] for x in got)} gone, "
              f"{sum(x['manifest']['router']['route'] == 'watch' for x in got)} by the watch; wrote {a.out}")
