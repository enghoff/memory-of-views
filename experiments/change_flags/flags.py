"""Causal per-thing change flags from off-the-shelf parts (docs/change-flags-study.md).

The system under test and its scoring pass, on ObChange's recordings once
extracted by bag.py:

- `front`: SAM 2.1 small's automatic masks on every sampled frame (the
  study's things), each with its points in the map frame from the
  registered depth and the frame's pose;
- `score`: for each frame of a revisit recording, its footprints (its own
  things, and the memory's things expected in view) and, per footprint, the
  three arms' raw scores and their diagnostics, against a memory that is
  either another recording (`cross`: visit i, scored at visit j) or the
  same recording's frames at least GAP seconds old (`still`).

Thresholds, units and readings are scripts of their own (truth.py,
readings.py); nothing here reads a label.

    python experiments/change_flags/flags.py front <room> <scene> [--device D]
    python experiments/change_flags/flags.py score <room> <scene_j> --mode cross --memory <scene_i>
    python experiments/change_flags/flags.py score <room> <scene_j> --mode still
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OBC = Path(os.environ.get("OBC_DATA", ROOT / "data" / "real" / "obchange"))
FRAMES = OBC / "frames"
OUT = Path(os.environ.get("OBC_OUT", ROOT / "runs" / "change_flags"))

# --- settings, frozen with the code (docs/change-flags-study.md, "The system under test") ---
SAM_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
SAM_CKPT = Path(os.environ.get("SAM_CKPT", ROOT / "data" / "models" / "sam2.1_hiera_small.pt"))
MIN_AREA, MAX_AREA, MAX_THINGS = 0.0003, 0.15, 40
DEPTH_MIN, DEPTH_MAX = 0.3, 4.0          # metres
VALID_SHARE = 0.5                        # a thing needs valid depth on half its pixels
THING_POINTS = 600
LINK = 0.05                              # memory things: centroids linked within 5 cm
VOXEL = 0.01
MEM_POINTS = 1500                        # a memory thing's pooled points, at most
VIS_POINTS = 200                         # points used for the visibility tests
BORDER = 8                               # pixels
HIDDEN_TOL = 0.05                        # "not hidden": observed depth >= predicted - 5 cm
SEEN_SHARE = 0.5
DILATE = 3
PAD = 0.15                               # crop padding
SIDE = 224
GRID = SIDE // 14
COVER_MIN = 0.4                          # arm (b)'s warp coverage, else (a) stands in
SEE_THROUGH = 0.03                       # presence: depth beyond by max(3 cm, 2% of depth)
SEE_THROUGH_REL = 0.02
LOG_DIST_DEG = 30.0                      # arm (b)'s view distance: degrees per factor e of range
GAP = 3.0                                # still mode: memory at least 3 s old
EDGE_STEP = 0.05                         # presence ignores pixels within EDGE_PX of a depth step over 5 cm
EDGE_PX = 2
PRESENCE_MIN_PTS = 10


# ----------------------------------------------------------------------------- recordings

class Recording:
    """An extracted recording: frames, intrinsics, poses; images loaded on demand and cached."""

    def __init__(self, room: str, scene: int):
        self.room, self.scene = room, scene
        self.dir = FRAMES / room / f"scene{scene}"
        meta = json.loads((self.dir / "frames.json").read_text())
        K = meta["info"]["K"]
        self.K = np.array(K, float).reshape(3, 3)
        self.frames = [f for f in meta["frames"] if f.get("pose") is not None]
        self.t = np.array([f["t"] for f in self.frames])
        self.T = np.array([f["pose"] for f in self.frames])          # cam -> map
        self.Tinv = np.linalg.inv(self.T)
        self.C = self.T[:, :3, 3]
        self._rgb, self._depth = {}, {}

    def __len__(self):
        return len(self.frames)

    def rgb(self, k: int) -> np.ndarray:
        if k not in self._rgb:
            import cv2
            self._rgb[k] = cv2.imread(str(self.dir / "rgb" / f"{self.frames[k]['i']:05d}.jpg"))[..., ::-1].copy()
        return self._rgb[k]

    def depth(self, k: int) -> np.ndarray:
        """Metres, 0 where invalid or outside DEPTH_MIN..DEPTH_MAX."""
        if k not in self._depth:
            import cv2
            d = cv2.imread(str(self.dir / "depth" / f"{self.frames[k]['i']:05d}.png"), cv2.IMREAD_UNCHANGED)
            d = d.astype(np.float32) / 1000.0
            d[(d < DEPTH_MIN) | (d > DEPTH_MAX)] = 0
            self._depth[k] = d
        return self._depth[k]

    def depth_stack(self) -> np.ndarray:
        """Every frame's depth at half resolution (every second pixel), float16 metres, for the
        visibility tests run against many frames at once."""
        if getattr(self, "_stack", None) is None:
            import cv2
            st = np.zeros((len(self), 240, 320), np.float16)
            for k in range(len(self)):
                d = cv2.imread(str(self.dir / "depth" / f"{self.frames[k]['i']:05d}.png"), cv2.IMREAD_UNCHANGED)
                d = d[::2, ::2].astype(np.float32) / 1000.0
                d[(d < DEPTH_MIN) | (d > DEPTH_MAX)] = 0
                st[k] = d
            self._stack = st
        return self._stack


def depth_edges(rec: "Recording", k: int) -> np.ndarray:
    """Pixels within EDGE_PX of a depth step over EDGE_STEP (or of invalid depth), cached per frame."""
    import cv2
    cache = rec.__dict__.setdefault("_edges", {})
    if k not in cache:
        if len(cache) > 200:
            cache.clear()
        d = rec.depth(k)
        size = 2 * EDGE_PX + 1
        ker = np.ones((size, size), np.uint8)
        big = np.where(d > 0, d, 0).astype(np.float32)
        hi = cv2.dilate(big, ker)
        lo = cv2.erode(np.where(d > 0, d, 1e3).astype(np.float32), ker)
        cache[k] = (hi - lo > EDGE_STEP) | (cv2.dilate((d <= 0).astype(np.uint8), ker) > 0)
    return cache[k]


def seen_frames(P: np.ndarray, rec: "Recording", frames: np.ndarray, hw=(480, 640)) -> np.ndarray:
    """For each frame in `frames`, whether the place P was seen there: at least SEEN_SHARE of its
    points inside (BORDER from the edge) and, of those with valid depth, at least SEEN_SHARE not
    hidden (observed depth >= predicted - HIDDEN_TOL). Vectorised over frames, on the half-resolution
    depth stack."""
    frames = np.asarray(frames, int)
    if len(frames) == 0 or len(P) == 0:
        return np.zeros(len(frames), bool)
    Ti = rec.Tinv[frames]                                       # (M, 4, 4)
    c = np.einsum("mij,nj->mni", Ti[:, :3, :3], P) + Ti[:, None, :3, 3]
    z = c[..., 2]
    zs = np.where(z > 1e-6, z, np.nan)
    u = rec.K[0, 0] * c[..., 0] / zs + rec.K[0, 2]
    v = rec.K[1, 1] * c[..., 1] / zs + rec.K[1, 2]
    h, w = hw
    inside = (z > 0) & (u >= BORDER) & (u < w - BORDER) & (v >= BORDER) & (v < h - BORDER)
    s_in = inside.mean(1)
    st = rec.depth_stack()
    ui = np.where(inside, u, 0).astype(int) // 2
    vi = np.where(inside, v, 0).astype(int) // 2
    obs = st[frames[:, None], vi, ui].astype(np.float32)
    valid = inside & (obs > 0)
    nh = valid & (obs >= z - HIDDEN_TOL)
    nv = valid.sum(1)
    s_nh = np.where(nv > 0, nh.sum(1) / np.maximum(nv, 1), 0.0)
    return (s_in >= SEEN_SHARE) & (s_nh >= SEEN_SHARE)


def backproject(depth: np.ndarray, ys: np.ndarray, xs: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    z = depth[ys, xs]
    x = (xs - K[0, 2]) / K[0, 0] * z
    y = (ys - K[1, 2]) / K[1, 1] * z
    p = np.stack([x, y, z], 1)
    return p @ T[:3, :3].T + T[:3, 3]


def project(P: np.ndarray, Tinv: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c = P @ Tinv[:3, :3].T + Tinv[:3, 3]
    z = c[:, 2]
    zs = np.where(z > 1e-6, z, np.nan)
    u = K[0, 0] * c[:, 0] / zs + K[0, 2]
    v = K[1, 1] * c[:, 1] / zs + K[1, 2]
    return u, v, z


def visibility(P: np.ndarray, rec: Recording, k: int, hw=(480, 640)) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """(share inside, share not hidden among inside with valid depth, u, v, z) of points P in frame k."""
    u, v, z = project(P, rec.Tinv[k], rec.K)
    h, w = hw
    inside = (z > 0) & (u >= BORDER) & (u < w - BORDER) & (v >= BORDER) & (v < h - BORDER)
    n_in = inside.sum()
    if n_in == 0:
        return 0.0, 0.0, u, v, z
    d = rec.depth(k)
    ui, vi = u[inside].astype(int), v[inside].astype(int)
    obs = d[vi, ui]
    valid = obs > 0
    if valid.sum() == 0:
        return n_in / len(P), 0.0, u, v, z
    nh = (obs[valid] >= z[inside][valid] - HIDDEN_TOL).mean()
    return n_in / len(P), float(nh), u, v, z


def seen_in(P: np.ndarray, rec: Recording, k: int) -> bool:
    s_in, s_nh, *_ = visibility(P, rec, k)
    return s_in >= SEEN_SHARE and s_nh >= SEEN_SHARE


def raster(u: np.ndarray, v: np.ndarray, hw=(480, 640), dilate=DILATE) -> np.ndarray:
    import cv2
    m = np.zeros(hw, np.uint8)
    ok = np.isfinite(u) & np.isfinite(v)
    ui, vi = u[ok].astype(int), v[ok].astype(int)
    keep = (ui >= 0) & (ui < hw[1]) & (vi >= 0) & (vi < hw[0])
    m[vi[keep], ui[keep]] = 1
    if dilate:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
        m = cv2.dilate(m, k)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return m.astype(bool)


def voxel(P: np.ndarray, size=VOXEL, cap=None, seed=0) -> np.ndarray:
    if len(P) == 0:
        return P
    key = np.floor(P / size).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    Q = P[np.sort(idx)]
    if cap and len(Q) > cap:
        Q = Q[np.random.default_rng(seed).choice(len(Q), cap, replace=False)]
    return Q


def sub(P: np.ndarray, n: int, seed=0) -> np.ndarray:
    if len(P) <= n:
        return P
    return P[np.random.default_rng(seed).choice(len(P), n, replace=False)]


# ----------------------------------------------------------------------------- the front end

def _device():
    import torch
    want = os.environ.get("PERCEPT_DEVICE")
    if want:
        return want
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def things_from_masks(masks: list[dict], depth: np.ndarray, rec: Recording, k: int) -> list[dict]:
    """The study's things from SAM's automatic masks: area in [MIN_AREA, MAX_AREA] of the image,
    best first, none more than half inside one kept, at most MAX_THINGS, valid depth on half."""
    h, w = depth.shape
    n = h * w
    kept, out = [], []
    for m in sorted(masks, key=lambda m: -m["predicted_iou"] * m["stability_score"]):
        seg = m["segmentation"]
        a = seg.sum()
        if not (MIN_AREA <= a / n <= MAX_AREA):
            continue
        if any((seg & q).sum() > 0.5 * min(a, q.sum()) for q in kept):
            continue
        ys, xs = np.nonzero(seg)
        valid = depth[ys, xs] > 0
        if valid.mean() < VALID_SHARE:
            continue
        kept.append(seg)
        ys, xs = ys[valid], xs[valid]
        sel = np.linspace(0, len(ys) - 1, min(THING_POINTS, len(ys))).astype(int)
        P = backproject(depth, ys[sel], xs[sel], rec.K, rec.T[k]).astype(np.float32)
        out.append({"mask": zlib.compress(np.packbits(seg).tobytes(), 1), "area": int(a), "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                    "pts": P, "c": np.median(P, 0)})
        if len(out) >= MAX_THINGS:
            break
    return out


def front(room: str, scene: int, device: str | None = None) -> Path:
    import torch
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    rec = Recording(room, scene)
    out = OUT / "front" / room / f"scene{scene}.pkl"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    device = device or _device()
    model = build_sam2(SAM_CFG, str(SAM_CKPT), device=device)
    pps = int(os.environ.get("OBC_SMOKE_PPS", 32))          # a smoke test's coarser grid only; the study's is 32
    amg = SAM2AutomaticMaskGenerator(model, points_per_side=pps, pred_iou_thresh=0.8,
                                     stability_score_thresh=0.9, min_mask_region_area=50)
    res, times = [], []
    only = {int(x) for x in os.environ.get("OBC_FRAMES", "").split(",") if x}   # a smoke test's frames
    amp = torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16) if device != "cpu" else None
    for k in range(len(rec)):
        if only and k not in only:
            res.append([])
            times.append((0.0, 0.0))
            continue
        t0 = time.perf_counter()
        img = rec.rgb(k)
        with torch.inference_mode():
            if amp:
                with amp:
                    masks = amg.generate(img)
            else:
                masks = amg.generate(img)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        res.append(things_from_masks(masks, rec.depth(k), rec, k))
        times.append((t1 - t0, time.perf_counter() - t1))
        rec._rgb.clear()
        rec._depth.clear()
        if k % 20 == 0:
            print(f"front {room} {scene}: {k}/{len(rec)} {t1 - t0:.2f}s/frame, {len(res[-1])} things", flush=True)
    dev_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else device
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"room": room, "scene": scene, "things": res, "time_sam": [a for a, _ in times],
                     "time_lift": [b for _, b in times], "device": dev_name}, f)
    tmp.replace(out)
    return out


def load_front(room: str, scene: int) -> dict:
    with open(OUT / "front" / room / f"scene{scene}.pkl", "rb") as f:
        return pickle.load(f)


def unpack(th: dict, hw=(480, 640)) -> np.ndarray:
    b = np.frombuffer(zlib.decompress(th["mask"]), np.uint8)
    return np.unpackbits(b)[:hw[0] * hw[1]].reshape(hw).astype(bool)


# ----------------------------------------------------------------------------- memory things

def cluster(fr: dict, rec: Recording) -> tuple[list[tuple[int, int, int]], list]:
    """Online grouping of a recording's thing observations into memory things, in time order:
    an observation joins the thing whose running centroid is nearest within LINK, else starts one.
    Returns obs = [(frame, thing index, cluster id)] and the clusters' running centroids."""
    cents, counts, obs = [], [], []
    for k, ths in enumerate(fr["things"][:len(rec)]):
        for j, th in enumerate(ths):
            c = th["c"]
            cid = -1
            if cents:
                d = np.linalg.norm(np.array(cents) - c, axis=1)
                i = int(d.argmin())
                if d[i] < LINK:
                    cid = i
            if cid < 0:
                cents.append(c.astype(np.float64))
                counts.append(1)
                cid = len(cents) - 1
            else:
                counts[cid] += 1
                cents[cid] += (c - cents[cid]) / counts[cid]
            obs.append((k, j, cid))
    return obs, cents


CONFIRM = 2          # a memory thing keeps the voxels seen in at least two of its observations (when it has two)


class Pool:
    """A memory thing's points: per voxel (VOXEL), the number of its observations that saw it; the
    thing's points are the voxels confirmed by CONFIRM observations, or all of them while it has
    fewer, so that single flying pixels at depth edges do not accumulate in the map."""

    def __init__(self):
        self.keys = np.zeros((0, 3), np.int64)
        self.pts = np.zeros((0, 3), np.float32)
        self.count = np.zeros(0, np.int32)
        self.n_obs = 0

    def add(self, P: np.ndarray) -> None:
        if len(P) == 0:
            self.n_obs += 1
            return
        key = np.floor(P / VOXEL).astype(np.int64)
        key, idx = np.unique(key, axis=0, return_index=True)
        allk = np.concatenate([self.keys, key])
        allp = np.concatenate([self.pts, P[idx].astype(np.float32)])
        allc = np.concatenate([self.count, np.ones(len(key), np.int32)])
        u, first, inv = np.unique(allk, axis=0, return_index=True, return_inverse=True)
        c = np.bincount(inv.ravel(), weights=allc, minlength=len(u)).astype(np.int32)
        self.keys, self.pts, self.count = u, allp[first], c
        self.n_obs += 1

    def points(self) -> np.ndarray:
        if self.n_obs >= CONFIRM:
            keep = self.count >= CONFIRM
            if keep.sum() >= 20:
                return voxel(self.pts[keep], cap=MEM_POINTS)
        return voxel(self.pts, cap=MEM_POINTS)


def memory_things(fr: dict, obs, upto_k: int | None = None) -> dict[int, np.ndarray]:
    """Each memory thing's pooled points from its observations at frames <= upto_k (all if None)."""
    pools: dict[int, Pool] = {}
    for k, j, cid in sorted(obs):
        if upto_k is not None and k > upto_k:
            continue
        pools.setdefault(cid, Pool()).add(fr["things"][k][j]["pts"])
    return {cid: p.points() for cid, p in pools.items()}


class Incremental:
    """memory_things(fr, obs, upto_k) for a rising upto_k, recomputing only the things that gained
    observations (still mode scores frames in time order)."""

    def __init__(self, fr: dict, obs):
        self.fr = fr
        self.obs = sorted(obs)
        self.i = 0
        self.pools: dict[int, Pool] = {}
        self.cache: dict[int, np.ndarray] = {}
        self.k = -1

    def upto(self, k: int) -> dict[int, np.ndarray]:
        if k < self.k:
            return memory_things(self.fr, self.obs, k)
        dirty = set()
        while self.i < len(self.obs) and self.obs[self.i][0] <= k:
            kk, j, cid = self.obs[self.i]
            self.pools.setdefault(cid, Pool()).add(self.fr["things"][kk][j]["pts"])
            dirty.add(cid)
            self.i += 1
        for cid in dirty:
            self.cache[cid] = self.pools[cid].points()
        self.k = k
        return dict(self.cache)


# ----------------------------------------------------------------------------- features

class Features:
    """DINOv2 ViT-S/14 with registers (the project's pinned model); mask-pooled patch tokens of a crop."""

    def __init__(self, device: str | None = None):
        import torch
        sys.path.insert(0, str(ROOT))
        from percept.features import DINOV2_REPO, MODEL
        self.torch = torch
        self.device = device or _device()
        self.model = torch.hub.load(DINOV2_REPO, MODEL, trust_repo=True, verbose=False).eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.time = 0.0
        self.n = 0

    def tokens(self, crops: np.ndarray) -> np.ndarray:
        """crops: (B, 224, 224, 3) uint8 -> (B, 16, 16, 384) float32."""
        torch = self.torch
        if len(crops) == 0:
            return np.zeros((0, GRID, GRID, 384), np.float32)
        t0 = time.perf_counter()
        outs = []
        with torch.inference_mode():
            for s in range(0, len(crops), 128):
                x = torch.from_numpy(crops[s:s + 128]).to(self.device).permute(0, 3, 1, 2).float() / 255
                x = (x - self.mean) / self.std
                o = self.model.forward_features(x)["x_norm_patchtokens"]
                outs.append(o.reshape(-1, GRID, GRID, o.shape[-1]).float().cpu().numpy())
        if self.device.startswith("cuda"):
            torch.cuda.synchronize()
        self.time += time.perf_counter() - t0
        self.n += len(crops)
        return np.concatenate(outs)


def square_box(box, hw=(480, 640)) -> tuple[int, int, int]:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    s = max(x1 - x0 + 1, y1 - y0 + 1) * (1 + PAD)
    s = max(s, 16)
    return int(round(cx - s / 2)), int(round(cy - s / 2)), int(round(s))


def crop(img: np.ndarray, sq: tuple[int, int, int], fill=0) -> np.ndarray:
    """The square sq = (x, y, side) of img, out-of-image parts filled, resized to SIDE."""
    import cv2
    x, y, s = sq
    h, w = img.shape[:2]
    out = np.full((s, s) + img.shape[2:], fill, img.dtype)
    xa, ya, xb, yb = max(0, x), max(0, y), min(w, x + s), min(h, y + s)
    if xb > xa and yb > ya:
        out[ya - y:yb - y, xa - x:xb - x] = img[ya:yb, xa:xb]
    interp = cv2.INTER_AREA if s > SIDE else cv2.INTER_LINEAR
    if out.dtype == bool:
        return cv2.resize(out.astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    return cv2.resize(out, (SIDE, SIDE), interpolation=interp)


def patch_weights(mask224: np.ndarray) -> np.ndarray:
    return mask224.reshape(GRID, 14, GRID, 14).mean((1, 3))


def pooled(tok: np.ndarray, wts: np.ndarray) -> np.ndarray | None:
    s = wts.sum()
    if s < 1e-6:
        return None
    v = (tok * wts[..., None]).sum((0, 1)) / s
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def box_of(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


# ----------------------------------------------------------------------------- the warp

def warp_into(rec_m: Recording, km: int, rec_f: Recording, kf: int, region_m, sq_f) -> tuple[np.ndarray, np.ndarray]:
    """Memory frame km's colour, inside region_m (x0, y0, x1, y1), warped into frame kf's camera by
    its depth and the relative pose; returned as frame kf's square crop sq_f (colour and coverage),
    nearest point kept where several land (a z-buffer)."""
    x0, y0, x1, y1 = region_m
    d = rec_m.depth(km)[y0:y1 + 1, x0:x1 + 1]
    ys, xs = np.nonzero(d > 0)
    x, y, s = sq_f
    colour = np.zeros((s, s, 3), np.uint8)
    cover = np.zeros((s, s), bool)
    if len(ys) == 0:
        return colour, cover
    ys, xs = ys + y0, xs + x0
    P = backproject(rec_m.depth(km), ys, xs, rec_m.K, rec_m.T[km])
    u, v, z = project(P, rec_f.Tinv[kf], rec_f.K)
    ok = (z > 0) & np.isfinite(u) & np.isfinite(v)
    rgb = rec_m.rgb(km)[ys[ok], xs[ok]]
    u, v, z = u[ok] - x, v[ok] - y, z[ok]
    zb = np.full((s, s), np.inf, np.float32)
    # splat each point to the 2x2 pixels around it
    for du in (0, 1):
        for dv in (0, 1):
            ui = np.floor(u).astype(int) + du
            vi = np.floor(v).astype(int) + dv
            inb = (ui >= 0) & (ui < s) & (vi >= 0) & (vi < s)
            ui, vi, zz, cc = ui[inb], vi[inb], z[inb], rgb[inb]
            order = np.argsort(-zz)                       # far first, near last wins
            ui, vi, zz, cc = ui[order], vi[order], zz[order], cc[order]
            better = zz <= zb[vi, ui]
            zb[vi[better], ui[better]] = zz[better]
            colour[vi[better], ui[better]] = cc[better]
            cover[vi[better], ui[better]] = True
    return colour, cover


def warp_frame(rec_m: Recording, km: int, rec_f: Recording, kf: int) -> tuple[np.ndarray, np.ndarray]:
    """Memory frame km warped whole into frame kf's camera (every valid-depth pixel splatted 2 x 2
    with a depth test): colour and coverage at frame kf's 480 x 640."""
    return _warp_full(rec_m, km, rec_f, kf)


def _warp_full(rec_m: Recording, km: int, rec_f: Recording, kf: int) -> tuple[np.ndarray, np.ndarray]:
    d = rec_m.depth(km)
    ys, xs = np.nonzero(d > 0)
    colour = np.zeros((480, 640, 3), np.uint8)
    cover = np.zeros((480, 640), bool)
    if len(ys) == 0:
        return colour, cover
    P = backproject(d, ys, xs, rec_m.K, rec_m.T[km])
    u, v, z = project(P, rec_f.Tinv[kf], rec_f.K)
    ok = (z > 0) & np.isfinite(u) & np.isfinite(v)
    rgb = rec_m.rgb(km)[ys[ok], xs[ok]]
    u, v, z = u[ok], v[ok], z[ok]
    zb = np.full((480, 640), np.inf, np.float32)
    order = np.argsort(-z)                                 # far first, near last wins
    u, v, z, rgb = u[order], v[order], z[order], rgb[order]
    for du in (0, 1):
        for dv in (0, 1):
            ui = np.floor(u).astype(int) + du
            vi = np.floor(v).astype(int) + dv
            inb = (ui >= 0) & (ui < 640) & (vi >= 0) & (vi < 480)
            ui, vi, zz, cc = ui[inb], vi[inb], z[inb], rgb[inb]
            better = zz <= zb[vi, ui]
            zb[vi[better], ui[better]] = zz[better]
            colour[vi[better], ui[better]] = cc[better]
            cover[vi[better], ui[better]] = True
    return colour, cover


def matched_view(img_f: np.ndarray, warped: np.ndarray, cover: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Arm (b)'s memory image at frame kf's viewpoint: the warped memory inside the footprint (its
    small holes filled from the warped pixels around them), frame kf's own pixels everywhere else, so
    that the two crops differ only in the footprint. Returns the image and the footprint's coverage."""
    import cv2
    out = img_f.copy()
    m = mask
    cov = float((m & cover).sum() / max(1, m.sum()))
    holes = (m & ~cover).astype(np.uint8)
    w = warped.copy()
    if holes.any():
        w = cv2.inpaint(w, holes, 3, cv2.INPAINT_TELEA)
    out[m] = w[m]
    return out, cov


# ----------------------------------------------------------------------------- scoring a frame

def view_cost(c: np.ndarray, Cf: np.ndarray, Cm: np.ndarray) -> tuple[float, float]:
    """Angle (degrees) between the rays from two camera centres to point c, and the view distance
    used to choose arm (b)'s memory frame (the angle plus LOG_DIST_DEG per factor e of range)."""
    a, b = c - Cf, c - Cm
    da, db = np.linalg.norm(a), np.linalg.norm(b)
    ang = float(np.degrees(np.arccos(np.clip(a @ b / (da * db + 1e-9), -1, 1))))
    return ang, ang + LOG_DIST_DEG * abs(np.log((db + 1e-6) / (da + 1e-6)))


def score_frame(rec_f: Recording, kf: int, things_f: list[dict], mem: Recording, mem_frames: list[int],
                mem_things: dict[int, np.ndarray], feats: Features) -> list[dict]:
    """Every eligible footprint of frame kf with the arms' raw scores and diagnostics."""
    hw = (480, 640)
    img_f = rec_f.rgb(kf)
    dep_f = rec_f.depth(kf)
    Cf = rec_f.C[kf]
    fps = []
    masks_f = []
    for j, th in enumerate(things_f):
        m = unpack(th, hw)
        masks_f.append(m)
        fps.append({"kind": "cur", "idx": j, "pts": th["pts"], "mask": m, "box": th["box"]})
    proj_masks = []
    for cid, P in mem_things.items():
        Pv = sub(P, VIS_POINTS)
        s_in, s_nh, u, v, z = visibility(Pv, rec_f, kf)
        if s_in < SEEN_SHARE or s_nh < SEEN_SHARE:
            continue
        uu, vv, _ = project(P, rec_f.Tinv[kf], rec_f.K)
        m = raster(uu, vv, hw)
        b = box_of(m)
        if b is None:
            continue
        proj_masks.append(m)
        fps.append({"kind": "mem", "idx": int(cid), "pts": P, "mask": m, "box": b})
    # bookkeeping: overlap between the two kinds
    cur_fps = [fp for fp in fps if fp["kind"] == "cur"]
    mem_fps = [fp for fp in fps if fp["kind"] == "mem"]
    for fp in fps:
        others = mem_fps if fp["kind"] == "cur" else cur_fps
        best = 0.0
        x0, y0, x1, y1 = fp["box"]
        for o in others:
            a0, b0, a1, b1 = o["box"]
            if a0 > x1 or a1 < x0 or b0 > y1 or b1 < y0:
                continue
            ux0, uy0, ux1, uy1 = min(x0, a0), min(y0, b0), max(x1, a1), max(y1, b1)
            m1 = fp["mask"][uy0:uy1 + 1, ux0:ux1 + 1]
            m2 = o["mask"][uy0:uy1 + 1, ux0:ux1 + 1]
            inter = (m1 & m2).sum()
            if inter:
                best = max(best, inter / (m1 | m2).sum())
        fp["iou_bk"] = best
    # memory frames that saw each footprint's place
    work = []
    for fp in fps:
        Pv = sub(fp["pts"], VIS_POINTS)
        mf = np.asarray(mem_frames, int)
        cand = [int(k) for k in mf[seen_frames(Pv, mem, mf)]]
        if not cand:
            fp["eligible"] = False
            continue
        fp["eligible"] = True
        c = np.median(fp["pts"], 0)
        k_last = max(cand, key=lambda km: mem.t[km])
        costs = [view_cost(c, Cf, mem.C[km]) for km in cand]
        ib = int(np.argmin([q[1] for q in costs]))
        k_best = cand[ib]
        fp["ang_a"] = view_cost(c, Cf, mem.C[k_last])[0]
        fp["ang_b"] = costs[ib][0]
        fp["k_last"], fp["k_best"] = int(k_last), int(k_best)
        fp["dt_last"] = float(rec_f.t[kf] - mem.t[k_last]) if mem is rec_f else None
        # presence, read off the depth image away from its depth edges (a thin handle, a cable or
        # an object's rim sits on an edge, where a centimetre of misregistration sees through it)
        if fp["kind"] == "cur":
            u, v, z = project(Pv, mem.Tinv[k_best], mem.K)
            dref = mem.depth(k_best)
            eref = depth_edges(mem, k_best)
        else:
            u, v, z = project(Pv, rec_f.Tinv[kf], rec_f.K)
            dref = dep_f
            eref = depth_edges(rec_f, kf)
        inside = (z > 0) & (u >= 0) & (u < 640) & (v >= 0) & (v < 480)
        obs = np.zeros(len(Pv))
        edge = np.ones(len(Pv), bool)
        ui, vi = u[inside].astype(int), v[inside].astype(int)
        obs[inside] = dref[vi, ui]
        edge[inside] = eref[vi, ui]
        valid = (obs > 0) & ~edge
        if valid.sum() >= PRESENCE_MIN_PTS:
            thr = z[valid] + np.maximum(SEE_THROUGH, SEE_THROUGH_REL * z[valid])
            fp["presence"] = float((obs[valid] > thr).mean())
        else:
            fp["presence"] = 0.0
        work.append(fp)
    if not work:
        return [_record(fp) for fp in fps]
    # crops: now (shared by a and b), memory at the last view (a), warped best view (b)
    crops, wts = [], []
    warps: dict[int, tuple] = {}
    for fp in work:
        sq = square_box(fp["box"])
        fp["sq"] = sq
        crops.append(crop(img_f, sq))
        wts.append(patch_weights(crop(fp["mask"], sq)))
        # (a): the place's projection in the last memory frame that saw it
        u, v, z = project(fp["pts"], mem.Tinv[fp["k_last"]], mem.K)
        mm = raster(u, v, hw)
        bm = box_of(mm)
        if bm is None:
            bm = fp["box"]
            mm = fp["mask"]
        sqm = square_box(bm)
        crops.append(crop(mem.rgb(fp["k_last"]), sqm))
        wts.append(patch_weights(crop(mm, sqm)))
        # (b): the best view warped whole into this camera (cached per memory frame), composed with
        # this frame's own pixels outside the footprint, so the two crops differ only inside it
        if fp["k_best"] not in warps:
            warps[fp["k_best"]] = warp_frame(mem, fp["k_best"], rec_f, kf)
        col, cov = warps[fp["k_best"]]
        img_b, fp["cover"] = matched_view(img_f, col, cov, fp["mask"])
        crops.append(crop(img_b, sq))
        wts.append(patch_weights(crop(fp["mask"], sq)))
        # brightness of the two crops (a), on their masks
        g_now = crops[-3].mean(-1)
        g_mem = crops[-2].mean(-1)
        w_now = crop(fp["mask"], sq)
        w_mem = crop(mm, sqm)
        fp["bright"] = float((g_now * w_now).sum() / max(1e-6, w_now.sum()) / max(1e-6, (g_mem * w_mem).sum() / max(1e-6, w_mem.sum())))
    tok = feats.tokens(np.stack(crops))
    for i, fp in enumerate(work):
        t_now, t_a, t_b = tok[3 * i], tok[3 * i + 1], tok[3 * i + 2]
        w_now, w_a, w_b = wts[3 * i], wts[3 * i + 1], wts[3 * i + 2]
        v_now = pooled(t_now, w_now)
        v_a = pooled(t_a, w_a)
        fp["sa"] = float(1 - v_now @ v_a) if v_now is not None and v_a is not None else np.nan
        if fp["cover"] >= COVER_MIN:
            v_nb = pooled(t_now, w_b)          # both pooled over the footprint
            v_b = pooled(t_b, w_b)
            fp["sb"] = float(1 - v_nb @ v_b) if v_nb is not None and v_b is not None else fp["sa"]
            fp["fallback"] = False
        else:
            fp["sb"] = fp["sa"]
            fp["fallback"] = True
    return [_record(fp) for fp in fps]


def _record(fp: dict) -> dict:
    r = {k: fp[k] for k in ("kind", "idx", "eligible", "iou_bk") if k in fp}
    r["pts"] = sub(fp["pts"], 150).astype(np.float32)
    r["area"] = int(fp["mask"].sum())
    for k in ("sa", "sb", "fallback", "presence", "ang_a", "ang_b", "bright", "cover", "k_last", "k_best", "dt_last"):
        if k in fp:
            r[k] = fp[k]
    return r


def score(room: str, scene_j: int, mode: str, scene_i: int | None = None, device: str | None = None,
          frames: list[int] | None = None) -> Path:
    tag = f"{mode}-{scene_i}to{scene_j}" if mode == "cross" else f"still-{scene_j}"
    out = OUT / "scores" / room / f"{tag}.pkl"
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    rec_j = Recording(room, scene_j)
    fr_j = load_front(room, scene_j)
    feats = Features(device)
    res, times = {}, []
    if mode == "cross":
        mem = Recording(room, scene_i)
        fr_i = load_front(room, scene_i)
        obs_i, _ = cluster(fr_i, mem)
        mt = memory_things(fr_i, obs_i)
        mem_frames = list(range(len(mem)))
    else:
        mem = rec_j
        obs_j, _ = cluster(fr_j, rec_j)
        inc = Incremental(fr_j, obs_j)
    ks = frames if frames is not None else range(len(rec_j))
    for kf in ks:
        t0 = time.perf_counter()
        f0 = feats.time
        if mode == "still":
            mem_frames = [k for k in range(len(rec_j)) if rec_j.t[k] <= rec_j.t[kf] - GAP]
            if not mem_frames:
                res[kf] = []
                continue
            mt = inc.upto(max(mem_frames))
        res[kf] = score_frame(rec_j, kf, fr_j["things"][kf], mem, mem_frames, mt, feats)
        dt = time.perf_counter() - t0
        times.append((dt, feats.time - f0, len(res[kf])))
        if len(times) % 20 == 1:
            print(f"score {room} {tag}: frame {kf}/{len(rec_j)} {dt:.2f}s, {len(res[kf])} footprints", flush=True)
        # keep the image caches bounded
        for rc in {id(rec_j): rec_j, id(mem): mem}.values():
            if len(rc._rgb) > 80:
                rc._rgb.clear()
            if len(rc._depth) > 400:
                rc._depth.clear()
    import torch
    dev = feats.device
    dev_name = torch.cuda.get_device_name(0) if dev.startswith("cuda") else dev
    tmp = out.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump({"room": room, "mode": mode, "scene_i": scene_i, "scene_j": scene_j, "frames": res,
                     "times": times, "device": dev_name}, f)
    tmp.replace(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    sub_ = ap.add_subparsers(dest="cmd", required=True)
    a = sub_.add_parser("front")
    a.add_argument("room")
    a.add_argument("scene", type=int)
    a.add_argument("--device")
    b = sub_.add_parser("score")
    b.add_argument("room")
    b.add_argument("scene", type=int)
    b.add_argument("--mode", choices=["cross", "still"], required=True)
    b.add_argument("--memory", type=int)
    b.add_argument("--device")
    b.add_argument("--frames", help="comma-separated frame indices (a smoke test)")
    args = ap.parse_args()
    if args.cmd == "front":
        print(front(args.room, args.scene, args.device))
    else:
        fr = [int(x) for x in args.frames.split(",")] if args.frames else None
        print(score(args.room, args.scene, args.mode, args.memory, args.device, fr))


if __name__ == "__main__":
    main()
