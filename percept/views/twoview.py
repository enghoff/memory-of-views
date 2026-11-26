"""The two-view model of the memory of views (docs/memory-of-views.md, section 2): the remembered view and the
current view go in, one `Reconstruction` comes out -- each view's depth and each view's camera **as used**, so that
the hidden-or-gone rule reads one consistent geometry whether the cameras were given to the model as priors (the
dataset's poses, help c) or estimated by the model itself (step S3).

    class TwoView:
        name: str
        def reconstruct(self, remembered: Frame, current: Frame, camera: Camera, poses=None) -> Reconstruction

`poses` is None or (camera-to-world of the remembered view, of the current view). `camera_remembered`, where given,
is the remembered view's own camera (its intrinsics; the same size), when the two views come from different
recordings (step S7); otherwise `camera` serves both. Sources:

  - `MapAnythingPair`: route 10's pair, MapAnything's Apache checkpoint, fp32, on both views in one pass with the
    intrinsics and, when given, the poses (study G2's inference contract, experiments/revisit_geometry_g2_gpu.py).
    Square 512-pixel frames go to 518 x 518 as before; rectangular frames (step S7) go through MapAnything's own
    `preprocess_inputs` too, to the size its fixed mapping gives their aspect (518 x 294 for 512 x 288), and each
    view's intrinsics are checked against `k_model_rect`, which restates MapAnything's resize-then-centre-crop as an
    affine map of pixel-edge coordinates (`frame_to_proc`: x' = s x - o). The maps come back to the frame by the same
    map (`back_to_frame`): pixels the crop removed have no depth.
  - `EachViewDepth`: Depth Anything V2 metric indoor on each view alone, the one-view comparator; it estimates no
    camera, so the cameras are the priors (and it refuses to run without them).
  - `SavedMaps`: depth maps a study made earlier, for replay and tests; the cameras are the priors.
  - `Rendered`: the dataset's rendered depth, a calibration reference. It is truth: an answering path that reads
    it declares it.

A second two-view model is one more class with this method.

**A pose source across a break** (docs/break-pose.md, section 8): `MASt3RPose` gives only the relative pose of the
remembered view in the current one, by study D's contract (experiments/study_d_gpu.py, class MASt3R; S5's arm 5):
MASt3R's metric checkpoint on the pair both ways in one batch, at its own loader's framing (`mast3r_frame`), the pose
by PnP (`pnp_pose`) on the current frame's points in the remembered view's frame with the current camera's
intrinsics. `join_pose` puts that pose into a pass's reconstruction in place of the pass's own, its translation
scaled into the pass's units by the median ratio of the two models' depths of the remembered view; the depths stay
the pass's. `MemoryOfViews(break_pose=...)` uses it across a declared break only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from percept.views.inputs import Camera, Frame

SIZE = 512                                  # the frames' side the pinned wrappers are written for
PROC = 518                                  # MapAnything's size for a square image
MA_COMMIT = "3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9"     # github.com/facebookresearch/map-anything
MA_REPO = "facebook/map-anything-apache"
MA_REVISION = "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"
DA2_REPO = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
DA2_REVISION = "d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f"
K_TOL = 1e-4                                # pixels: MapAnything's own intrinsics transform against `k_model`
# MapAnything's fixed mapping for its 518 resolution set (mapanything/utils/image.py RESOLUTION_MAPPINGS[518] at
# MA_COMMIT): aspect (w / h) -> (width, height). The wrapper checks the size preprocessing gives against it.
MA_518 = {1.000: (518, 518), 1.321: (518, 392), 1.542: (518, 336), 1.762: (518, 294), 2.056: (518, 252),
          3.083: (518, 168), 0.757: (392, 518), 0.649: (336, 518), 0.567: (294, 518), 0.486: (252, 518)}


@dataclass
class Reconstruction:
    """Two views in one geometry: index 0 the remembered view, 1 the current view."""
    depth: tuple                    # each view's camera-Z depth, float, in the source's own units before any
    #                                 calibration scale; NaN or <= 0 where there is none; None: no map for the view
    c2w: tuple                      # each view's camera-to-world pose as used (OpenCV axes)
    K: tuple                        # each view's intrinsics as used (pixel centres at index + 0.5)
    size: tuple                     # (width, height) of the maps
    frame: str                      # the coordinate frame the poses are in
    priors_used: dict               # {"poses": bool, "intrinsics": bool}: what the source was given and consumed
    ident: dict = field(default_factory=dict)       # the source's identity (weights, code, precision, card)
    invalid: tuple = (0.0, 0.0)     # each view's share of pixels with no depth


class NoPriors(RuntimeError):
    """A depth source that estimates no camera was asked to reconstruct without poses."""


def _given(poses, camera: Camera, name: str):
    if poses is None:
        raise NoPriors(f"{name} estimates no camera: it needs the two views' poses")
    K = np.asarray(camera.K, float)
    return (np.asarray(poses[0], float), np.asarray(poses[1], float)), (K, K)


class SavedMaps:
    """Depth maps made earlier, by frame number. `pair[(a, t)]` gives a pair's two maps; otherwise `single[f]`
    gives each view's own."""

    needs_poses = True

    def __init__(self, name: str, pair=None, single=None, ident: dict | None = None):
        self.name, self._pair, self._single, self.ident = name, pair, single, dict(ident or {})

    def reconstruct(self, remembered: Frame, current: Frame, camera: Camera, poses=None) -> Reconstruction:
        c2w, K = _given(poses, camera, self.name)
        if self._pair is not None:
            d = self._pair(int(remembered.index), int(current.index))
        else:
            d = (self._single(int(remembered.index)), self._single(int(current.index)))
        return Reconstruction(d, c2w, K, tuple(camera.size), "the priors' world", {"poses": True, "intrinsics": True},
                              self.ident | {"source": "saved maps"})


# -- MapAnything's contract (pure parts) ---------------------------------------------------------------------------

def k_model(K, n_in: int = SIZE, n_out: int = PROC) -> np.ndarray:
    """The project's intrinsics for an n_in image (pixel centres at index + 0.5) as MapAnything's preprocessing
    gives them for the image resized to n_out: scaled by n_out / n_in, then moved to OpenCV's convention (centres
    at integer index)."""
    Km = np.array(K, float)
    Km[:2, :] *= n_out / n_in
    Km[0, 2] -= 0.5
    Km[1, 2] -= 0.5
    return Km


def k_project(Km, n_model: int = PROC, n_out: int = SIZE) -> np.ndarray:
    """`k_model`'s inverse: MapAnything's intrinsics at n_model as the project's at n_out."""
    K = np.array(Km, float)
    K[0, 2] += 0.5
    K[1, 2] += 0.5
    K[:2, :] *= n_out / n_model
    return K


def back_to_size(d, n: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    """(V, h, w) depth maps at the model's size, resized to n x n bilinearly with invalid pixels (non-finite or not
    positive) kept out: depth times validity and validity are resized alike and divided; a pixel whose resized
    validity is under one half is NaN. Returns (maps, each view's share of invalid pixels at the model's size)."""
    import torch
    d = np.asarray(d, np.float32)
    ok = np.isfinite(d) & (d > 0)
    x = torch.as_tensor(np.where(ok, d, 0.0).astype(np.float32))[:, None]
    w = torch.as_tensor(ok.astype(np.float32))[:, None]
    xs = torch.nn.functional.interpolate(x, size=(n, n), mode="bilinear", align_corners=False)[:, 0].numpy()
    ws = torch.nn.functional.interpolate(w, size=(n, n), mode="bilinear", align_corners=False)[:, 0].numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(ws >= 0.5, xs / np.maximum(ws, 1e-6), np.nan)
    return out.astype(np.float32), 1.0 - ok.reshape(len(d), -1).mean(1)


def proc_size(size) -> tuple[int, int]:
    """The (width, height) MapAnything's fixed mapping gives a frame of `size` (w, h): the mapping's aspect nearest
    the frame's."""
    ar = int(size[0]) / int(size[1])
    return MA_518[min(MA_518, key=lambda a: abs(a - ar))]


def frame_to_proc(size, proc) -> tuple[float, np.ndarray]:
    """MapAnything's `crop_resize_if_necessary` on a frame of `size` to `proc` as an affine map of pixel-edge
    coordinates, x_proc = s x - o: the frame scaled by s = max(W/w, H/h) (+1e-8, as its code) to floor(size s), its
    intrinsics shifted by half the fraction floor dropped, then the centre crop's whole-pixel offset (np.round of
    half the margin, as `bbox_from_intrinsics_in_out`). Returns (s, o)."""
    wh, P = np.array(size, float), np.array(proc, float)
    s = float(max(P / wh)) + 1e-8
    res = np.floor(wh * s)
    off1 = 0.5 * (wh * s - res)
    lt = np.round(0.5 * (res - P))
    return s, off1 + lt


def k_model_rect(K, size, proc) -> np.ndarray:
    """The project's intrinsics for a frame of `size` (pixel centres at index + 0.5) as MapAnything's preprocessing
    gives them at `proc`, in OpenCV's convention (centres at integer index)."""
    s, o = frame_to_proc(size, proc)
    Km = np.array(K, float)
    Km[:2, :] *= s
    Km[:2, 2] -= o + 0.5
    return Km


def back_to_frame(d, size, s: float, o) -> tuple[np.ndarray, np.ndarray]:
    """(V, H', W') maps at the model's size back onto frames of `size` (w, h) through x' = s x - o: each frame pixel's
    centre is sampled bilinearly with invalid pixels (non-finite or not positive) and pixels outside the model's
    map kept out (depth times validity and validity alike, divided; NaN where the validity is under one half).
    Returns (maps float32 (V, h, w), each view's share of invalid pixels at the model's size)."""
    d = np.asarray(d, np.float32)
    V, H, W = d.shape
    w, h = int(size[0]), int(size[1])
    ok = np.isfinite(d) & (d > 0)
    dz = np.where(ok, d, 0.0).astype(np.float64)
    okf = ok.astype(np.float64)
    o = np.asarray(o, float)
    xs = s * (np.arange(w) + 0.5) - o[0] - 0.5            # continuous index into the model's map (centres at index)
    ys = s * (np.arange(h) + 0.5) - o[1] - 0.5
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs - x0, ys - y0
    num = np.zeros((V, h, w))
    den = np.zeros((V, h, w))
    for dy, wy in ((0, 1.0 - fy), (1, fy)):
        yy = y0 + dy
        iny = (yy >= 0) & (yy < H)
        yc = np.clip(yy, 0, H - 1)
        for dx, wx in ((0, 1.0 - fx), (1, fx)):
            xx = x0 + dx
            inx = (xx >= 0) & (xx < W)
            xc = np.clip(xx, 0, W - 1)
            wgt = (wy * iny)[:, None] * (wx * inx)[None, :]
            num += wgt[None] * dz[:, yc][:, :, xc]
            den += wgt[None] * okf[:, yc][:, :, xc]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den >= 0.5, num / np.maximum(den, 1e-9), np.nan)
    return out.astype(np.float32), 1.0 - ok.reshape(V, -1).mean(1)


def _np(x) -> np.ndarray:
    return x.detach().float().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class MapAnythingPair:
    """MapAnything's pinned Apache checkpoint through its own `preprocess_inputs` and `infer`: both views in one
    pass, the intrinsics always given, the poses given when the caller has them (metric, the remembered view the
    reference). Masking off; invalid pixels NaN; maps resized from 518 back to 512. Depth is kept at half
    precision, as the studies stored it, so that a live run and a replay read the same numbers."""

    name = "pair:mapanything-apache-fp32"
    needs_poses = False                 # it can estimate the cameras itself; given poses, it uses them

    def __init__(self, device: str = "cuda", precision: str = "fp32"):
        import subprocess
        from pathlib import Path

        import mapanything
        import torch
        from huggingface_hub import HfApi
        from mapanything.models import MapAnything
        self.torch, self.dev, self.precision = torch, device, precision
        self.model = MapAnything.from_pretrained(MA_REPO, revision=MA_REVISION).to(device).eval()
        info = HfApi().model_info(MA_REPO, revision=MA_REVISION)
        src = Path(mapanything.__file__).resolve().parents[1]
        code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True, text=True).stdout.strip()
        if info.sha != MA_REVISION:
            raise SystemExit(f"{MA_REPO}: {info.sha}, pinned {MA_REVISION}")
        if code != MA_COMMIT:
            raise SystemExit(f"MapAnything's code at {code}, pinned {MA_COMMIT}")
        self.ident = {"model": "MapAnything", "repo": MA_REPO, "commit": info.sha, "code": code, "precision": precision,
                      "card": torch.cuda.get_device_name(0) if device == "cuda" else device, "torch": torch.__version__,
                      "proc": PROC, "masks": "off"}

    def _views(self, imgs, Ks, c2w, size=(SIZE, SIZE)):
        """MapAnything's own preprocessing of the two views, each with its own intrinsics; the size and every
        view's intrinsics it gives are checked against the contract (k_model for square 512-pixel frames,
        k_model_rect otherwise), and a difference is refused."""
        from mapanything.utils.image import preprocess_inputs
        square = tuple(size) == (SIZE, SIZE)
        proc = (PROC, PROC) if square else proc_size(size)
        raw = []
        for k, im in enumerate(imgs):
            if tuple(np.asarray(im).shape[:2]) != (int(size[1]), int(size[0])):
                raise ValueError(f"view {k} is {np.asarray(im).shape[:2]} (h, w), the camera says {tuple(size)} (w, h)")
            v = {"img": np.ascontiguousarray(im), "intrinsics": k_model(Ks[k], SIZE, SIZE).astype(np.float32)}
            if c2w is not None:
                v["camera_poses"] = np.asarray(c2w[k], np.float32)
                v["is_metric_scale"] = self.torch.tensor([True])
            raw.append(v)
        pv = preprocess_inputs(raw)
        for k, v in enumerate(pv):
            got = tuple(v["img"].shape[-2:])
            if got != (proc[1], proc[0]):
                raise SystemExit(f"preprocessing gave {got}, the contract is {(proc[1], proc[0])} (h, w)")
            want = k_model(Ks[k], SIZE, PROC) if square else k_model_rect(Ks[k], size, proc)
            if not np.allclose(_np(v["intrinsics"])[0], want, atol=K_TOL):
                raise SystemExit(f"MapAnything's intrinsics for view {k} are not {'k_model' if square else 'k_model_rect'}'s")
        return pv

    def reconstruct(self, remembered: Frame, current: Frame, camera: Camera, poses=None,
                    camera_remembered: Camera | None = None, anchors=()) -> Reconstruction:
        """`anchors`: more stored views (the remembered view's camera) put into the same pass between the two, with
        no positions (docs/break-pose.md); the reconstruction is still the remembered view's and the current one's,
        each as the joint pass placed it, the anchors named (and their poses kept) in its identity."""
        cam0 = camera if camera_remembered is None else camera_remembered
        if tuple(cam0.size) != tuple(camera.size):
            raise ValueError("the two views must be one size")
        anchors = list(anchors)
        if anchors and poses is not None:
            raise ValueError("bridging views go into a pass given no positions")
        size = (int(camera.size[0]), int(camera.size[1]))
        K0, Kc = np.asarray(cam0.K, float), np.asarray(camera.K, float)
        frames = [remembered, *anchors, current]
        Ks_all = [K0] * (1 + len(anchors)) + [Kc]
        pv = self._views([f.rgb for f in frames], Ks_all if anchors else (K0, Kc), poses, size)
        preds = self.model.infer(pv, memory_efficient_inference=False, use_amp=self.precision != "fp32",
                                 amp_dtype="bf16", apply_mask=False, mask_edges=False, apply_confidence_mask=False,
                                 ignore_calibration_inputs=False, ignore_pose_inputs=poses is None,
                                 ignore_depth_inputs=True)
        ends = [preds[0], preds[-1]]
        dz = np.stack([_np(p["depth_z"])[0, ..., 0] for p in ends])
        if size == (SIZE, SIZE):
            depth, bad = back_to_size(dz, SIZE)
        else:
            depth, bad = back_to_frame(dz, size, *frame_to_proc(size, proc_size(size)))
        depth = depth.astype(np.float16)
        if poses is not None:
            c2w, frame = (np.asarray(poses[0], float), np.asarray(poses[1], float)), "the priors' world"
        else:
            c2w = tuple(_np(p["camera_poses"])[0].astype(float) for p in ends)
            frame = "the model's own, the remembered view the reference"
        ident = self.ident | {"metric_factor": float(_np(preds[0]["metric_scaling_factor"]).ravel()[0])}
        if anchors:
            ident |= {"anchors": [int(a.index) for a in anchors],
                      "anchor_c2w": [_np(p["camera_poses"])[0].astype(float).tolist() for p in preds[1:-1]]}
        return Reconstruction((depth[0], depth[1]), c2w, (K0, Kc), size, frame,
                              {"poses": poses is not None, "intrinsics": True}, ident,
                              (float(bad[0]), float(bad[1])))


class EachViewDepth:
    """Depth Anything V2 metric indoor (large) at its pinned revision on each view alone, through its own
    processor, float32, resized bilinearly to the picture's own size (512 x 512 on ADT's frames, as the studies
    stored it; a 640 x 480 frame's map is 640 x 480, docs/break-test.md) and kept at half precision. The one-view
    comparator: it relates the two views only through the poses it is given."""

    name = "oneview:depth-anything-v2-metric-indoor-large"
    needs_poses = True

    def __init__(self, device: str = "cuda", local_only: bool = False):
        from pathlib import Path

        import torch
        import transformers
        from huggingface_hub import snapshot_download
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        path = Path(snapshot_download(DA2_REPO, revision=DA2_REVISION, local_files_only=local_only))
        if path.name != DA2_REVISION:
            raise SystemExit(f"{DA2_REPO}: snapshot {path.name}, pinned {DA2_REVISION}")
        self.torch, self.dev = torch, device
        self.proc = AutoImageProcessor.from_pretrained(str(path))
        self.model = AutoModelForDepthEstimation.from_pretrained(str(path)).to(device).eval()
        self.ident = {"model": "Depth Anything V2 metric indoor large", "repo": DA2_REPO, "commit": DA2_REVISION,
                      "card": torch.cuda.get_device_name(0) if device == "cuda" else device,
                      "torch": torch.__version__, "transformers": transformers.__version__, "dtype": "float32"}

    def depth(self, rgbs: list) -> np.ndarray:
        """(n, h, w) float16 metric depth of each picture alone, at the pictures' own size; one call's pictures
        share a size."""
        import torch.nn.functional as F
        from PIL import Image
        sizes = {tuple(np.asarray(x).shape[:2]) for x in rgbs}
        if len(sizes) != 1:
            raise ValueError(f"one call's pictures share a size: got {sorted(sizes)}")
        h, w = sizes.pop()
        inp = self.proc(images=[Image.fromarray(x) for x in rgbs], return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            pd = self.model(**inp).predicted_depth
        pd = F.interpolate(pd[:, None].float(), size=(h, w), mode="bilinear", align_corners=False)[:, 0]
        return pd.cpu().numpy().astype(np.float16)

    def depth_of(self, frame: Frame) -> np.ndarray:
        """One view's map, made once: a view's depth does not depend on what it is compared with, so it is kept
        (by the frame's number and a checksum of its pixels) until `forget`. `seconds` lists each run's time."""
        import time
        import zlib
        if not hasattr(self, "_memo"):
            self._memo, self.seconds = {}, []
        key = (int(frame.index), zlib.crc32(np.ascontiguousarray(frame.rgb)))
        if key not in self._memo:
            t0 = time.perf_counter()
            self._memo[key] = self.depth([frame.rgb])[0]
            self.seconds.append(time.perf_counter() - t0)
        return self._memo[key]

    def forget(self) -> None:
        self._memo, self.seconds = {}, []

    def reconstruct(self, remembered: Frame, current: Frame, camera: Camera, poses=None) -> Reconstruction:
        c2w, K = _given(poses, camera, self.name)
        d = (self.depth_of(remembered), self.depth_of(current))
        if d[0].shape != d[1].shape:
            raise ValueError(f"the two views differ in size: {d[0].shape} and {d[1].shape}")
        return Reconstruction((d[0], d[1]), c2w, K, (d[1].shape[1], d[1].shape[0]), "the priors' world",
                              {"poses": True, "intrinsics": True}, self.ident)


# -- a pose source across a break: MASt3R by PnP (docs/break-pose.md, section 8) --------------------------------------

MAST3R_GIT = "https://github.com/naver/mast3r.git"
MAST3R_COMMIT = "f5209afc300cec36239a7ac992263f36847bbba0"          # study D's and S5's clone
MAST3R_REPO = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
MAST3R_REVISION = "06e7259f34c3060f322df5cb0c7b9094f57e41fc"
MAST3R_LONG = 512                    # the checkpoint's long side
JOIN_MIN_PX = 100                    # pixels with both models' depth of the remembered view, at least, to join


def mast3r_frame(size) -> tuple:
    """MASt3R's own loader (dust3r's `load_images(size=512)`) on a picture of `size` (w, h) as an affine map of
    pixel-edge coordinates, x' = sx x - ox: the long side resized to 512, then a centre crop to multiples of 16. A
    square picture is kept square at 512, as study D fed ADT's 512 x 512 frames. Returns (sx, sy, ox, oy, (w', h'))."""
    w, h = int(size[0]), int(size[1])
    if w == h:
        return MAST3R_LONG / w, MAST3R_LONG / h, 0.0, 0.0, (MAST3R_LONG, MAST3R_LONG)
    S = max(w, h)
    rw, rh = int(round(w * MAST3R_LONG / S)), int(round(h * MAST3R_LONG / S))
    cx, cy = rw // 2, rh // 2
    hw, hh = ((2 * cx) // 16) * 8, ((2 * cy) // 16) * 8
    return rw / w, rh / h, float(cx - hw), float(cy - hh), (2 * hw, 2 * hh)


def model_to_frame(d, size, sx: float, sy: float, ox: float, oy: float) -> np.ndarray:
    """A map at the model's framing back onto a frame of `size` (w, h), nearest pixel through x' = sx x - ox; NaN
    where the crop removed the frame's pixel or the map has no value."""
    d = np.asarray(d, np.float32)
    H2, W2 = d.shape
    w, h = int(size[0]), int(size[1])
    xi = np.floor(sx * (np.arange(w) + 0.5) - ox).astype(int)
    yi = np.floor(sy * (np.arange(h) + 0.5) - oy).astype(int)
    okx, oky = (xi >= 0) & (xi < W2), (yi >= 0) & (yi < H2)
    out = np.full((h, w), np.nan, np.float32)
    out[np.ix_(oky, okx)] = d[np.ix_(yi[oky], xi[okx])]
    return np.where(np.isfinite(out) & (out > 0), out, np.nan).astype(np.float32)


def pnp_pose(pts, conf, K, keep: float = 0.5, n_max: int = 6000) -> tuple[np.ndarray, int]:
    """Study D's PnP, unchanged (experiments/study_d_gpu.py `pnp_pose`): the pose of the remembered view's camera in
    the current one (4 x 4, x_t = R x_f + t) from the current frame's pixels and their 3D points in the remembered
    view's frame (H x W x 3), by PnP RANSAC (EPnP, 1000 iterations, 2 pixels) with the intrinsics on the most confident
    half of the pixels (at most 6000, drawn with seed 0), refined on the inliers. Intrinsics in the project's
    convention (pixel centres at index + 0.5). Returns (pose, inliers); the pose is NaN when PnP fails."""
    import cv2
    conf = np.asarray(conf, float)
    pts = np.asarray(pts, float)
    H, Wd = conf.shape
    v, u = np.mgrid[0:H, 0:Wd]
    ok = np.isfinite(pts).all(-1) & (conf >= np.quantile(conf, 1 - keep))
    sel = np.flatnonzero(ok.ravel())
    if len(sel) > n_max:
        sel = np.random.default_rng(0).choice(sel, n_max, replace=False)
    T = np.full((4, 4), np.nan)
    if len(sel) < 6:
        return T, 0
    obj = pts.reshape(-1, 3)[sel].astype(np.float64)
    img = np.stack([u.ravel()[sel], v.ravel()[sel]], 1).astype(np.float64)   # OpenCV: centres at integer pixels
    Kc = np.array(K, float)
    Kc[0, 2] -= 0.5
    Kc[1, 2] -= 0.5
    ok_, rv, tv, inl = cv2.solvePnPRansac(obj, img, Kc, None, iterationsCount=1000, reprojectionError=2.0,
                                          flags=cv2.SOLVEPNP_EPNP)
    if not ok_ or inl is None or len(inl) < 6:
        return T, 0
    rv, tv = cv2.solvePnPRefineLM(obj[inl[:, 0]], img[inl[:, 0]], Kc, None, rv, tv)
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(rv)[0]
    T[:3, 3] = tv.ravel()
    return T, int(len(inl))


def join_pose(recon: Reconstruction, T, depth0, min_px: int = JOIN_MIN_PX):
    """`recon` (a pass's two views) with its relative pose replaced by T (the remembered view in the current one, in
    the pose source's units), T's translation scaled into the pass's units by the median over pixels of the pass's
    depth of the remembered view over the pose source's (`depth0`, the same framing): a projection depends only on the
    translation relative to the scene's depth, so the pose lands at the pass's scale. The depths, intrinsics and the
    remembered view's pose stay the pass's. Returns (reconstruction, info), or None when T is not finite or the two
    depths share fewer than `min_px` pixels."""
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.isfinite(T).all():
        return None
    d = np.asarray(recon.depth[0], np.float32)
    m = np.asarray(depth0, np.float32)
    if d.shape != m.shape:
        raise ValueError(f"the pass's map is {d.shape}, the pose source's {m.shape}")
    ok = np.isfinite(d) & (d > 0) & np.isfinite(m) & (m > 0)
    if int(ok.sum()) < int(min_px):
        return None
    s = float(np.median(d[ok] / m[ok]))
    Ts = T.copy()
    Ts[:3, 3] *= s
    c2w0 = np.asarray(recon.c2w[0], float)
    info = {"scale": s, "pixels": int(ok.sum()), "T_raw": T.tolist(), "T_used": Ts.tolist()}
    out = Reconstruction(recon.depth, (c2w0, c2w0 @ np.linalg.inv(Ts)), recon.K, recon.size,
                         recon.frame + "; the relative pose a pose source's, at the pass's scale",
                         recon.priors_used, dict(recon.ident) | {"break_pose": info}, recon.invalid)
    return out, info


class MASt3RPose:
    """MASt3R's pinned metric checkpoint through its own code (the clone at `MAST3R_COMMIT`, given by `clone` or the
    environment's MAST3R_SRC) as a pose source: `relative(remembered, current, camera)` gives the pose of the
    remembered view in the current one by study D's contract (the module's docstring) and the remembered view's own
    depth at the frame's size (for `join_pose`), or None when PnP finds no pose."""

    name = "pose:mast3r-metric-pnp"

    def __init__(self, device: str = "cuda", clone: str | None = None):
        import os
        import subprocess
        import sys
        from pathlib import Path

        import torch
        from huggingface_hub import HfApi
        src = Path(clone or os.environ.get("MAST3R_SRC", ""))
        if not (src / "mast3r").is_dir():
            raise SystemExit(f"no MASt3R clone at '{src}' (MAST3R_SRC)")
        code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True, text=True).stdout.strip()
        if code != MAST3R_COMMIT:
            raise SystemExit(f"MASt3R's code at {code}, pinned {MAST3R_COMMIT}")
        for p in (src, src / "dust3r"):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        from mast3r.model import AsymmetricMASt3R
        info = HfApi().model_info(MAST3R_REPO, revision=MAST3R_REVISION)
        if info.sha != MAST3R_REVISION:
            raise SystemExit(f"{MAST3R_REPO}: {info.sha}, pinned {MAST3R_REVISION}")
        self.torch, self.dev = torch, device
        self.model = AsymmetricMASt3R.from_pretrained(MAST3R_REPO, revision=MAST3R_REVISION).to(device).eval()
        self.ident = {"model": "MASt3R metric", "repo": MAST3R_REPO, "commit": info.sha, "code": code,
                      "card": torch.cuda.get_device_name(0) if device == "cuda" else device, "torch": torch.__version__,
                      "pose": "PnP RANSAC on the current frame's points in the remembered view's frame (study D)",
                      "licence": "CC BY-NC-SA 4.0"}

    def _view(self, rgb, i: int) -> dict:
        import torchvision.transforms as tvf
        from PIL import Image
        rgb = np.ascontiguousarray(rgb)
        h, w = rgb.shape[:2]
        sx, sy, ox, oy, (W2, H2) = mast3r_frame((w, h))
        img = Image.fromarray(rgb)
        rw, rh = int(round(w * sx)), int(round(h * sy))
        if (rw, rh) != (w, h):
            img = img.resize((rw, rh), Image.LANCZOS if max(w, h) > MAST3R_LONG else Image.BICUBIC)
        if (W2, H2) != (rw, rh):
            img = img.crop((int(ox), int(oy), int(ox) + W2, int(oy) + H2))
        norm = tvf.Compose([tvf.ToTensor(), tvf.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        return {"img": norm(img)[None], "true_shape": np.int32([[H2, W2]]), "idx": i, "instance": str(i)}

    def relative(self, remembered: Frame, current: Frame, camera: Camera) -> dict | None:
        import time

        from dust3r.inference import inference
        size = (int(camera.size[0]), int(camera.size[1]))
        for f in (remembered, current):
            if tuple(np.asarray(f.rgb).shape[:2]) != (size[1], size[0]):
                raise ValueError(f"frame {f.index} is not the camera's size {size}")
        sx, sy, ox, oy, msize = mast3r_frame(size)
        v0, v1 = self._view(remembered.rgb, 0), self._view(current.rgb, 1)
        t0 = time.perf_counter()
        with self.torch.no_grad():
            out = inference([(v0, v1), (v1, v0)], self.model, self.dev, batch_size=2, verbose=False)
        p1, p2 = out["pred1"], out["pred2"]
        pts0 = p1["pts3d"][0].float().cpu().numpy()                     # the remembered view's points, its frame
        tIn0 = p2["pts3d_in_other_view"][0].float().cpu().numpy()        # the current frame's, the remembered's frame
        conf = p2["conf"][0].float().cpu().numpy()
        Km = np.array(camera.K, float)
        Km[0] *= sx
        Km[1] *= sy
        Km[0, 2] -= ox
        Km[1, 2] -= oy
        Km[2] = (0.0, 0.0, 1.0)
        T, n = pnp_pose(tIn0, conf, Km)
        secs = time.perf_counter() - t0
        if not np.isfinite(T).all():
            return None
        return {"T": T, "depth0": model_to_frame(pts0[..., 2], size, sx, sy, ox, oy), "inliers": n,
                "seconds": secs, "model_size": list(msize)}
