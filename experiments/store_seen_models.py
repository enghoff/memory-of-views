"""Route 2's model-dependent parts (docs/route-store-seen.md, sections 4-7 and 10): the clip decoder, the
store's writer (SAM 2.1 hiera-L's automatic masks, DINO ViT-B/8 features pooled in each mask), the query's
vector read from its photo's canvas (arm A1) or from the crop's whole frame as an entry is (arm A5), and
arm A4's tracker. Run on the rented card; the decoder alone also runs
locally, on the synthetic fixture of tests/test_store_seen_models.py.

Frames are addressed by the annotation's index at 5 a second, `k`; a canonical clip's local frame for it is
`offset + 6k`, where `offset` is the clip's VQ2D `video_start_frame` less the canonical clip's own first
parent-video frame (section 10, K0). Frames come through an ffmpeg pipe, resized to `LONG` pixels on their
long side (the segmenter's input size), and are never written out except A4's short windows.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Iterator

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from store_seen import MAX_ENTRIES, Store, crop_pixels, track_answer, unit  # noqa: E402

LONG = 1024                                   # the working size: the segmenter's own input, long side
FEAT_HW = (384, 512)                          # DINO ViT-B/8's input, as RELOCATE (H x W)
POOL_HW = (96, 128)                           # the pooling grid: the 48 x 64 patch grid upsampled twice
RATIO = 6                                     # 30 fps frames per annotation frame (5 a second)
SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM_SHA = "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"
DINO_HUB = "facebookresearch/dino:7c446df5b9f45747937fb0d72314eb9f7b66930a"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
A4_REACH = 50                                 # A4: at most 50 frames each way from f*


# -- decoding ------------------------------------------------------------------------------------------------------
def probe(path: Path) -> dict:
    """The clip's size, frame rate and frame count (counted by packets when the header lacks it)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames,nb_read_packets", "-of", "json", str(path)],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    n = s.get("nb_frames") or s.get("nb_read_packets")
    return {"width": int(s["width"]), "height": int(s["height"]), "fps": num / den, "frames": int(n)}


def working_size(width: int, height: int, long: int = LONG) -> tuple[int, int]:
    """(w, h) with the long side `long` and the aspect kept, each rounded to whole pixels."""
    s = long / max(width, height)
    return int(round(width * s)), int(round(height * s))


def select_expr(indices: list[int]) -> str:
    """An ffmpeg `select` expression true exactly on `indices` (sorted, unique): a progression by modulus,
    anything else as a sum of equalities."""
    if len(indices) >= 3:
        step = indices[1] - indices[0]
        if step > 0 and all(b - a == step for a, b in zip(indices, indices[1:])):
            a, z = indices[0], indices[-1]
            return f"gte(n\\,{a})*lte(n\\,{z})*not(mod(n-{a}\\,{step}))"
    return "+".join(f"eq(n\\,{i})" for i in indices)


def ffmpeg_version(line: str) -> tuple[int, int] | None:
    """(major, minor) from `ffmpeg -version`'s first line; None for a build named by its git revision."""
    import re
    m = re.match(r"ffmpeg version n?(\d+)\.(\d+)", line.strip())
    return (int(m.group(1)), int(m.group(2))) if m else None


def passthrough(line: str) -> list[str]:
    """The option that passes the selected frames through unchanged: `-fps_mode` from ffmpeg 5.1 (and in a
    build named by its git revision, which is newer), `-vsync` before it. Ubuntu 22.04's ffmpeg 4.4 refuses
    `-fps_mode`; the rented pod's first smoke test, 17 November 2026, failed every decode on it."""
    v = ffmpeg_version(line)
    return ["-vsync", "passthrough"] if v is not None and v < (5, 1) else ["-fps_mode", "passthrough"]


_FFMPEG: list[str] = []


def _passthrough() -> list[str]:
    if not _FFMPEG:
        first = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True).stdout.split("\n")[0]
        _FFMPEG.extend(passthrough(first))
    return list(_FFMPEG)


def decode(path: Path, indices: list[int], size: tuple[int, int]) -> Iterator[tuple[int, np.ndarray]]:
    """The clip's local 30 fps frames `indices`, in order, as RGB arrays of `size` (w, h)."""
    want = sorted(set(int(i) for i in indices))
    if not want:
        return
    w, h = size
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-an", "-sn",
           "-vf", f"select='{select_expr(want)}',scale={w}:{h}:flags=bicubic", *_passthrough(),
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    nbytes = w * h * 3
    try:
        for i in want:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                raise RuntimeError(f"{path}: frame {i} is past the clip's end")
            yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def local_frame(k: int, offset: int) -> int:
    """The canonical clip's local 30 fps frame for annotation frame k."""
    return offset + RATIO * k


def crop_frames(path: Path, offset: int, crops: list[int], orig: tuple[int, int]) -> dict[int, np.ndarray]:
    """The queries' crop frames (annotation frames `crops`), decoded and resized exactly as kept frames are
    (`write_clip`), so that a query and the store's entry for the same region are encoded alike (section 6)."""
    ks = sorted(set(int(k) for k in crops))
    return {k: img for k, (_, img) in zip(ks, decode(path, [local_frame(k, offset) for k in ks], working_size(*orig)))}


def scale_box(box, frm: tuple[int, int], to: tuple[int, int]) -> list[float]:
    """A box x1 y1 x2 y2 from an image of size frm (w, h) to one of size to (w, h)."""
    sx, sy = to[0] / frm[0], to[1] / frm[1]
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


# -- the writer and the query's vector ------------------------------------------------------------------------------
class Models:
    """SAM 2.1 hiera-L (automatic masks and the box-prompted predictor) and DINO ViT-B/8, loaded once."""

    def __init__(self, sam_ckpt: Path, device: str = "cuda", grid: int = 32):
        import hashlib

        import torch
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        h = hashlib.sha256()
        with open(sam_ckpt, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        if h.hexdigest() != SAM_SHA:
            raise SystemExit(f"refused: {sam_ckpt} is not the pinned SAM 2.1 hiera-L checkpoint")
        self.torch, self.device, self.grid, self.sam_ckpt = torch, device, grid, str(sam_ckpt)
        self.sam = build_sam2(SAM_CFG, str(sam_ckpt), device=device)
        # SAM 2.1's defaults throughout; only the prompt batch is raised, which changes no output
        self.amg = SAM2AutomaticMaskGenerator(self.sam, points_per_side=grid, points_per_batch=256)
        self.pred = SAM2ImagePredictor(self.sam)
        self.dino = torch.hub.load(DINO_HUB, "dino_vitb8", trust_repo=True).to(device).eval()
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    def features(self, img: np.ndarray):
        """DINO ViT-B/8's last-layer patch tokens at 384 x 512, upsampled to the 96 x 128 pooling grid."""
        t = self.torch
        F = t.nn.functional
        x = t.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        x = F.interpolate(x, size=FEAT_HW, mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        with t.inference_mode():
            tok = self.dino.get_intermediate_layers(x, n=1)[0][:, 1:]          # (1, 48 * 64, 768)
        g = tok.reshape(1, FEAT_HW[0] // 8, FEAT_HW[1] // 8, -1).permute(0, 3, 1, 2)
        return F.interpolate(g.float(), size=POOL_HW, mode="bilinear", align_corners=False)[0]   # (768, 96, 128)

    def pool(self, masks: np.ndarray, feat) -> np.ndarray:
        """Each mask's features averaged over the pooling grid with the mask's coverage as weights."""
        t = self.torch
        m = t.from_numpy(masks.astype(np.float32)).to(self.device)[:, None]
        w = t.nn.functional.interpolate(m, size=POOL_HW, mode="area")[:, 0].flatten(1)    # (n, 12288)
        v = (w @ feat.flatten(1).T) / w.sum(1, keepdim=True).clamp_min(1e-12)
        return unit(v.cpu().numpy())

    def write(self, img: np.ndarray, orig: tuple[int, int]) -> dict:
        """One kept frame's entries: boxes in the original pixels, unit vectors, area shares, predicted IoUs."""
        t = self.torch
        h, w = img.shape[:2]
        with t.inference_mode(), t.autocast(device_type="cuda", dtype=t.bfloat16):
            ms = self.amg.generate(img)
        if not ms:
            return {"box": np.zeros((0, 4), np.float32), "vec": np.zeros((0, 768), np.float16),
                    "area": np.zeros(0, np.float16), "iou": np.zeros(0, np.float16)}
        ms = sorted(ms, key=lambda m: -m["predicted_iou"])[:MAX_ENTRIES]        # the cap of section 5
        masks = np.stack([m["segmentation"] for m in ms])
        vec = self.pool(masks, self.features(img))
        boxes = [scale_box([b[0], b[1], b[0] + b[2], b[1] + b[3]], (w, h), orig) for b in (m["bbox"] for m in ms)]
        return {"box": np.asarray(boxes, np.float32), "vec": vec.astype(np.float16),
                "area": np.asarray([m["area"] / (h * w) for m in ms], np.float16),
                "iou": np.asarray([m["predicted_iou"] for m in ms], np.float16)}

    def query_vec(self, img: np.ndarray, box) -> np.ndarray:
        """Section 6, step 1: the box-prompted mask with the highest predicted IoU on `img` (the box itself if
        empty), `img`'s features pooled inside it, exactly as `write` pools an entry. For arm A1 `img` is the
        photo's canvas (store_seen.query_canvas) and `box` the crop on it; for A5 the crop's whole frame at the
        working size and the crop box on it."""
        t = self.torch
        with t.inference_mode(), t.autocast(device_type="cuda", dtype=t.bfloat16):
            self.pred.set_image(img)
            masks, scores, _ = self.pred.predict(box=np.asarray(box, np.float32), multimask_output=True)
        m = masks[int(np.argmax(scores))] > 0
        if not m.any():
            x1, y1, x2, y2 = crop_pixels(tuple(float(v) for v in box), img.shape[1], img.shape[0])
            m = np.zeros(img.shape[:2], bool)
            m[y1:y2, x1:x2] = True
        return self.pool(m[None], self.features(img))[0]


def write_clip(models: Models, path: Path, offset: int, stride: int, last_q: int, orig: tuple[int, int],
               timing: list[float] | None = None) -> Store:
    """Section 5: the store of one clip, kept frames 0, stride, ... below its last query frame."""
    import time
    ks = list(range(0, last_q, stride))
    size = working_size(*orig)
    frames, boxes, vecs, areas, ious = [], [], [], [], []
    clock = time.perf_counter()
    for (j, img), k in zip(decode(path, [local_frame(k, offset) for k in ks], size), ks):
        e = models.write(img, orig)
        n = len(e["box"])
        frames.append(np.full(n, k, np.int32))
        boxes.append(e["box"]), vecs.append(e["vec"]), areas.append(e["area"]), ious.append(e["iou"])
        if timing is not None:
            models.torch.cuda.synchronize()
            now = time.perf_counter()
            timing.append(now - clock)
            clock = now
    cat = lambda xs, shape, dt: np.concatenate(xs) if xs else np.zeros(shape, dt)
    return Store(cat(frames, 0, np.int32), cat(boxes, (0, 4), np.float32), cat(vecs, (0, 768), np.float16),
                 cat(areas, 0, np.float16), cat(ious, 0, np.float16), stride)


# -- arm A4: tracking at answer time (offline) ----------------------------------------------------------------------
def track_window(models: Models, path: Path, offset: int, fstar: int, box_orig, q: int, orig: tuple[int, int],
                 tmp: Path, score: float):
    """A4: SAM 2.1 hiera-L's video predictor over annotation frames max(0, f*-50) .. min(q-1, f*+50) of the
    clip, prompted with f*'s box; empty where no mask pixel is above SAM 2's threshold (logit 0)."""
    import shutil

    from PIL import Image
    from sam2.build_sam import build_sam2_video_predictor

    lo, hi = max(0, fstar - A4_REACH), min(q - 1, fstar + A4_REACH)
    ks = list(range(lo, hi + 1))
    size = working_size(*orig)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for (j, img), k in zip(decode(path, [local_frame(k, offset) for k in ks], size), ks):
        Image.fromarray(img).save(tmp / f"{k - lo:05d}.jpg", quality=95)
    if not hasattr(models, "video"):
        models.video = build_sam2_video_predictor(SAM_CFG, models.sam_ckpt, device=models.device)
    t = models.torch
    boxes: dict[int, list[float] | None] = {}
    with t.inference_mode(), t.autocast(device_type="cuda", dtype=t.bfloat16):
        state = models.video.init_state(video_path=str(tmp))
        models.video.add_new_points_or_box(state, frame_idx=fstar - lo, obj_id=1,
                                           box=np.asarray(scale_box(box_orig, orig, size), np.float32))
        for reverse in (False, True):
            for fi, _, logits in models.video.propagate_in_video(state, start_frame_idx=fstar - lo, reverse=reverse):
                m = (logits[0, 0] > 0).cpu().numpy()
                if m.any():
                    ys, xs = np.nonzero(m)
                    boxes[lo + fi] = scale_box([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], size, orig)
                else:
                    boxes[lo + fi] = None
        models.video.reset_state(state)
    shutil.rmtree(tmp, ignore_errors=True)
    return track_answer(boxes, fstar, score)


# ======================================================================================================================
# The fallback benchmark, `--bench amb` (docs/route-store-seen.md, "Fallback data if Ego4D does not come"). Nothing
# above is changed by it. EPIC's videos run at 50, 59.94 or 29.97 frames a second, so kept frames are found by time
# (store_seen.grid_native) and decoded by native index, and each video's every frame the questions need -- crops,
# options and R1's moments -- is selected by its own index in the same decoding pass as the store's kept frames,
# so that the video is decoded once and deleted once its one encoding is done (point 8).
# ======================================================================================================================

from fractions import Fraction  # noqa: E402

from store_seen import (PAD, SEED, Places, amb_native, fps_of, frac_box, grid_end, grid_native,  # noqa: E402
                        photo_window, query_canvas, snap_to_grid)

EXTRA_CHUNK = 1500            # indices in one ffmpeg `select` sum at most (the longest video needs 132)


def probe_amb(path: Path) -> dict:
    """`probe`, with the frame rate exact: r_frame_rate as a fraction string, and avg_frame_rate beside it."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,nb_read_packets,codec_name",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    n = s.get("nb_frames") or s.get("nb_read_packets")
    return {"width": int(s["width"]), "height": int(s["height"]), "rate": s["r_frame_rate"],
            "avg_rate": s.get("avg_frame_rate"), "frames": int(n), "codec": s.get("codec_name")}


def grid_select_expr(fps, stride: int, end: int) -> str:
    """An ffmpeg `select` expression true exactly on the native frames of kept samples 0, stride, ... below grid
    index `end` (store_seen.grid_native in closed form). With fps = P/Q, sample j's frame is
    ceil((A j - B) / C), A = 2 s P, B = 5 Q, C = 10 Q; frame n's only candidate is j = floor((C (n-1) + B) / A) + 1.
    Every quantity is an integer below 2**53 and every quotient's distance from a whole number is far above a
    double's rounding, so the expression is exact."""
    f = fps_of(fps)
    P, Q = f.numerator, f.denominator
    A, B, C = 2 * stride * P, 5 * Q, 10 * Q
    J = len(range(0, end, stride))
    j = f"(floor(({C}*(n-1)+{B})/{A})+1)"
    return f"eq(n\\,ceil(({A}*{j}-{B})/{C}))*lt({j}\\,{J})"


def decode_exact(path: Path, expr: str, want: list[int], size: tuple[int, int], exact_tail: bool = True):
    """The native frames `want` (sorted, unique), selected by `expr`, as RGB arrays of `size` (w, h): the
    expression must select exactly these, so a missing frame and (with `exact_tail`, which reads to the video's
    end) a frame more than asked both fail."""
    w, h = size
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-an", "-sn",
           "-vf", f"select='{expr}',scale={w}:{h}:flags=bicubic", *_passthrough(),
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    nbytes = w * h * 3
    try:
        for i in want:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                raise RuntimeError(f"{path}: native frame {i} did not come (past the end, or not selected)")
            yield i, np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        if exact_tail:
            if proc.stdout.read(1):
                raise RuntimeError(f"{path}: the selection gave more frames than the {len(want)} asked")
            if proc.wait() != 0:
                raise RuntimeError(f"{path}: ffmpeg ended with exit {proc.returncode}")
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def decode_frames(path: Path, indices, size: tuple[int, int]) -> dict[int, np.ndarray]:
    """Native frames by index, any set of them, in chunks of `EXTRA_CHUNK`, each pass checked as exact."""
    want = sorted(set(int(i) for i in indices))
    out: dict[int, np.ndarray] = {}
    for c in range(0, len(want), EXTRA_CHUNK):
        part = want[c:c + EXTRA_CHUNK]
        out.update(decode_exact(path, select_expr(part) if len(part) > 1 else f"eq(n\\,{part[0]})", part, size))
    return out


def union_select_expr(grid_expr: str, extra: list[int]) -> str:
    """One selection for the store's kept frames and the questions' own frames (a frame both is selected once)."""
    if not extra:
        return grid_expr
    extra_expr = select_expr(extra) if len(extra) > 1 else f"eq(n\\,{extra[0]})"
    return f"gt(({grid_expr})+({extra_expr})\\,0)"


class AmbModels(Models):
    """The study's models with the class token the place chooser reads (point 4): the DINO ViT-B/8 class token
    of the same 384 x 512 pass whose patch tokens are pooled, unit length."""

    def tokens(self, img: np.ndarray):
        """`features`' pooling grid and the pass's class token (unit length, numpy)."""
        t = self.torch
        F = t.nn.functional
        x = t.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1)[None].float() / 255.0
        x = F.interpolate(x, size=FEAT_HW, mode="bilinear", align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        with t.inference_mode():
            out = self.dino.get_intermediate_layers(x, n=1)[0]                  # (1, 1 + 48 * 64, 768), normed
        g = out[:, 1:].reshape(1, FEAT_HW[0] // 8, FEAT_HW[1] // 8, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(g.float(), size=POOL_HW, mode="bilinear", align_corners=False)[0]
        return grid, unit(out[0, 0].float().cpu().numpy())

    def cls(self, img: np.ndarray) -> np.ndarray:
        return self.tokens(img)[1]

    def write_amb(self, img: np.ndarray, orig: tuple[int, int]) -> dict:
        """`write`'s entries for one kept frame, and the frame's class token, kept whether or not it holds any."""
        t = self.torch
        h, w = img.shape[:2]
        grid, cls = self.tokens(img)
        with t.inference_mode(), t.autocast(device_type="cuda", dtype=t.bfloat16):
            ms = self.amg.generate(img)
        if not ms:
            return {"box": np.zeros((0, 4), np.float32), "vec": np.zeros((0, 768), np.float16),
                    "area": np.zeros(0, np.float16), "iou": np.zeros(0, np.float16), "cls": cls}
        ms = sorted(ms, key=lambda m: -m["predicted_iou"])[:MAX_ENTRIES]
        vec = self.pool(np.stack([m["segmentation"] for m in ms]), grid)
        boxes = [scale_box([b[0], b[1], b[0] + b[2], b[1] + b[3]], (w, h), orig) for b in (m["bbox"] for m in ms)]
        return {"box": np.asarray(boxes, np.float32), "vec": vec.astype(np.float16),
                "area": np.asarray([m["area"] / (h * w) for m in ms], np.float16),
                "iou": np.asarray([m["predicted_iou"] for m in ms], np.float16), "cls": cls}

    def query_and_cls(self, canvas: np.ndarray, box) -> tuple[np.ndarray, np.ndarray]:
        """A crop's vector exactly as `query_vec` makes it (section 6, step 1), and the canvas's class token
        (C1 reads it)."""
        return self.query_vec(canvas, box), self.cls(canvas)


def amb_needs(video: dict, end: int | None = None) -> dict[str, list[int]]:
    """The native frames a video's questions need, by what reads them: the crops', the options' and R1's (R1's
    grid index kept below the grid's `end`)."""
    fps, ext = video["fps"], video["ext"]
    crops = [amb_native(f, fps, ext) for q in video["questions"] for f, _ in q["crops"]]
    opts = [amb_native(f, fps, ext) for q in video["questions"] for fs in q["options"].values() for f in fs]
    r1 = [grid_native(r1_index(q["r1"], ext, end), fps) for q in video["questions"] if q.get("r1") is not None]
    return {"crops": crops, "options": opts, "r1": r1}


def r1_index(n: int, ext: int, end: int | None) -> int:
    """R1's grid index for EPIC's frame number n, inside the video's grid."""
    k = snap_to_grid(n, ext)[0]
    return k if end is None else min(k, end - 1)


def k0_video(video: dict, p: dict) -> tuple[list[str], list[str]]:
    """K0 on one arrived video (point 7). Stops: its rate is not EPIC's exactly, or a native frame the questions
    need lies past its end (each is decoded by index and must be exact, never accepted within a tolerance).
    Reported: its decoded length differs from EPIC's duration by more than one second (the tail only), or its
    average rate differs from its rate."""
    stop, notes = [], []
    fps = fps_of(video["fps"])
    if Fraction(p["rate"]) != fps:
        stop.append(f"rate {p['rate']} is not EPIC's {video['fps']}")
    if p.get("avg_rate") and p["avg_rate"] != "0/0" and Fraction(p["avg_rate"]) != Fraction(p["rate"]):
        notes.append(f"average rate {p['avg_rate']} differs from {p['rate']}")
    if abs(p["frames"] / fps - video["duration"]) > 1.0:
        notes.append(f"{p['frames']} frames at {fps} is {float(p['frames'] / fps):.2f} s, EPIC says {video['duration']}")
    need = [i for v in amb_needs(video, grid_end(p["frames"], fps)).values() for i in v]
    if need and max(need) >= p["frames"]:
        stop.append(f"native frame {max(need)} is needed and the video has {p['frames']}")
    return stop, notes


def amb_encode_video(models: "AmbModels", path: Path, video: dict, stride: int, k7: bool = False,
                     timing: dict | None = None) -> dict:
    """One video's whole encoding before it is deleted (point 8): its store and place vectors at `stride`
    (kept frames by time, from frame 0 to its end), and, selected by their own indices in the same decoding pass
    (independently of the store's sampling), every question's crops (each crop's vector at margin 0, A1c's, and at ss.PAD, A1's, with each canvas's class
    token for C1), its options' and R1's class tokens. With `k7`, each crop's vectors are made again with every
    pixel outside its window replaced by noise (K7 on development). Returns arrays for np.savez."""
    import time
    p = probe_amb(path)
    stop, notes = k0_video(video, p)
    if stop:
        raise SystemExit(f"K0 failed on {video['id']}: " + "; ".join(stop))
    fps, orig = fps_of(video["fps"]), (p["width"], p["height"])
    size = working_size(*orig)
    end = grid_end(p["frames"], fps)
    ks = list(range(0, end, stride))
    extra = sorted({i for v in amb_needs(video, end).values() for i in v})
    if len(extra) > EXTRA_CHUNK:
        raise SystemExit(f"{video['id']}: {len(extra)} frames for its questions, more than one selection holds")
    grid_at = {grid_native(k, fps): k for k in ks}
    want = sorted(set(grid_at) | set(extra))
    wanted = set(extra)
    extras: dict[int, np.ndarray] = {}
    frames, boxes, vecs, areas, ious, cls, secs = [], [], [], [], [], [], []
    clock0 = clock = time.perf_counter()
    for i, img in decode_exact(path, union_select_expr(grid_select_expr(fps, stride, end), extra), want, size):
        if i in wanted:
            extras[i] = img
        if i not in grid_at:
            continue
        e = models.write_amb(img, orig)
        frames.append(np.full(len(e["box"]), grid_at[i], np.int32))
        boxes.append(e["box"]), vecs.append(e["vec"]), areas.append(e["area"]), ious.append(e["iou"])
        cls.append(e["cls"])
        models.torch.cuda.synchronize()
        now = time.perf_counter()
        secs.append(now - clock)
        clock = now
    store_s = time.perf_counter() - clock0
    t1 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    out: dict[str, np.ndarray] = {}
    k7_worst, per_q = 0.0, {}
    sync = models.torch.cuda.synchronize

    def timed(f, *args):
        t = time.perf_counter()
        r = f(*args)
        sync()
        return r, time.perf_counter() - t
    for q in video["questions"]:
        qid, vs = q["qid"], {"a1c": [], "a1": [], "c1c": [], "c1": []}
        took = {"a1c_query_s": 0.0, "a1_query_s": 0.0, "options_s": 0.0}
        for f, b in q["crops"]:
            img = extras[amb_native(f, fps, video["ext"])]
            box = frac_box(b, size)
            for pad, arm, ctl in ((0.0, "a1c", "c1c"), (PAD, "a1", "c1")):
                (canvas, cbox, v), dt = timed(lambda pad=pad: (lambda c: (*c, models.query_vec(*c)))(
                    query_canvas(img, box, pad)))
                took[f"{arm}_query_s"] += dt
                vs[arm].append(v), vs[ctl].append(models.cls(canvas))
                if k7:
                    x1, y1, x2, y2 = photo_window(box, size[0], size[1], pad)
                    noisy = rng.integers(0, 256, img.shape, dtype=np.uint8)
                    noisy[y1:y2, x1:x2] = img[y1:y2, x1:x2]
                    k7_worst = max(k7_worst, float(np.abs(models.query_vec(*query_canvas(noisy, box, pad)) - v).max()))
        for key, rows in vs.items():
            out[f"{qid}|{key}"] = np.asarray(rows, np.float16)
        for lid, fs in q["options"].items():
            rows, dt = timed(lambda fs=fs: [models.cls(extras[amb_native(f, fps, video["ext"])]) for f in fs])
            took["options_s"] += dt
            out[f"{qid}|opt|{lid}"] = np.asarray(rows, np.float16)
        if q.get("r1") is not None:
            k = r1_index(q["r1"], video["ext"], end)
            out[f"{qid}|r1"] = models.cls(extras[grid_native(k, fps)])[None].astype(np.float16)
            took["r1_snap_s"] = float(abs(Fraction(k, 5) - Fraction(int(q["r1"]) - 1, int(video["ext"]))))
        per_q[qid] = took
    sync()
    q_s = time.perf_counter() - t1
    cat = lambda xs, shape, dt: np.concatenate(xs) if xs else np.zeros(shape, dt)  # noqa: E731
    out.update(frame=cat(frames, 0, np.int32), box=cat(boxes, (0, 4), np.float32), vec=cat(vecs, (0, 768), np.float16),
               area=cat(areas, 0, np.float16), iou=cat(ious, 0, np.float16), stride=np.int32(stride),
               place_frame=np.asarray(ks, np.int32), place_vec=np.asarray(cls, np.float16).reshape(len(ks), -1),
               end=np.int32(end))
    if timing is not None:
        timing.update(kept=len(ks), store_s=store_s, sec_per_kept=float(np.mean(secs)) if secs else None,
                      write_s=float(np.sum(secs)),
                      questions_s=q_s, questions=len(video["questions"]), frames=p["frames"], rate=p["rate"],
                      codec=p.get("codec"), size=list(orig), k0_notes=notes, extras=len(extras), end=end,
                      k7_max_abs_difference=k7_worst if k7 else None, per_question=per_q)
    return out


def amb_places(z) -> Places:
    return Places(z["place_frame"], z["place_vec"])
