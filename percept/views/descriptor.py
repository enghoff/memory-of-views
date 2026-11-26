"""The region descriptor of the memory of views (docs/memory-of-views.md, section 2): one unit vector per region,
by which a thing shown in a photo is found again among the stored regions.

    class Descriptor:
        name: str; dim: int; ident: dict
        def describe(self, rgb, boxes, window=None) -> (n, dim) float16 unit vectors

`rgb` is one picture, `boxes` its regions' boxes (x1 y1 x2 y2 in pixel edges). `window`, for a query photo, is the
photo's declared window: no pixel outside it is read (outside it the encoder sees its mean colour).

**D3** (store coverage's choice, on six of the 26 development units): DINOv2 ViT-B/14 with registers on a square
crop of each box -- centred on it, 1.5 times its longer side, at least 16 pixels, the encoder's mean colour where
it leaves the picture -- resized to side 224 (bilinear, antialiased); the vector is the mean of the patch tokens
whose centres lie inside the box (the cell holding the box's centre when none does), unit length, half precision.
The crop and pooling geometry is pure numpy (`crop_window`, `box_tokens`); the encoder is torch, under fp16
autocast as store coverage ran it. Ported from experiments/store_coverage.py and store_coverage_gpu.py (`Encoder`).

**The whole-view vector** (`describe_view`, the store's frames-only mode, docs/s7-relocalisation.md section 3): the
same network on the whole frame, resized to a 518-pixel long side with the short side the nearest multiple of the
14-pixel patch (`view_input_size`: 518 x 294 for a 512 x 288 frame; bilinear, antialiased), the mean of all its patch
tokens, unit length, half precision, under the same fp16 autocast.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

DINOV2_REF = "facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINOV2_ARCH = "dinov2_vitb14_reg"
WEIGHTS = "dinov2_vitb14_reg4_pretrain.pth"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCH = 14                    # DINOv2's patch
FACTOR = 1.5                  # the crop's side over the box's longer side
SIDE = 224                    # the encoder's input side
MIN_SIDE = 16.0               # a crop's least side, in pixels of a 512-pixel frame
BATCH = 256
VIEW_LONG = 518               # the whole-view vector's input: long side, the short side a multiple of PATCH
VIEW_BATCH = 32


def view_input_size(size, long: int = VIEW_LONG, patch: int = PATCH) -> tuple[int, int]:
    """(width, height) the whole frame is resized to for its whole-view vector: the long side `long`, the short side
    scaled alike and rounded to the nearest multiple of the patch (at least one patch)."""
    w, h = int(size[0]), int(size[1])
    if w >= h:
        return long, max(patch, int(round(h * long / w / patch)) * patch)
    return max(patch, int(round(w * long / h / patch)) * patch), long


def crop_window(box, factor: float = FACTOR, min_side: float = MIN_SIDE) -> tuple[int, int, int]:
    """The square crop of a box: centred on it, side = factor x its longer side (at least `min_side`), rasterised
    outwards to whole pixels. Returns (x0, y0, side) in the picture's pixels; it may leave the picture."""
    x1, y1, x2, y2 = (float(v) for v in box)
    side = max(factor * max(x2 - x1, y2 - y1), float(min_side))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    x0, y0 = int(np.floor(cx - side / 2.0)), int(np.floor(cy - side / 2.0))
    s = int(np.ceil(cx + side / 2.0)) - x0
    s = max(s, int(np.ceil(cy + side / 2.0)) - y0)
    return x0, y0, s


def box_tokens(box, factor: float = FACTOR, side: int = SIDE, min_side: float = MIN_SIDE, patch: int = PATCH) -> np.ndarray:
    """The encoder's patch cells (row-major, (side // patch)^2) whose centres lie inside the box once the crop is
    resized to `side`; the cell holding the box's centre when none does."""
    x0, y0, s = crop_window(box, factor, min_side)
    g = side // patch
    k = side / float(s)
    x1, y1, x2, y2 = ((float(box[0]) - x0) * k, (float(box[1]) - y0) * k, (float(box[2]) - x0) * k, (float(box[3]) - y0) * k)
    c = (np.arange(g) + 0.5) * patch
    inx, iny = (c >= x1) & (c < x2), (c >= y1) & (c < y2)
    m = np.outer(iny, inx)
    if not m.any():
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        m[min(max(int(cy // patch), 0), g - 1), min(max(int(cx // patch), 0), g - 1)] = True
    return m.reshape(-1)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


class D3:
    """DINOv2 ViT-B/14 (registers), patch tokens pooled inside the box of a 1.5 x crop at side 224."""

    name = "D3"
    dim = 768

    def __init__(self, device: str = "cuda", factor: float = FACTOR, side: int = SIDE, min_side: float = MIN_SIDE):
        import torch
        self.torch, self.device = torch, device
        self.factor, self.side, self.min_side = float(factor), int(side), float(min_side)
        self.model = torch.hub.load(DINOV2_REF, DINOV2_ARCH, trust_repo=True).to(device).eval()
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
        ck = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS
        if not ck.exists():
            raise SystemExit(f"the loaded checkpoint {ck} is not where the hub keeps it: refused")
        self.ident = {"descriptor": "D3: DINOv2 ViT-B/14 with registers, patch tokens pooled inside the box",
                      "ref": DINOV2_REF, "arch": DINOV2_ARCH, "weights": WEIGHTS, "weights_sha256": _sha256(ck),
                      "crop_factor": self.factor, "side": self.side, "min_side": self.min_side,
                      "chosen_on": "six of the 26 development units (store coverage)"}

    def _frame(self, img: np.ndarray, window=None):
        t = self.torch
        x = t.from_numpy(np.ascontiguousarray(img)).to(self.device).permute(2, 0, 1).float() / 255.0
        x = (x - self.mean) / self.std                                  # 0 is the encoder's mean colour
        if window is not None:
            x1, y1, x2, y2 = (int(v) for v in window)
            m = t.zeros_like(x[:1], dtype=t.bool)
            m[:, y1:y2, x1:x2] = True
            x = x * m
        return x

    def _crops(self, x, boxes: np.ndarray):
        t = self.torch
        F = t.nn.functional
        h, w = x.shape[1:]
        win = [crop_window(b, self.factor, self.min_side) for b in boxes]
        pad = max([0] + [max(-x0, -y0, x0 + s - w, y0 + s - h) for x0, y0, s in win])
        xp = F.pad(x[None], (pad, pad, pad, pad), value=0.0)[0] if pad else x
        out = [F.interpolate(xp[None, :, y0 + pad:y0 + pad + s, x0 + pad:x0 + pad + s], size=(self.side, self.side),
                             mode="bilinear", align_corners=False, antialias=True)[0] for x0, y0, s in win]
        return t.stack(out)

    def _forward(self, cr, masks) -> np.ndarray:
        t = self.torch
        out = []
        for i in range(0, len(cr), BATCH):
            with t.inference_mode(), t.autocast(device_type="cuda", dtype=t.float16, enabled=self.device == "cuda"):
                o = self.model.forward_features(cr[i:i + BATCH])
            p = o["x_norm_patchtokens"].float()
            m = masks[i:i + BATCH].float()
            b = (m[:, :, None] * p).sum(1) / m.sum(1, keepdim=True).clamp_min(1.0)
            out.append(b / b.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        return t.cat(out).cpu().numpy().astype(np.float16)

    def describe(self, rgb: np.ndarray, boxes, window=None) -> np.ndarray:
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        if not len(boxes):
            return np.zeros((0, self.dim), np.float16)
        x = self._frame(rgb, window)
        masks = self.torch.from_numpy(np.stack([box_tokens(b, self.factor, self.side, self.min_side) for b in boxes])
                                      ).to(self.device)
        return self._forward(self._crops(x, boxes), masks)

    def describe_view(self, rgbs: list) -> np.ndarray:
        """The whole-view vector of each frame (all frames one size): (n, dim) float16 unit vectors."""
        t = self.torch
        F = t.nn.functional
        if not len(rgbs):
            return np.zeros((0, self.dim), np.float16)
        h, w = np.asarray(rgbs[0]).shape[:2]
        W, H = view_input_size((w, h))
        out = []
        for i in range(0, len(rgbs), VIEW_BATCH):
            x = t.stack([self._frame(r) for r in rgbs[i:i + VIEW_BATCH]])
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False, antialias=True)
            with t.inference_mode(), t.autocast(device_type="cuda", dtype=t.float16, enabled=self.device == "cuda"):
                o = self.model.forward_features(x)
            b = o["x_norm_patchtokens"].float().mean(1)
            out.append(b / b.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        return t.cat(out).cpu().numpy().astype(np.float16)
