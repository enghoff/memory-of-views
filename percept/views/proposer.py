"""The region proposer of the memory of views (docs/memory-of-views.md, section 2): the regions of one kept frame
that the store keeps.

    class Proposer:
        name: str; ident: dict
        def propose(self, rgb) -> Regions       # boxes, masks and scores in the frame's own pixels

**Sam21Auto** is route 2's writer: SAM 2.1 hiera-L's automatic masks on the frame resized to a 1,024-pixel working
size (bicubic), a 32 x 32 grid of point prompts, bfloat16, SAM 2.1's defaults otherwise, the 200 regions of
highest predicted IoU kept, in that order. Boxes are mapped back to the frame's pixels; a mask is mapped back by
2 x 2 blocks (a pixel is in it when at least two of its four are). The prompts are decoded 64 at a time so that an
8 GB card does not spill into system memory (route 2 used 256 on a larger card; the batch changes no output by
design, and study J2's check K3 measured the two at a median overlap of 0.999). Ported from
experiments/store_seen_models.py (`Models`) and experiments/study_j_gpu.py (`JModels.write_masks`, `up2`, `down2`).

**Sam3Detector** is the writer the store proposals screen chose (docs/store-proposals.md, its Result and follow-up):
SAM 3's image detector given the one concept "object", every query's box ranked by its score, through the screen's
filter (`detector_keep`: clipped to the frame, a box with a side under 4 pixels or covering more than half the frame
dropped, class-agnostic non-maximum suppression at IoU 0.7 in score order), the first 50 kept (the follow-up's count).
Each kept box keeps SAM 3's own mask for it (its mask head's sigmoid above 0.5 at the frame's size), so the store's
masks are the writer's. Ported from experiments/store_proposals_gpu.py (`Sam3`, `box_filter`); tests hold the filter
to the screen's and the boxes to the screen's kept proposals.

`GivenRegions` hands back regions made elsewhere: tests, and a proposer whose output was saved. `make` builds a
writer by name (`sam3`, the default since 24 November 2026, or `sam21`, which wrote the 108 stores the floors
were set on).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from percept.views import weights as WG

WORK = 1024                   # the working size: the segmenter's own input, long side
GRID = 32                     # point prompts a side
MAX_REGIONS = 200             # regions kept per kept frame, the highest predicted IoU first
SAM_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
SAM_SHA = "2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318"


@dataclass
class Regions:
    box: np.ndarray               # (n, 4) float32, x1 y1 x2 y2 in the frame's pixel edges
    mask: np.ndarray | None       # (n, h, w) bool at the frame's size, or None when the proposer gives boxes only
    score: np.ndarray             # (n,) the proposer's own confidence (SAM's predicted IoU)

    def __len__(self) -> int:
        return len(self.box)


class GivenRegions:
    """Regions made elsewhere, by frame content hash or in call order."""
    name = "given"

    def __init__(self, regions: list, ident: dict | None = None):
        self._r, self._i, self.ident = list(regions), 0, dict(ident or {"proposer": "given regions"})

    def propose(self, rgb: np.ndarray) -> Regions:
        r = self._r[self._i]
        self._i += 1
        return r


def scale_box(box, frm: tuple, to: tuple) -> list:
    """A box x1 y1 x2 y2 from an image of size frm (w, h) to one of size to (w, h)."""
    sx, sy = to[0] / frm[0], to[1] / frm[1]
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


def down2(masks: np.ndarray) -> np.ndarray:
    """(n, 2h, 2w) masks at (n, h, w): a pixel is in when at least two of its four are."""
    n, h2, w2 = masks.shape
    return masks.reshape(n, h2 // 2, 2, w2 // 2, 2).sum((2, 4)) >= 2


class Sam21Auto:
    """SAM 2.1 hiera-L's automatic masks, as route 2's writer ran them."""

    name = "sam2.1-hiera-l-auto-32"

    def __init__(self, ckpt: Path, device: str = "cuda", grid: int = GRID, points_per_batch: int = 64):
        import torch
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2
        h = hashlib.sha256()
        with open(ckpt, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        if h.hexdigest() != SAM_SHA:
            raise SystemExit(f"refused: {ckpt} is not the pinned SAM 2.1 hiera-L checkpoint")
        self.torch, self.device = torch, device
        self.sam = build_sam2(SAM_CFG, str(ckpt), device=device)
        self.amg = SAM2AutomaticMaskGenerator(self.sam, points_per_side=grid, points_per_batch=points_per_batch)
        self.ident = {"proposer": "SAM 2.1 hiera-L automatic masks", "weights_sha256": SAM_SHA, "prompt_grid": grid,
                      "prompt_batch": points_per_batch, "working_size": WORK, "max_regions": MAX_REGIONS,
                      "precision": "bfloat16", "card": torch.cuda.get_device_name(0) if device == "cuda" else device}

    def propose(self, rgb: np.ndarray) -> Regions:
        import cv2
        t = self.torch
        h0, w0 = rgb.shape[:2]
        if h0 != w0 or WORK % h0 or WORK // h0 != 2:
            raise ValueError("this writer is set up for square frames of half the working size (512 pixels)")
        img = cv2.resize(rgb, (WORK, WORK), interpolation=cv2.INTER_CUBIC)
        with t.inference_mode(), t.autocast(device_type="cuda", dtype=t.bfloat16):
            ms = self.amg.generate(img)
        if not ms:
            return Regions(np.zeros((0, 4), np.float32), np.zeros((0, h0, w0), bool), np.zeros(0, np.float16))
        ms = sorted(ms, key=lambda m: -m["predicted_iou"])[:MAX_REGIONS]
        masks = down2(np.stack([m["segmentation"] for m in ms]))
        boxes = [scale_box([b[0], b[1], b[0] + b[2], b[1] + b[3]], (WORK, WORK), (w0, h0)) for b in (m["bbox"] for m in ms)]
        return Regions(np.asarray(boxes, np.float32), masks, np.asarray([m["predicted_iou"] for m in ms], np.float16))


# -- SAM 3's detector ----------------------------------------------------------------------------------------------

SAM3_SHA = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"   # facebook/sam3 sam3.pt (the screen's)
SAM3_CKPT = str(WG.checkpoint(WG.SAM3))     # resolved at import; `default_checkpoint` resolves at the call
SAM3_SRC = WG.sam3_source()                 # github.com/facebookresearch/sam3 at f1647e8d (the screen's); None: installed
SAM3_CONCEPT = "object"
SAM3_BOXES = 50                               # boxes kept a kept frame (the screen's follow-up)
MIN_SIDE_PX = 4.0                             # a detector box narrower than this, in the frame's pixels, is dropped
MAX_AREA = 0.5                                # ... and one covering more than this share of the frame
NMS_IOU = 0.7                                 # class-agnostic suppression among the detector's boxes


def detector_keep(boxes, scores, size: tuple, cap: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The screen's filter on a detector's boxes (x1 y1 x2 y2) and scores in a frame of `size` (w, h): clipped to the
    frame; thin boxes, boxes over half the frame and non-finite scores dropped; class-agnostic NMS at NMS_IOU in score
    order (ties: the earlier); the first `cap`. Returns the kept rows' positions in the input, their clipped boxes
    (float32) and scores (float32), best first. Pure numpy: equal to store_proposals_gpu.box_filter on a square frame."""
    w0, h0 = float(size[0]), float(size[1])
    b = np.asarray(boxes, np.float64).reshape(-1, 4).copy()
    b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0.0, w0)
    b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0.0, h0)
    s = np.asarray(scores, np.float64).reshape(-1)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    ok = (w >= MIN_SIDE_PX) & (h >= MIN_SIDE_PX) & (w * h <= MAX_AREA * w0 * h0) & np.isfinite(s)
    pos, b, s = np.flatnonzero(ok), b[ok], s[ok]
    order = np.argsort(-s, kind="stable")
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    alive, keep = np.ones(len(b), bool), []
    for i in order:
        if not alive[i]:
            continue
        keep.append(i)
        if len(keep) >= cap:
            break
        x1 = np.maximum(b[i, 0], b[:, 0]); y1 = np.maximum(b[i, 1], b[:, 1])      # noqa: E702
        x2 = np.minimum(b[i, 2], b[:, 2]); y2 = np.minimum(b[i, 3], b[:, 3])      # noqa: E702
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        alive &= ~(inter / np.maximum(area[i] + area - inter, 1e-12) > NMS_IOU)
        alive[i] = False
    keep = np.asarray(keep, np.int64)
    return pos[keep], b[keep].astype(np.float32), s[keep].astype(np.float32)


class Sam3Detector:
    """SAM 3's image detector on the concept "object": the screen's filter, the first `boxes` kept, each with SAM 3's
    own mask. `processor` may be given (tests); otherwise the pinned checkpoint is loaded."""

    name = "sam3-detector-object"

    def __init__(self, ckpt: Path | str | None = None, device: str = "cuda", boxes: int = SAM3_BOXES,
                 src: str | None = SAM3_SRC, processor=None, check_sha: bool = True):
        import torch
        ckpt = ckpt or default_checkpoint("sam3")
        self.torch, self.device, self.boxes = torch, device, int(boxes)
        if processor is None:
            import sys
            if check_sha:
                h = hashlib.sha256()
                with open(ckpt, "rb") as f:
                    for block in iter(lambda: f.read(1 << 24), b""):
                        h.update(block)
                if h.hexdigest() != SAM3_SHA:
                    raise SystemExit(f"refused: {ckpt} is not the pinned SAM 3 checkpoint")
            if src and src not in sys.path:
                sys.path.insert(0, src)
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
            m = build_sam3_image_model(checkpoint_path=str(ckpt), load_from_HF=False, device=device)
            processor = Sam3Processor(m, device=device, confidence_threshold=0.0)
        self.proc = processor
        card = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else device
        self.ident = {"proposer": "SAM 3 image detector, concept 'object'", "weights_sha256": SAM3_SHA,
                      "concept": SAM3_CONCEPT, "boxes": self.boxes, "resolution": 1008, "precision": "bfloat16",
                      "filter": {"min_side_px": MIN_SIDE_PX, "max_area": MAX_AREA, "nms_iou": NMS_IOU},
                      "masks": "SAM 3's own, sigmoid above 0.5 at the frame's size", "card": card}

    def propose(self, rgb: np.ndarray) -> Regions:
        from PIL import Image
        t = self.torch
        h0, w0 = rgb.shape[:2]
        dev = "cuda" if str(self.device).startswith("cuda") else "cpu"
        with t.inference_mode(), t.autocast(device_type=dev, dtype=t.bfloat16, enabled=dev == "cuda"):
            st = self.proc.set_image(Image.fromarray(rgb))
            st = self.proc.set_text_prompt(prompt=SAM3_CONCEPT, state=st)
        pos, box, score = detector_keep(st["boxes"].float().cpu().numpy(), st["scores"].float().cpu().numpy(),
                                        (w0, h0), self.boxes)
        if not len(pos):
            return Regions(np.zeros((0, 4), np.float32), np.zeros((0, h0, w0), bool), np.zeros(0, np.float16))
        m = st["masks"][t.as_tensor(pos, device=st["masks"].device)]
        masks = m.reshape(len(pos), h0, w0).bool().cpu().numpy()
        return Regions(box, masks, score.astype(np.float16))


WRITERS = ("sam21", "sam3")


def default_checkpoint(writer: str) -> str:
    """The writer's checkpoint when none is given: its pinned file in the weights folder (percept/views/weights.py)."""
    return str(WG.checkpoint({"sam21": WG.SAM21, "sam3": WG.SAM3}[writer]))


def make(writer: str = "sam3", device: str = "cuda", sam: Path | str | None = None, boxes: int = SAM3_BOXES,
         points_per_batch: int = 64):
    """A store writer by name: `sam3` (the screen's detector at `boxes`, the default: the adopted writer,
    docs/s6-confirmation.md section 12) or `sam21` (route 2's)."""
    if writer == "sam21":
        return Sam21Auto(Path(sam or default_checkpoint("sam21")), device, points_per_batch=points_per_batch)
    if writer == "sam3":
        return Sam3Detector(sam or default_checkpoint("sam3"), device, boxes=boxes)
    raise ValueError(f"writer is one of {WRITERS}")
