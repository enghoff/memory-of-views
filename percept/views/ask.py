"""Point to ask (docs/point-to-ask.md): the user taps the thing, or draws a box round it, in any frame of the video
before the question, and that tap is the whole question. SAM 3 turns the tap into the thing's outline; the outline
and its frame are the question's declared sighting (help b, docs/memory-of-views.md section 4), and the crop round
the outline is the photo the system looks the thing up by.

    tap (x, y) or box -> SAM 3's interactive prompt on that frame -> the outline -> Sighting(frame, outline)
                                                                 -> the crop round it -> Photo
    ask(system, store, asked, current frame, camera, calibration[, poses]) -> Answer

**The outline.** `Sam3Prompt` is SAM 3's image model built with its interactive head (SAM 3's "SAM 1 task",
`build_sam3_image_model(enable_inst_interactivity=True)`, `predict_inst`), from the same pinned checkpoint as the
store's writer. A tap is one foreground point with three candidate masks, of which the one SAM 3 scores highest is
kept (SAM's own advice for a single click); a box is one mask. The project's writer (`proposer.Sam3Detector`) exposes
only the detector, so the prompt is built here; `Sam3Prompt.detector()` gives the writer on the same loaded model, so
a system that writes its store and takes taps loads SAM 3 once. Where only a detector is at hand, `DetectorUnderTap`
takes the smallest detected region whose mask holds the tap (with a box, the region whose box overlaps it most): a
fallback, which finds nothing when the thing is not among the detector's regions.

**The photo** is the crop of the photo's window -- the outline's box widened by its own width and height on each
side, clipped to the frame, the rule ADT's photos were made by (`adt.photo_window`) -- with the box moved into the
crop. The descriptor D3 fills whatever lies outside the picture and outside a declared window alike with its encoder's
mean colour and the move is by whole pixels, so it reads the crop exactly as it would read the frame with the window
declared (tests/test_views_ask.py). `ask(photo=...)` keeps another photo instead (one taken elsewhere, as on ADT's
rows, where the photo comes from another session).

**What it does not do.** It does not choose the frame or check that the outline is the thing the user meant; the
answer's manifest names the tap, the frame and the outline's maker, so the question can be audited. A tap on a thing
that is covered in that frame outlines whatever covers it.

    python -m percept.views.ask outline FRAME.jpg --tap X Y [--out DIR]      # SAM 3 on a card: outline and crop
    python -m percept.views.ask outline FRAME.jpg --box X1 Y1 X2 Y2 [--out DIR]
    python -m percept.views.ask demo                                         # no card, no weights: a stand-in
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from percept.views.inputs import Calibration, Camera, Frame, Help, Photo, Poses, Query, Sighting

PHOTO_PAD = 1.0                 # the photo's window: the outline's box widened by its own size on each side (ADT's)
SAM3_SHA = "9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e"   # facebook/sam3 sam3.pt, the writer's


class NoOutline(RuntimeError):
    """The prompt gave no outline: nothing under the tap, or nothing the segmenter could separate."""


# -- the outline ---------------------------------------------------------------------------------------------------

def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


class Sam3Prompt:
    """SAM 3's interactive prompt: a tap or a box on one picture -> (outline, SAM 3's score, record). `processor` may
    be given (tests, or a processor already built with the interactive head); otherwise the pinned checkpoint is
    loaded with the head enabled."""

    name = "SAM 3's interactive prompt"

    def __init__(self, ckpt: Path | str | None = None, device: str = "cuda", src: str | None = None,
                 processor=None, check_sha: bool = True):
        import torch
        self.torch, self.device = torch, device
        if processor is None:
            from percept.views import weights as WG
            ckpt = ckpt or str(WG.checkpoint(WG.SAM3))
            src = src if src is not None else WG.sam3_source()
            if check_sha and _sha256(ckpt) != SAM3_SHA:
                raise SystemExit(f"refused: {ckpt} is not the pinned SAM 3 checkpoint")
            if src and src not in sys.path:
                sys.path.insert(0, src)
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
            m = build_sam3_image_model(checkpoint_path=str(ckpt), load_from_HF=False, device=device,
                                       enable_inst_interactivity=True)
            processor = Sam3Processor(m, device=device, confidence_threshold=0.0)
        self.proc = processor
        card = torch.cuda.get_device_name(0) if str(device).startswith("cuda") and torch.cuda.is_available() else device
        self.ident = {"outline": "SAM 3's interactive prompt (predict_inst): a tap, the best-scored of three masks; "
                                 "a box, one mask", "weights_sha256": SAM3_SHA, "precision": "bfloat16", "card": card}

    def _state(self, rgb):
        from PIL import Image
        return self.proc.set_image(Image.fromarray(np.ascontiguousarray(rgb)))

    def outline(self, rgb: np.ndarray, tap=None, box=None, state=None) -> tuple[np.ndarray, float, dict]:
        """`state`: the processor's state for this picture when already set (several prompts on one picture)."""
        t = self.torch
        dev = "cuda" if str(self.device).startswith("cuda") else "cpu"
        kw: dict = {"multimask_output": box is None}
        if tap is not None:
            kw |= {"point_coords": np.asarray([tap], np.float32).reshape(1, 2), "point_labels": np.ones(1, np.int32)}
        if box is not None:
            kw["box"] = np.asarray(box, np.float32).reshape(4)
        with t.inference_mode(), t.autocast(device_type=dev, dtype=t.bfloat16, enabled=dev == "cuda"):
            st = self._state(rgb) if state is None else state
            masks, scores, _ = self.proc.model.predict_inst(st, **kw)
        masks, scores = np.asarray(masks), np.asarray(scores, np.float32).reshape(-1)
        k = int(np.argmax(scores))
        return masks[k] > 0, float(scores[k]), {"how": "SAM 3's interactive prompt", "scores": scores.tolist(), "chosen": k}

    def detector(self, boxes: int | None = None):
        """The store's writer (`proposer.Sam3Detector`) on this same loaded model."""
        from percept.views.proposer import SAM3_BOXES, Sam3Detector
        return Sam3Detector(device=self.device, boxes=SAM3_BOXES if boxes is None else boxes, processor=self.proc)


def under_tap(regions, tap) -> int | None:
    """The region a tap picks among a proposer's `Regions`: the smallest whose mask holds the tapped pixel (by box when
    there are no masks), the higher score on ties; None when none holds it."""
    x, y = int(math.floor(tap[0])), int(math.floor(tap[1]))
    if regions.mask is not None:
        n = len(regions)
        holds = np.array([0 <= y < regions.mask.shape[1] and 0 <= x < regions.mask.shape[2] and bool(regions.mask[i, y, x])
                          for i in range(n)], bool)
        area = regions.mask.reshape(n, -1).sum(1).astype(float)
    else:
        b = np.asarray(regions.box, float).reshape(-1, 4)
        holds = (b[:, 0] <= tap[0]) & (tap[0] < b[:, 2]) & (b[:, 1] <= tap[1]) & (tap[1] < b[:, 3])
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    idx = np.flatnonzero(holds)
    if not len(idx):
        return None
    score = np.asarray(regions.score, float)
    return int(idx[np.lexsort((-score[idx], area[idx]))[0]])


def _box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return float(ix * iy / u) if u > 0 else 0.0


class DetectorUnderTap:
    """The fallback where only a detector is at hand: the region the tap picks among the proposer's regions
    (`under_tap`), or with a box the region whose box overlaps it most."""

    name = "detector-region-under-tap"

    def __init__(self, proposer):
        self.proposer = proposer
        self.ident = {"outline": "the detector's region under the tap (the smallest holding it) or best overlapping the box",
                      "proposer": getattr(proposer, "ident", None)}

    def outline(self, rgb: np.ndarray, tap=None, box=None) -> tuple[np.ndarray, float, dict]:
        reg = self.proposer.propose(rgb)
        h, w = rgb.shape[:2]
        if tap is not None:
            i = under_tap(reg, tap)
            how = "the detector's region under the tap"
        else:
            ious = [_box_iou(b, box) for b in np.asarray(reg.box, float).reshape(-1, 4)]
            i = int(np.argmax(ious)) if ious and max(ious) > 0 else None
            how = "the detector's region best overlapping the box"
        if i is None:
            return np.zeros((h, w), bool), 0.0, {"how": how, "region": None, "regions": len(reg)}
        if reg.mask is not None:
            m = np.asarray(reg.mask[i], bool)
        else:
            m = np.zeros((h, w), bool)
            x1, y1, x2, y2 = (int(round(v)) for v in reg.box[i])
            m[max(0, y1):y2, max(0, x1):x2] = True
        return m, float(reg.score[i]), {"how": how, "region": i, "regions": len(reg)}


class ColourFill:
    """A stand-in for SAM 3 with no weights (tests, the demo): the connected patch of the tapped pixel's exact colour
    (with a box, the patch at its centre)."""

    name = "colour-fill (a stand-in)"
    ident = {"outline": "the connected patch of the tapped pixel's colour (a stand-in for SAM 3)"}

    def outline(self, rgb: np.ndarray, tap=None, box=None) -> tuple[np.ndarray, float, dict]:
        import cv2
        if tap is None:
            tap = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
        x, y = int(math.floor(tap[0])), int(math.floor(tap[1]))
        same = np.all(rgb == rgb[y, x], axis=2).astype(np.uint8)
        _, lab = cv2.connectedComponents(same, connectivity=4)
        return lab == lab[y, x], 1.0, {"how": "colour fill"}


# -- the question --------------------------------------------------------------------------------------------------

def photo_window(box, width: int, height: int, pad: float = PHOTO_PAD) -> tuple[int, int, int, int]:
    """The photo's window: the box widened by `pad` times its width and height on each side, rasterised outwards and
    clipped to the frame (the rule of `adt.photo_window`, which the tests hold this to)."""
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1, y1 = max(0, int(math.floor(box[0] - pad * bw))), max(0, int(math.floor(box[1] - pad * bh)))
    x2, y2 = min(width, int(math.ceil(box[2] + pad * bw))), min(height, int(math.ceil(box[3] + pad * bh)))
    return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


def outline_box(outline: np.ndarray) -> tuple[float, float, float, float]:
    """The outline's tight box, x1 y1 x2 y2 in pixel edges."""
    v, u = np.nonzero(outline)
    return float(u.min()), float(v.min()), float(u.max() + 1), float(v.max() + 1)


@dataclass
class Asked:
    """A question as the user put it: the frame tapped, the outline SAM 3 made there, the crop that is the photo."""
    frame: Frame
    outline: np.ndarray                 # (h, w) bool
    box: tuple                          # the outline's tight box in the frame, pixel edges
    window: tuple                       # the photo's window in the frame
    photo: Photo                        # the crop of the window, the box moved into it
    prompt: dict                        # {"tap": [x, y]} and/or {"box": [x1, y1, x2, y2]}, in the frame's pixels
    outlined_by: str
    score: float
    extra: dict = field(default_factory=dict)

    @property
    def source(self) -> str:
        what = " and ".join(f"{k} at {', '.join(f'{v:.1f}' for v in val)}" for k, val in self.prompt.items())
        return f"the user's {what} on frame {int(self.frame.index)}, outlined by {self.outlined_by}"

    def sighting(self) -> Sighting:
        return Sighting(self.frame, self.outline)

    def help(self, poses: Poses | None = None) -> Help:
        """The help the question declares: the sighting from the tap, and the camera's poses where the caller has
        them (a configuration that reads them; the system's own-position configurations do not)."""
        h = Help().with_(self.source, sighting=self.sighting())
        if poses is not None:
            h = h.with_(poses.source or "the caller's camera poses", poses=poses)
        return h

    def record(self) -> dict:
        return {"frame": int(self.frame.index), "prompt": self.prompt, "outlined_by": self.outlined_by,
                "score": float(self.score), "outline_px": int(self.outline.sum()), "box": list(self.box),
                "window": list(self.window), "photo": self.photo.source} | dict(self.extra)


def ask_from(frame: Frame, segmenter, tap=None, box=None, pad: float = PHOTO_PAD) -> Asked:
    """A tap (x, y), a box (x1, y1, x2, y2) or both, in `frame`'s pixels, made into the question's outline and photo
    by `segmenter` (`Sam3Prompt`, `DetectorUnderTap`, or anything with `outline(rgb, tap, box)`)."""
    rgb = np.asarray(frame.rgb)
    h, w = rgb.shape[:2]
    if tap is None and box is None:
        raise ValueError("a question is a tap, a box, or both")
    if tap is not None and not (0 <= tap[0] < w and 0 <= tap[1] < h):
        raise ValueError(f"the tap {tuple(tap)} is off the {w} x {h} picture")
    if box is not None and not (box[0] < box[2] and box[1] < box[3]):
        raise ValueError(f"the box {tuple(box)} is empty")
    mask, score, rec = segmenter.outline(rgb, tap=tap, box=box)
    mask = np.asarray(mask, bool)
    if mask.shape != (h, w) or not mask.any():
        raise NoOutline(f"{getattr(segmenter, 'name', 'the segmenter')} gave no outline for this prompt")
    b = outline_box(mask)
    x1, y1, x2, y2 = photo_window(b, w, h, pad)
    prompt = ({} if tap is None else {"tap": [float(tap[0]), float(tap[1])]}) | (
        {} if box is None else {"box": [float(v) for v in box]})
    by = getattr(segmenter, "name", type(segmenter).__name__)
    photo = Photo(rgb[y1:y2, x1:x2].copy(), (b[0] - x1, b[1] - y1, b[2] - x1, b[3] - y1), (0, 0, x2 - x1, y2 - y1),
                  f"the crop round the outline from the user's prompt on frame {int(frame.index)} ({by})")
    return Asked(frame, mask, b, (x1, y1, x2, y2), photo, prompt, by, score, {"segmenter": rec})


def ask(system, store, asked: Asked, current: Frame, camera: Camera, cal: Calibration, poses: Poses | None = None,
        qid: str | None = None, qvec=None, photo: Photo | None = None):
    """The system's answer to the question `asked` puts about the moment `current`: `system` is anything with
    `answer(store, query, help, cal, qvec=None)` (`MemoryOfViews`, `watch.Routed`). The tap's crop is the photo unless
    `photo` is given; `qvec`, the photo's vector when already made."""
    if int(current.index) <= int(asked.frame.index):
        raise ValueError("the question is about a moment after the frame tapped")
    q = Query(qid or f"asked|{int(asked.frame.index)}|{int(current.index)}", asked.photo if photo is None else photo,
              current, camera)
    return system.answer(store, q, asked.help(poses), cal, qvec=qvec)


# -- the command line ----------------------------------------------------------------------------------------------

def _demo() -> dict:
    """The flow on a drawn picture with the stand-in segmenter: a red cup on a grey table, tapped."""
    rgb = np.full((240, 320, 3), 128, np.uint8)
    rgb[120:240] = (150, 110, 70)                          # the table
    rgb[80:140, 140:180] = (200, 30, 30)                   # the cup
    asked = ask_from(Frame(0, rgb), ColourFill(), tap=(160.0, 100.0))
    return asked.record() | {"photo_size": list(asked.photo.rgb.shape[1::-1])}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m percept.views.ask", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("outline", help="a tap or a box on a picture -> the outline and the photo (SAM 3, a card)")
    p.add_argument("image")
    p.add_argument("--tap", type=float, nargs=2, metavar=("X", "Y"))
    p.add_argument("--box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"))
    p.add_argument("--frame", type=int, default=0, help="the picture's frame number in its video")
    p.add_argument("--out", default="asked")
    p.add_argument("--device", default="cuda")
    p.add_argument("--sam3", default=None, help="the checkpoint (default: its pinned file in the weights folder)")
    sub.add_parser("demo", help="the flow with a stand-in segmenter: no card, no weights")
    a = ap.parse_args()
    if a.cmd == "demo":
        print(json.dumps(_demo(), indent=1))
        return
    import cv2
    rgb = cv2.cvtColor(cv2.imread(a.image, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    asked = ask_from(Frame(a.frame, rgb), Sam3Prompt(a.sam3, a.device), tap=a.tap, box=a.box)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "outline.png"), asked.outline.astype(np.uint8) * 255)
    cv2.imwrite(str(out / "photo.png"), cv2.cvtColor(asked.photo.rgb, cv2.COLOR_RGB2BGR))
    np.save(out / "outline.npy", asked.outline)
    (out / "asked.json").write_text(json.dumps(asked.record(), indent=1))
    print(f"outline of {int(asked.outline.sum())} pixels, box {[round(v) for v in asked.box]}, SAM 3's score "
          f"{asked.score:.3f}; wrote {out}/outline.png, photo.png, outline.npy and asked.json")


if __name__ == "__main__":
    main()
