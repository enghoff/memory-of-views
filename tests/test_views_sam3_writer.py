"""SAM 3's detector as the memory of views' store writer (percept/views/proposer.py, `Sam3Detector`;
docs/store-proposals.md, "The writer in the built system"). No card: the detector is a stand-in processor that returns
what SAM 3's image processor returns (boxes in the frame's pixels, scores, a mask per query). The card test (marked
`gpu`) runs the pinned checkpoint where it and a card are present and holds its boxes to the screen's kept proposals.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch")

from percept.views import proposer as P  # noqa: E402
from percept.views.store import Store  # noqa: E402
from percept.views.system import MemoryOfViews  # noqa: E402
from percept.views.inputs import Frame  # noqa: E402


class FakeProcessor:
    """SAM 3's image processor's outputs for a given set of boxes and scores; each query's mask is its box filled."""

    def __init__(self, boxes, scores, size=(512, 512)):
        self.boxes, self.scores, self.size = np.asarray(boxes, np.float32), np.asarray(scores, np.float32), size
        self.prompts = []

    def set_image(self, image, state=None):
        assert image.size == self.size
        return {"original_width": image.size[0], "original_height": image.size[1]}

    def set_text_prompt(self, prompt, state):
        self.prompts.append(prompt)
        w, h = self.size
        m = np.zeros((len(self.boxes), 1, h, w), bool)
        for i, b in enumerate(self.boxes):
            x1, y1, x2, y2 = (int(round(v)) for v in np.clip(b, 0, [w, h, w, h]))
            m[i, 0, y1:y2, x1:x2] = True
        return state | {"boxes": torch.tensor(self.boxes), "scores": torch.tensor(self.scores),
                        "masks": torch.tensor(m), "masks_logits": torch.tensor(m.astype(np.float32))}


class FakeD3:
    name, dim = "fake", 8
    ident = {"descriptor": "fake"}

    def describe(self, rgb, boxes, window=None):
        v = np.zeros((len(boxes), self.dim), np.float32)
        v[:, 0] = 1.0
        return v


def random_boxes(rng, n, size=512):
    xy = rng.uniform(-20, size + 20, (n, 2))
    wh = rng.uniform(1, size * 0.8, (n, 2))
    return np.concatenate([xy, xy + wh], 1), rng.uniform(0, 1, n)


def test_filter_equals_the_screens():
    sys.path.insert(0, str(ROOT / "experiments"))
    G = pytest.importorskip("store_proposals_gpu")
    rng = np.random.default_rng(7)
    for _ in range(40):
        b, s = random_boxes(rng, int(rng.integers(0, 300)))
        s[rng.uniform(size=len(s)) < 0.05] = np.nan
        for cap in (25, 50, 200):
            pos, kb, ks = P.detector_keep(b, s, (512, 512), cap)
            gb, gs = G.box_filter(b, s, 512, cap)
            assert np.array_equal(kb, gb) and np.array_equal(ks, gs)
            assert np.allclose(np.clip(b[pos], 0, 512).astype(np.float32), kb)
        # the first 50 at any larger cap are the 50 kept at cap 50: a store at 50 is the screen's ranking cut at 50
        assert np.array_equal(P.detector_keep(b, s, (512, 512), 200)[0][:50], P.detector_keep(b, s, (512, 512), 50)[0])


def test_detector_keeps_its_own_mask_for_each_kept_box():
    rng = np.random.default_rng(3)
    b, s = random_boxes(rng, 120)
    proc = FakeProcessor(b, s)
    det = P.Sam3Detector(device="cpu", boxes=50, processor=proc)
    r = det.propose(np.zeros((512, 512, 3), np.uint8))
    pos, kb, ks = P.detector_keep(b, s, (512, 512), 50)
    assert proc.prompts == ["object"]
    assert len(r) == len(pos) <= 50 and r.mask.shape == (len(pos), 512, 512) and r.mask.dtype == bool
    assert np.array_equal(r.box, kb) and np.allclose(r.score.astype(np.float32), ks, atol=1e-3)
    for i, p in enumerate(pos):                       # the mask is the kept query's, not another's
        x1, y1, x2, y2 = (int(round(v)) for v in np.clip(b[p], 0, 512))
        assert r.mask[i, y1:y2, x1:x2].all() and r.mask[i].sum() == max(0, x2 - x1) * max(0, y2 - y1)
    assert det.ident["boxes"] == 50 and det.ident["concept"] == "object"


def test_detector_with_nothing_kept():
    det = P.Sam3Detector(device="cpu", processor=FakeProcessor(np.zeros((0, 4)), np.zeros(0)))
    r = det.propose(np.zeros((512, 512, 3), np.uint8))
    assert len(r) == 0 and r.mask.shape == (0, 512, 512)
    det = P.Sam3Detector(device="cpu", processor=FakeProcessor([[0, 0, 2, 2], [0, 0, 500, 500]], [0.9, 0.8]))
    assert len(det.propose(np.zeros((512, 512, 3), np.uint8))) == 0      # one too thin, one over half the frame


def test_store_written_by_the_detector_holds_the_writers_masks(tmp_path):
    rng = np.random.default_rng(11)
    b, s = random_boxes(rng, 90)
    det = P.Sam3Detector(device="cpu", boxes=50, processor=FakeProcessor(b, s))
    M = MemoryOfViews(FakeD3(), None, None, proposer=det, name="writer", kept_step=12)
    store = M.new_store((512, 512))
    rgb = np.zeros((512, 512, 3), np.uint8)
    for f in (0, 12):
        M.write_frame(store, Frame(f, rgb, f / 30.0), b"jpeg")
    store.save(tmp_path / "s.npz")
    back = Store.load(tmp_path / "s.npz")
    r = det.propose(rgb)
    assert len(back) == 2 * len(r) and back.meta["mask_source"] == "writer"
    assert back.meta["proposer"]["proposer"].startswith("SAM 3")
    for e in range(len(back)):
        assert np.array_equal(back.mask(e), r.mask[e % len(r)])


def test_sam3_at_50_boxes_is_the_default_writer(monkeypatch):
    """The adopted writer (docs/s6-confirmation.md section 12, adopted 23 November) is the package's default
    everywhere a store is written; SAM 2.1's automatic masks, which wrote the 108 stores the floors were set on,
    stay available by name."""
    import inspect
    from percept.views import execute as E
    from percept.views import run as R
    from percept.views import __main__ as M
    captured = {}
    monkeypatch.setattr(E, "cmd_write", lambda a: captured.setdefault("execute", a))
    monkeypatch.setattr(sys, "argv", ["x", "write", "S", "O"])
    E.main()
    a = captured["execute"]
    assert a.writer == "sam3" and a.boxes == 50 and a.sam3.endswith("sam3.pt")
    monkeypatch.setattr(R, "write_adt", lambda seq, out, sam, device, writer, boxes: captured.setdefault(
        "views", (writer, boxes, sam)) and {})
    monkeypatch.setattr(sys, "argv", ["percept.views", "write", "SEQ", "STORES"])
    M.main()
    assert captured["views"][:2] == ("sam3", 50) and captured["views"][2] is None
    monkeypatch.undo()
    sig = inspect.signature(R.write_adt)
    assert sig.parameters["writer"].default == "sam3" and sig.parameters["boxes"].default == 50
    sig = inspect.signature(P.make)
    assert sig.parameters["writer"].default == "sam3" and sig.parameters["boxes"].default == P.SAM3_BOXES == 50
    made = {}
    monkeypatch.setattr(P, "Sam3Detector", lambda ckpt, device, boxes: made.setdefault("sam3", (ckpt, boxes)))
    monkeypatch.setattr(P, "Sam21Auto", lambda ckpt, device, points_per_batch: made.setdefault("sam21", str(ckpt)))
    P.make(device="cpu")
    assert made["sam3"] == (P.SAM3_CKPT, 50)
    P.make("sam21", "cpu")
    assert made["sam21"].endswith("sam2.1_hiera_large.pt")
    with pytest.raises(ValueError):
        P.make("sam4", "cpu")


@pytest.mark.gpu
def test_card_detector_matches_the_screens_proposals():
    """The pinned checkpoint on a card: on a screen sequence's first window frames, the boxes kept at 50 equal the
    screen's first 50 by rank (the screen ran the same model, filter and precision)."""
    if not torch.cuda.is_available() or not Path(P.SAM3_CKPT).exists():
        pytest.skip("needs a card and the pinned SAM 3 checkpoint")
    from percept.views import adt
    out = ROOT / "runs" / "store_proposals" / "out" / "S3"
    seqs = sorted(p.stem for p in out.glob("*.npz")) if out.is_dir() else []
    seqs = [s for s in seqs if (adt.UNITS / s / "kept.npz").exists()]
    if not seqs:
        pytest.skip("needs the screen's kept SAM 3 proposals and the sequence's frames")
    z = np.load(out / f"{seqs[0]}.npz")
    U = adt.Unit(seqs[0], truth=False)
    det = P.Sam3Detector(device="cuda", boxes=50)
    from percept.views.execute import _iou
    best = []
    for f in sorted(set(int(x) for x in z["frame"]))[:3]:
        r = det.propose(U.rgb(f))
        sb = z["box"][(z["frame"] == f) & (z["rank"] < 50)]
        assert abs(len(r) - len(sb)) <= 1
        best.append(_iou(r.box.astype(float), sb.astype(float)).max(1))   # a near tie may swap two ranks on another card
    best = np.concatenate(best)
    assert (best >= 0.9).mean() >= 0.95 and np.median(best) >= 0.99, best
