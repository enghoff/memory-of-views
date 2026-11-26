"""The program across a break, card-free (docs/break-test.md): the faults the break test found in the interfaces
S6's MultiScan reading calls, each written as a failing case first.

1. One view's depth (`twoview.EachViewDepth`) returned a fixed 512 x 512 map, so on a 640 x 480 frame the place
   lookup's lift and the one-view comparator crashed ("operands could not be broadcast together with shapes
   (480,640) (512,512)"). The map is now the frame's own size; on ADT's 512 x 512 frames it is what it was.
2. Across a break the question's frame must be numbered on the stored visit's clock, after its frames: a store that
   declares its visit closed (`visit_frames`) refuses a question numbered inside it.
3. The walk's near-first window counts frames at the camera's rate: it takes the rate given or the store's
   (`meta["fps"]`), refuses when neither says, and refuses when they disagree.

Stand-in models only: a stand-in of Depth Anything V2's processor and network with the real ones' output sizes."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from percept.views import rule as RL
from percept.views import store as ST
from percept.views.inputs import Calibration, Camera, Frame, Help, Poses, Query, Sighting
from percept.views.positions import WalkLookup, lift_in_camera
from percept.views.system import MemoryOfViews, PlaceLookup
from percept.views.twoview import SIZE, EachViewDepth

torch = pytest.importorskip("torch")

W, H = 640, 480


class _Batch(dict):
    def to(self, dev):
        return self


class _Proc:
    """Depth Anything V2's processor's sizes: the short side to 518, the aspect kept, each side a multiple of 14."""

    def __call__(self, images, return_tensors="pt"):
        w, h = images[0].size
        s = 518 / min(w, h)
        size = (int(round(w * s / 14)) * 14, int(round(h * s / 14)) * 14)
        x = np.stack([np.asarray(im.resize(size), np.float32) for im in images]).transpose(0, 3, 1, 2)
        return _Batch(pixel_values=torch.from_numpy(x))


class _Net(torch.nn.Module):
    """Depth rising across the picture from left to right, so that a squashed or stretched map shows."""

    def forward(self, pixel_values):
        n, _, h, w = pixel_values.shape
        ramp = torch.linspace(1.0, 3.0, w)[None, None, :].expand(n, h, w)
        return SimpleNamespace(predicted_depth=ramp + pixel_values.mean(1) / 2550.0)


def one_view() -> EachViewDepth:
    evd = object.__new__(EachViewDepth)
    evd.torch, evd.dev, evd.proc, evd.model = torch, "cpu", _Proc(), _Net().eval()
    evd.ident = {"model": "stand-in"}
    return evd


def picture(w, h, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def outline(w, h):
    m = np.zeros((h, w), bool)
    m[h // 3:h // 2, w // 3:w // 2] = True
    return m


def K_of(w, h):
    return np.array([[0.8 * w, 0, w / 2], [0, 0.8 * w, h / 2], [0, 0, 1.0]])


# -- 1. one view's depth at the frame's size -----------------------------------------------------------------------

def test_one_view_depth_is_the_frames_size():
    d = one_view().depth_of(Frame(5, picture(W, H)))
    assert d.shape == (H, W)


def test_place_lookup_lifts_a_640_by_480_sighting():
    """The break test's crash: the reference arm's place lookup lifting L's outline with one view's depth."""
    evd = one_view()
    L = Frame(10, picture(W, H, 1))
    hp = Help().with_(sighting=Sighting(L, outline(W, H)), source="test").with_(
        poses=Poses({10: np.eye(4), 50: np.eye(4)}, "test"), source="test")
    q = Query("q", None, Frame(50, picture(W, H, 2)), Camera(K_of(W, H), (W, H), "test"))
    cal = Calibration("test", 1.0, 0, 0.35, "test", lift_scale=1.0)
    X = PlaceLookup(depth_of=evd.depth_of).place(q, hp, cal)
    assert X is not None and np.isfinite(X).all()
    assert lift_in_camera(outline(W, H), evd.depth_of(L), K_of(W, H)) is not None


def test_one_view_comparator_on_a_640_by_480_pair():
    evd = one_view()
    cam = Camera(K_of(W, H), (W, H), "test")
    rec = evd.reconstruct(Frame(1, picture(W, H, 3)), Frame(2, picture(W, H, 4)), cam, (np.eye(4), np.eye(4)))
    assert tuple(rec.size) == (W, H) and rec.depth[0].shape == (H, W) and rec.depth[1].shape == (H, W)
    RL.from_reconstruction(outline(W, H), rec, 1.0)              # runs: no shape error


def test_adt_frames_unchanged():
    """On ADT's 512 x 512 frames the map is exactly the pinned wrapper's: the network's output resized to 512."""
    import torch.nn.functional as F
    from PIL import Image
    evd, rgb = one_view(), picture(SIZE, SIZE, 7)
    got = evd.depth([rgb])
    inp = _Proc()(images=[Image.fromarray(rgb)])
    with torch.no_grad():
        pd = _Net()(**inp).predicted_depth
    was = F.interpolate(pd[:, None].float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0]
    assert got.shape == (1, SIZE, SIZE) and got.dtype == np.float16
    assert np.array_equal(got, was.numpy().astype(np.float16))
    rec = evd.reconstruct(Frame(1, rgb), Frame(2, rgb), Camera(K_of(SIZE, SIZE), (SIZE, SIZE)), (np.eye(4), np.eye(4)))
    assert tuple(rec.size) == (SIZE, SIZE)


# -- 2. the question numbered after the stored visit -------------------------------------------------------------------

def visit_store(n_frames=3000, step=24, fps=60.0, closed=True):
    meta = {"origin": "test", "fps": fps, "kept_step": step} | ({"visit_frames": n_frames} if closed else {})
    st = ST.Store(8, (W, H), meta)
    rng = np.random.default_rng(0)
    for f in range(0, n_frames, step):
        st.write(f, b"", np.array([[10.0, 10, 60, 60]]), ST.unit(rng.normal(size=(1, 8))), np.ones(1))
    return st


class _Lookup:
    name, declared = "test", {}

    def __init__(self):
        self.seen = None

    def find(self, store, qvec, query, help, cal=None):
        from percept.views.system import Found
        self.seen = int(query.frame.index)
        return Found("no place")


def test_question_numbered_inside_a_closed_visit_is_refused():
    st, lk = visit_store(), _Lookup()
    M = MemoryOfViews(None, lk, SimpleNamespace(name="none"))
    q = Query("q", None, Frame(300, picture(8, 8)), Camera(K_of(W, H), (W, H)))
    with pytest.raises(ValueError, match="after the break"):
        M.retrieve(st, q, Help(), None, qvec=np.ones(8))
    q.frame.index = st.after_break(300)
    assert q.frame.index == 3300
    M.retrieve(st, q, Help(), None, qvec=np.ones(8))
    assert lk.seen == 3300


def test_continuous_video_is_unchanged():
    """A store that declares no closed visit (every ADT store) answers a question numbered inside it, as before."""
    st, lk = visit_store(closed=False), _Lookup()
    q = Query("q", None, Frame(300, picture(8, 8)), Camera(K_of(W, H), (W, H)))
    MemoryOfViews(None, lk, SimpleNamespace(name="none")).retrieve(st, q, Help(), None, qvec=np.ones(8))
    assert lk.seen == 300
    with pytest.raises(ValueError, match="visit"):
        st.after_break(300)


# -- 3. the walk's frame rate ----------------------------------------------------------------------------------------

class _Pairless:
    declared = {"source": "test"}


def test_walk_reads_the_stores_frame_rate():
    walk = WalkLookup(_Pairless(), cap=8, r=0.15, order="near-first", lift="pass")
    assert walk.near_frames(visit_store(fps=60.0)) == pytest.approx(40 * 60.0)
    assert walk.near_frames(visit_store(fps=30.0)) == pytest.approx(40 * 30.0)


def test_walk_with_no_frame_rate_refuses():
    walk = WalkLookup(_Pairless(), cap=8, r=0.15, order="near-first", lift="pass")
    st = visit_store()
    del st.meta["fps"]
    with pytest.raises(ValueError, match="frame rate"):
        walk.near_frames(st)
    assert WalkLookup(_Pairless(), cap=8, r=0.15, order="near-first", lift="pass", fps=60.0).near_frames(st) == 2400


def test_walk_refuses_a_rate_the_store_contradicts():
    walk = WalkLookup(_Pairless(), cap=8, r=0.15, order="near-first", lift="pass", fps=30.0)
    with pytest.raises(ValueError, match="frame rate"):
        walk.near_frames(visit_store(fps=60.0))
    assert walk.near_frames(visit_store(fps=30.0)) == pytest.approx(1200)
