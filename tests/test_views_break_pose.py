"""The comparison across a break takes bridging views into its pass (docs/break-pose.md), card-free.

Across a real break the two-view model's own pose between the remembered view and the later visit's frame lost the
remembered place on 10 of the 32 MultiScan development cases with a view (docs/break-test.md section 4.1), though
the view was the thing at its place and the place in frame. The fix: across a declared break only, the comparison's
pass takes k more stored views that look like both ends of the pair (`system.bridge_views`), in one pass; the rule
reads the remembered view and the current frame from it. On continuous video (no break declared) the pass is the
pair exactly as before, so no Aria Digital Twin row moves.

Stand-in models only."""
from __future__ import annotations

import numpy as np
import pytest

from percept.views import store as ST
from percept.views.inputs import Calibration, Camera, Frame, Help, Query
from percept.views.system import Found, MemoryOfViews, bridge_views
from percept.views.twoview import Reconstruction

W, H = 64, 48
K = np.array([[50.0, 0, W / 2], [0, 50.0, H / 2], [0, 0, 1]])
CAL = Calibration("test", 1.0, 0, 0.35, "test")


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


# -- the rule that picks the bridging views ---------------------------------------------------------------------------

def test_bridge_views_rule():
    """Greedy by min(cos to the remembered view, cos to the current frame); a frame within `gap` of the remembered
    view or of a view already chosen is skipped."""
    frames = np.array([0, 100, 200, 300, 400, 500])
    vf, vt = unit([1, 0, 0]), unit([0, 1, 0])
    V = np.stack([unit([1, 0.2, 0]),      # 0: like f only            min 0.196
                  unit([1, 1, 0]),        # 100: like both, the best  min 0.707, within 150 of f
                  unit([1, 0, 0]),        # 200: f itself
                  unit([1, 1, 0.1]),      # 300: like both            min 0.705, within 150 of f
                  unit([1, 1, 0.3]),      # 400: like both            min 0.692
                  unit([1, 1, 0.2])])     # 500: like both            min 0.700
    got = bridge_views(frames, V, vf, vt, f=200, k=3, gap=150)
    assert got == [500, 0]                # 100 and 300 too near f, 400 within 150 of 500
    assert bridge_views(frames, V, vf, vt, f=200, k=1, gap=150) == [500]
    assert bridge_views(frames, V, vf, vt, f=200, k=3, gap=50) == [100, 300, 500]
    assert bridge_views(frames, V, vf, vt, f=200, k=0, gap=150) == []


def test_bridge_views_ties_to_the_earlier_frame():
    frames = np.array([0, 300, 600])
    V = np.stack([unit([1, 1])] * 3)
    assert bridge_views(frames, V, unit([1, 0]), unit([0, 1]), f=900, k=2, gap=100) == [0, 300]


# -- the program --------------------------------------------------------------------------------------------------------

class Desc:
    """Stand-in descriptor: a picture's whole-view vector is set by its grey level (JPEG keeps it within a step)."""
    dim, ident = 4, {"fake": "descriptor"}

    def __init__(self):
        self.view_calls = 0

    @staticmethod
    def level(rgb) -> int:
        return int(round(float(np.asarray(rgb, float).mean()) / 10.0))

    def describe(self, rgb, boxes, window=None):
        return np.tile(unit([1, 0, 0, 0]), (len(boxes), 1)).astype(np.float16)

    def describe_view(self, rgbs):
        self.view_calls += len(rgbs)
        out = []
        for r in rgbs:
            a = self.level(r) * 0.15
            out.append(unit([np.cos(a), np.sin(a), 0.05, 0]))
        return np.asarray(out, np.float16)


class Pair:
    """Stand-in two-view model: records each call; a flat scene 2 m away, both cameras at the origin."""
    name, needs_poses, ident = "fake-pair", False, {"fake": "pair"}

    def __init__(self):
        self.calls = []

    def reconstruct(self, remembered, current, camera, poses=None, camera_remembered=None, **kw):
        self.calls.append({"remembered": int(remembered.index), "current": int(current.index), "kw": dict(kw),
                           "anchors": [int(a.index) for a in kw.get("anchors", ())]})
        d = np.full((H, W), 2.0, np.float16)
        return Reconstruction((d, np.full((H, W), 3.0, np.float16)), (np.eye(4), np.eye(4)), (K, K), (W, H), "fake",
                              {"poses": False, "intrinsics": True}, dict(self.ident))


class Fixed:
    """A lookup that returns the region it is told to."""
    name, declared = "fixed", {"lookup": "fixed"}

    def __init__(self, entry):
        self.entry = entry

    def find(self, store, qvec, query, help, cal=None):
        return Found("view", store.view(self.entry, 1.0))


def grey(level):
    return np.full((H, W, 3), level * 10, np.uint8)


def store_of(frames, levels, meta):
    st = ST.Store(4, (W, H), meta)
    from percept.views.system import _jpeg_of
    m = np.zeros((1, H, W), bool)
    m[0, 18:30, 26:38] = True
    for f, lv in zip(frames, levels):
        st.write(f, _jpeg_of(grey(lv)), [[26, 18, 38, 30]], [unit([1, 0, 0, 0])], [0.9], m)
    return st


def program(bridge, pair, desc, entry):
    return MemoryOfViews(desc, Fixed(entry), pair, compare_positions=False, bridge=bridge)


def ask(st, t, level=9):
    return Query("q", None, Frame(t, grey(level)), Camera(K, (W, H), "test"))


FRAMES = list(range(0, 1000, 24))                 # 42 kept frames, every 24th at 60 a second


def test_continuous_video_takes_the_pair_as_before():
    """No break declared (ADT's stores): the bridged program calls the pair exactly as the plain one, reads no
    whole-view vector, and answers the same."""
    levels = [i % 20 for i in range(len(FRAMES))]
    st = store_of(FRAMES, levels, {"fps": 30.0})
    p0, p3, d3 = Pair(), Pair(), Desc()
    a0 = program(0, p0, Desc(), 10).answer(st, ask(st, 2000), Help(), CAL, qvec=unit([1, 0, 0, 0]))
    a3 = program(3, p3, d3, 10).answer(st, ask(st, 2000), Help(), CAL, qvec=unit([1, 0, 0, 0]))
    assert p0.calls == p3.calls and p3.calls[0]["kw"] == {}
    assert d3.view_calls == 0
    assert (a0.gone, a0.basis, a0.evidence, a0.retrieved_view) == (a3.gone, a3.basis, a3.evidence, a3.retrieved_view)
    assert "bridge" not in a3.manifest


def test_after_a_break_the_pass_takes_bridging_views():
    levels = [i % 20 for i in range(len(FRAMES))]
    st = store_of(FRAMES, levels, {"fps": 60.0, "visit_frames": 1000})
    pair, desc = Pair(), Desc()
    entry = 10                                    # frame 240, grey level 10
    t = st.after_break(5)
    ans = program(3, pair, desc, entry).answer(st, ask(st, t, level=13), Help(), CAL, qvec=unit([1, 0, 0, 0]))
    call = pair.calls[-1]
    assert (call["remembered"], call["current"]) == (240, t)
    V = desc.describe_view([grey(lv) for lv in levels])
    want = bridge_views(np.array(FRAMES), V.astype(np.float32), V[10].astype(np.float32),
                        desc.describe_view([grey(13)])[0].astype(np.float32), f=240, k=3, gap=120)
    assert call["anchors"] == want and len(want) == 3
    assert all(abs(a - 240) >= 120 for a in want)
    assert all(abs(a - b) >= 120 for i, a in enumerate(want) for b in want[:i])
    assert ans.manifest["bridge"]["anchors"] == want and ans.basis == "comparison"
    # the whole-view vectors are made once a store
    n = desc.view_calls
    program(3, pair, desc, entry).answer(st, ask(st, t + 30, level=12), Help(), CAL, qvec=unit([1, 0, 0, 0]))
    assert desc.view_calls == n + 1               # the new question's own frame only


def test_bridge_off_after_a_break_is_the_pair():
    st = store_of(FRAMES, [i % 20 for i in range(len(FRAMES))], {"fps": 60.0, "visit_frames": 1000})
    pair = Pair()
    program(0, pair, Desc(), 10).answer(st, ask(st, st.after_break(5)), Help(), CAL, qvec=unit([1, 0, 0, 0]))
    assert pair.calls[-1]["kw"] == {}


def test_bridge_needs_the_cameras_rate():
    st = store_of(FRAMES, [i % 20 for i in range(len(FRAMES))], {"visit_frames": 1000})
    with pytest.raises(ValueError, match="frame rate"):
        program(3, Pair(), Desc(), 10).answer(st, ask(st, st.after_break(5)), Help(), CAL, qvec=unit([1, 0, 0, 0]))


# -- MapAnything's pass with bridging views ---------------------------------------------------------------------------

def test_mapanything_pass_reads_the_two_ends():
    """The joint pass on [remembered, *anchors, current]: the reconstruction is view 0 and the last view, the
    anchors named in its identity; a pass with positions refuses anchors."""
    torch = pytest.importorskip("torch")
    from percept.views import twoview as TV
    pair = object.__new__(TV.MapAnythingPair)
    pair.torch, pair.precision, pair.ident = torch, "fp32", {"model": "stand-in"}
    seen = {}

    def views(imgs, Ks, c2w, size=(TV.SIZE, TV.SIZE)):
        seen.update(n=len(imgs), Ks=[np.asarray(k) for k in Ks], c2w=c2w)
        return list(range(len(imgs)))

    class Model:
        def infer(self, pv, **kw):
            seen["kw"] = kw
            out = []
            for i in pv:
                T = np.eye(4)
                T[0, 3] = float(i)
                out.append({"depth_z": np.full((1, TV.PROC, TV.PROC, 1), 1.0 + i, np.float32),
                            "camera_poses": T[None], "metric_scaling_factor": np.array([[1.0]])})
            return out

    pair._views, pair.model = views, Model()
    cam = Camera(np.array([[400.0, 0, 256], [0, 400.0, 256], [0, 0, 1]]), (TV.SIZE, TV.SIZE), "test")
    img = np.zeros((TV.SIZE, TV.SIZE, 3), np.uint8)
    anchors = [Frame(7, img), Frame(9, img), Frame(11, img)]
    rec = pair.reconstruct(Frame(3, img), Frame(50, img), cam, None, anchors=anchors)
    assert seen["n"] == 5 and seen["kw"]["ignore_pose_inputs"] is True
    assert np.allclose(np.asarray(rec.depth[0], float), 1.0) and np.allclose(np.asarray(rec.depth[1], float), 5.0)
    assert rec.c2w[0][0, 3] == 0.0 and rec.c2w[1][0, 3] == 4.0
    assert rec.ident["anchors"] == [7, 9, 11] and len(rec.ident["anchor_c2w"]) == 3
    rec2 = pair.reconstruct(Frame(3, img), Frame(50, img), cam, None)
    assert seen["n"] == 2 and np.allclose(np.asarray(rec2.depth[1], float), 2.0) and "anchors" not in rec2.ident
    with pytest.raises(ValueError, match="positions"):
        pair.reconstruct(Frame(3, img), Frame(50, img), cam, (np.eye(4), np.eye(4)), anchors=anchors)
