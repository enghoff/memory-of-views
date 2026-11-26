"""Step S3's lookups without the dataset's positions (percept/views/positions.py; docs/own-positions.md, sections 2,
4 and 6), card-free: the walk with the dataset's positions is study W's place search (parity), the cap and the gate,
the position-free lookups' bounds, the pair source's relative pose and its cache, and that a lookup or a comparison
run with no poses in its help reads none and says so."""
from __future__ import annotations

import numpy as np
import pytest

from percept.views import store as ST
from percept.views.inputs import Calibration, Camera, Frame, Help, MissingHelp, Poses, Query, Sighting
from percept.views.positions import (PairPositions, RecentLookup, SavedPositions,
                                     SightingRegionLookup, WalkLookup, relative_of, shared_view)
from percept.views.system import MemoryOfViews, PlaceLookup
from percept.views.twoview import Reconstruction, SavedMaps

K = np.array([[256.0, 0, 256], [0, 256.0, 256], [0, 0, 1]])
CAM = Camera(K, (512, 512), "test")


def rot(axis, deg):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    th = np.radians(deg)
    A = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(th) * A + (1 - np.cos(th)) * A @ A


def pose(R, c):
    P = np.eye(4)
    P[:3, :3], P[:3, 3] = R, c
    return P


def random_store(rng, n_frames=12, per=6, dim=8):
    st = ST.Store(dim, (512, 512), {"origin": "test"})
    for k in range(n_frames):
        b = rng.uniform(0, 400, (per, 2))
        boxes = np.concatenate([b, b + rng.uniform(20, 110, (per, 2))], 1)
        st.write(12 * (k + 1), b"", boxes, ST.unit(rng.normal(size=(per, dim))), np.ones(per))
    return st


def world(rng, frames, L):
    """Poses looking roughly at the origin from about 2 m, and a place near the origin."""
    c2w = {}
    for f in list(frames) + [L]:
        c = rng.normal(size=3)
        c = 2.0 * c / np.linalg.norm(c)
        z = -c / np.linalg.norm(c)
        x = np.cross([0, 1.0, 0], z)
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z], 1) @ rot(rng.normal(size=3), rng.uniform(0, 15))
        c2w[int(f)] = pose(R, c)
    return c2w, rng.normal(scale=0.2, size=3)


def query_at(t):
    return Query("q", None, Frame(t, np.zeros((4, 4, 3), np.uint8)), CAM)


def test_the_walk_with_the_dataset_positions_is_the_place_search():
    rng = np.random.default_rng(0)
    agree, found = 0, 0
    for trial in range(60):
        st = random_store(rng)
        L, t = 60, 12 * 13
        c2w, X = world(rng, np.unique(st.frame), L)
        c2w[t] = c2w[L]
        qv = rng.normal(size=8)
        h = Help().with_("test", sighting=Sighting(Frame(L, None), np.zeros((4, 4), bool))).with_(
            "test", poses=Poses(c2w, "test"))
        r = float(rng.choice([0.05, 0.2]))
        a = PlaceLookup(r=r, place_of=lambda q: X).find(st, qv, query_at(t), h)
        b = WalkLookup("dataset", r=r, place_of=lambda q: X).find(st, qv, query_at(t), h)
        assert a.status == b.status
        if a.view is not None:
            found += 1
            agree += a.view["entry"] == b.view["entry"]
    assert found > 20 and agree == found


def test_the_cap_stops_the_walk_and_says_so():
    rng = np.random.default_rng(1)
    st = random_store(rng)
    L, t = 60, 12 * 13
    c2w, X = world(rng, np.unique(st.frame), L)
    qv = rng.normal(size=8)
    h = Help().with_("t", sighting=Sighting(Frame(L, None), np.zeros((4, 4), bool))).with_("t", poses=Poses(c2w, "t"))
    walk = WalkLookup("dataset", r=10.0, place_of=lambda q: X)         # a margin so wide that the first frame passes
    assert walk.find(st, qv, query_at(t), h).status == "view" and walk.last["stop"] == "found"
    far = X + 100.0 * np.array([0, 0, 1.0])                            # a place no frame sees ...
    behind = {f: pose(np.eye(3), np.array([0, 0, 200.0])) for f in c2w}    # ... from cameras beyond it
    h2 = Help().with_("t", sighting=Sighting(Frame(L, None), np.zeros((4, 4), bool))).with_("t", poses=Poses(behind, "t"))
    capped = WalkLookup("dataset", cap=3, place_of=lambda q: far)
    got = capped.find(st, qv, query_at(t), h2)
    assert got.status == "no candidate" and capped.last["stop"] == "cap" and len(capped.last["frames"]) == 3
    uncapped = WalkLookup("dataset", place_of=lambda q: far)
    assert uncapped.find(st, qv, query_at(t), h2).status == "no candidate" and uncapped.last["stop"] == "end"


def test_the_near_first_order_and_the_gate():
    st = ST.Store(2, (512, 512), {"origin": "test"})
    box = [[200.0, 200, 312, 312]]
    for f, v in ((12, [1.0, 0]), (240, [0.9, 0.44]), (480, [0.8, 0.6])):
        st.write(f, b"", box, ST.unit(np.array([v])), [1.0])
    L, t = 492, 600
    T = {f: np.eye(4) for f in (12, 240, 480)}                 # every frame at the sighting's camera
    x = np.array([0.0, 0.0, 2.0])                                # the place straight ahead: in every box
    src = SavedPositions(T, {f: x for f in T}, {12: 0.0, 240: 0.5, 480: 0.05}, declared={"source": "test"})
    h = Help().with_("t", sighting=Sighting(Frame(L, None), np.zeros((4, 4), bool)))
    q = query_at(t)
    assert WalkLookup(src, lift="pass").find(st, [1.0, 0], q, h).view["frame"] == 12            # rank: the best score
    assert WalkLookup(src, lift="pass", order="near-first", near_s=5.0, fps=30.0).find(st, [1.0, 0], q, h).view["frame"] == 480
    assert WalkLookup(src, lift="pass", gate=0.1).find(st, [1.0, 0], q, h).view["frame"] == 240  # 12 shares no view
    assert WalkLookup(src, lift="pass", gate=0.6).find(st, [1.0, 0], q, h).status == "no candidate"


def test_the_position_free_lookups_keep_to_their_bounds_and_read_no_poses():
    st = ST.Store(2, (512, 512), {"origin": "test"})
    for f, v in ((12, [1.0, 0]), (1200, [0.6, 0.8]), (1500, [0.8, 0.6]), (1512, [0.0, 1.0])):
        st.write(f, b"", [[10.0, 10, 50, 50], [100.0, 100, 200, 200]], ST.unit(np.array([v, [0.0, 1.0]])), [1.0, 1.0])
    outline = np.zeros((512, 512), bool)
    outline[105:205, 100:200] = True                              # boxes the second region at IoU 0.9
    h = Help().with_("t", sighting=Sighting(Frame(1500, None), outline))   # no poses declared at all
    q = query_at(1600)
    a2 = RecentLookup(tau_s=40.0).find(st, [1.0, 0], q, h)
    assert a2.view["frame"] == 1500 and a2.view["entry"] == 4      # 12 is outside the 40 s; 1512 is after the sighting
    a3 = SightingRegionLookup().find(st, [1.0, 0], q, h)
    assert a3.view["frame"] == 1500 and a3.view["entry"] == 5
    late = Help().with_("t", sighting=Sighting(Frame(1511, None), outline))
    assert SightingRegionLookup().find(st, [1.0, 0], q, late).view["frame"] == 1500   # 0.37 s earlier: still 1500
    assert SightingRegionLookup(max_s=0.3).find(st, [1.0, 0], q, late).status == "no candidate"
    assert set(h.read) == {"sighting"} and set(late.read) == {"sighting"}
    with pytest.raises(MissingHelp):
        WalkLookup("dataset", place_of=lambda q: np.zeros(3)).find(st, [1.0, 0], q, h)


class FakePair:
    """A two-view stand-in that estimates its own cameras: known poses and depths, counted calls."""
    name, needs_poses, ident = "fake pair", False, {"model": "fake"}

    def __init__(self, c2w: dict, depth: float = 2.0):
        self.c2w, self.depth, self.calls = c2w, depth, []

    def reconstruct(self, remembered, current, camera, poses=None):
        assert poses is None, "the pair was given positions"
        self.calls.append((remembered.index, current.index))
        d = np.full((512, 512), self.depth, np.float16)
        return Reconstruction((d, d), (self.c2w[remembered.index], self.c2w[current.index]), (K, K), (512, 512),
                              "own", {"poses": False, "intrinsics": True}, dict(self.ident))


def test_the_pair_source_gives_the_relative_pose_once_a_pair_and_the_gate_statistic():
    c = {1: pose(rot([0, 1, 0], 10), [0.3, 0, 0.1]), 2: pose(rot([1, 0, 0], -5), [-0.2, 0.1, 0])}
    fake = FakePair(c)
    src = PairPositions(fake)
    r1 = src.relative(Frame(1, None), Frame(2, None), CAM)
    r2 = src.relative(Frame(1, None), Frame(2, None), CAM)
    assert np.allclose(r1.T, relative_of(c[1], c[2])) and r1 is r2 and fake.calls == [(1, 2)]
    d = np.full((512, 512), 2.0, np.float32)
    assert shared_view(d, d, np.eye(4), K, (512, 512)) == 1.0
    assert shared_view(d, d, pose(np.eye(3), [0, 0, 5.0]), K, (512, 512)) == 0.0     # b's camera past the surface
    with pytest.raises(ValueError):
        PairPositions(SavedMaps("needs poses"))


def test_the_comparison_runs_with_the_positions_withheld_and_the_manifest_says_so():
    import cv2
    ok, buf = cv2.imencode(".jpg", np.zeros((512, 512, 3), np.uint8))
    st = ST.Store(2, (512, 512), {"origin": "test"})
    mask = np.zeros((512, 512), bool)
    mask[200:300, 200:300] = True
    st.write(12, buf.tobytes(), [[200.0, 200, 300, 300]], ST.unit(np.array([[1.0, 0]])), [1.0], [mask])
    c = {12: pose(np.eye(3), [0, 0, 0]), 48: pose(np.eye(3), [0.1, 0, 0])}
    fake = FakePair(c)
    M = MemoryOfViews(None, RecentLookup(tau_s=40.0), fake, compare_positions=False)
    h = Help().with_("t", sighting=Sighting(Frame(24, None), mask)).with_("t", poses=Poses(c, "t"))
    a = M.answer(st, Query("q", None, Frame(48, np.zeros((512, 512, 3), np.uint8)), CAM), h,
                 Calibration("t", 1.0, 0, 0.5), qvec=np.array([1.0, 0]))
    assert a.retrieved_view["frame"] == 12 and fake.calls == [(12, 48)]
    assert "poses" not in a.manifest["help"]["read"]                          # supplied, and read by no part
    assert a.manifest["positions"] == {"lookup": "none", "comparison": "withheld: the two-view model's own"}
    with pytest.raises(ValueError):
        MemoryOfViews(None, RecentLookup(), SavedMaps("s"), compare_positions=False).reconstruct(
            st, M.retrieve(st, Query("q", None, Frame(48, None), CAM), h, None, np.array([1.0, 0])), None, h)
    plain = MemoryOfViews(None, PlaceLookup(), fake)
    assert "positions" not in plain.manifest(st, Query("q", None, Frame(48, None), CAM), Help(), None)
