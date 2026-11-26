"""Arm 6P, the watch without the dataset's positions (docs/tracker-part.md section 9; percept/views/watch.py).

On built inputs: known-perfect (a pass that returns the true relative pose and depth judges every sighting exactly as
the ray rule on the dataset's positions), empty (no sighting, or a pass with no depth: no judgement, "not gone"),
broken (one property of the pass deliberately wrong: the pose inverted, or the depth's scale off, changes the calls),
and the router answering with no poses in the help and no place lookup.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from percept.views import watch as WT                                   # noqa: E402
from percept.views.inputs import Calibration, Camera, Frame, Help, Query, Sighting  # noqa: E402
from percept.views.positions import Relative, lift_in_camera, relative_of  # noqa: E402
from percept.views.system import Answer, _jpeg_of                       # noqa: E402

K = np.array([[256.0, 0, 256], [0, 256.0, 256], [0, 0, 1]])
SIZE = 512


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def pose(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def scene(seed: int):
    """A sighting camera L and a later camera f in a world frame unlike either, a thing at depth z in front of L (a
    disc outline on a fronto-parallel depth map), and the dataset's poses of both."""
    rng = np.random.default_rng(seed)
    c2w_L = pose(rot("y", rng.uniform(-60, 60)) @ rot("x", rng.uniform(-20, 20)), rng.uniform(-3, 3, 3))
    rel = pose(rot("y", rng.uniform(-40, 40)) @ rot("x", rng.uniform(-10, 10)), rng.uniform(-0.8, 0.8, 3))
    c2w_f = c2w_L @ rel
    z = rng.uniform(1.0, 4.0)
    u0, v0, r = rng.uniform(150, 362), rng.uniform(150, 362), rng.uniform(8, 30)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    outline = (xx + 0.5 - u0) ** 2 + (yy + 0.5 - v0) ** 2 <= r ** 2
    depth = np.full((SIZE, SIZE), z, np.float32)
    return c2w_L, c2w_f, outline, depth, rng


def ray_rule(c2w_L, c2w_f, outline, depth, centre):
    """Arm 6 on the dataset's positions: the place lifted in L's camera and carried into the world by L's pose."""
    x = lift_in_camera(outline, depth, K)
    P = (c2w_L @ np.r_[x, 1.0])[:3]
    rad = WT.radius_of(float(outline.sum()), P, c2w_L, K)
    return WT.is_away(P, rad, K, c2w_f, centre)


def centres(rng, c2w_L, c2w_f, outline, depth, m=40):
    """Sighting centres in frame f: near the place's projection (at its place) and scattered (away)."""
    x = lift_in_camera(outline, depth, K)
    q = np.linalg.inv(c2w_f) @ c2w_L @ np.r_[x, 1.0]
    out = []
    if q[2] > 0:
        u, v = K[0, 0] * q[0] / q[2] + K[0, 2], K[1, 1] * q[1] / q[2] + K[1, 2]
        out += [(u + rng.normal(0, 4), v + rng.normal(0, 4)) for _ in range(m // 2)]
    out += [tuple(rng.uniform(0, SIZE, 2)) for _ in range(m - len(out))]
    return out


# -- known-perfect: the true relative pose and depth give the ray rule's calls exactly ------------------------------

def test_true_pass_equals_the_ray_rule_on_the_dataset_positions():
    agree, away_seen, place_seen = 0, 0, 0
    for seed in range(60):
        c2w_L, c2w_f, outline, depth, rng = scene(seed)
        rel = Relative(relative_of(c2w_L, c2w_f), depth)
        for c in centres(rng, c2w_L, c2w_f, outline, depth):
            j = WT.judge_in_pair(rel, outline, K, c)
            assert j.status == "judged"
            want = ray_rule(c2w_L, c2w_f, outline, depth, c)
            assert j.away == want
            agree += 1
            away_seen += want
            place_seen += not want
    assert agree == 60 * 40 and away_seen > 300 and place_seen > 300     # both calls exercised


def test_a_consistent_scale_changes_nothing_but_the_margin():
    """A pass at the wrong scale (depth and translation together) moves the call only through the fixed 0.10 m."""
    for seed in range(30):
        c2w_L, c2w_f, outline, depth, rng = scene(seed)
        T = relative_of(c2w_L, c2w_f)
        T2 = T.copy()
        T2[:3, 3] *= 1.7
        for c in centres(rng, c2w_L, c2w_f, outline, depth, 20):
            a = WT.judge_in_pair(Relative(T, depth), outline, K, c, margin=0.0)
            b = WT.judge_in_pair(Relative(T2, depth * 1.7), outline, K, c, margin=0.0)
            assert a.away == b.away
            assert b.distance_m == pytest.approx(1.7 * a.distance_m, rel=1e-4, abs=1e-7)   # float32 depth


# -- empty -----------------------------------------------------------------------------------------------------------

def test_no_depth_or_no_pose_is_no_judgement():
    c2w_L, c2w_f, outline, depth, _ = scene(1)
    T = relative_of(c2w_L, c2w_f)
    j = WT.judge_in_pair(Relative(T, np.full_like(depth, np.nan)), outline, K, (256.0, 256.0))
    assert j.status == "no depth at the outline" and j.away is None
    j = WT.judge_in_pair(Relative(np.full((4, 4), np.nan), depth), outline, K, (256.0, 256.0))
    assert j.status == "no pose" and j.away is None
    j = WT.judge_in_pair(Relative(T, None, place=np.array([0.0, 0.0, -2.0])), outline, K, (256.0, 256.0))
    assert j.status == "place behind the sighting's camera"


def test_latest_sighting_is_the_one_state_of_reads():
    s = [WT.Seen(1, 12, 3.0, 100, 1, 1), WT.Seen(2, 24, 3.0, 100, 1, 1), WT.Seen(3, 36, -1.0, 100, 1, 1),
         WT.Seen(4, 48, 3.0, 10, 1, 1)]
    for th in (-4.0, -2.0, 0.0, 4.0):
        got = WT.latest_sighting(s, th)
        want = WT.state_of(s, [False] * 4, th)[1]
        assert (None if got is None else got.frame) == want


# -- broken: one property of the pass wrong --------------------------------------------------------------------------

def test_an_inverted_pose_or_a_wrong_depth_changes_the_calls():
    n, inv_diff, deep_diff = 0, 0, 0
    for seed in range(40):
        c2w_L, c2w_f, outline, depth, rng = scene(seed)
        T = relative_of(c2w_L, c2w_f)
        for c in centres(rng, c2w_L, c2w_f, outline, depth, 20):
            want = ray_rule(c2w_L, c2w_f, outline, depth, c)
            inv = WT.judge_in_pair(Relative(np.linalg.inv(T), depth), outline, K, c)
            deep = WT.judge_in_pair(Relative(T, depth * 2.5), outline, K, c)     # depth alone off: pose kept
            n += 1
            inv_diff += inv.away != want
            deep_diff += deep.away != want
    assert inv_diff > 0.1 * n and deep_diff > 0.05 * n


# -- the watch and the router with no positions anywhere --------------------------------------------------------------

class StubTracker:
    name, ident = "stub", {"tracker": "stub"}

    def __init__(self, centre, logit=2.0):
        self.centre, self.logit, self.calls = centre, logit, []

    def track(self, frames, jpegs, starts):
        self.calls.append(list(frames))
        return [[WT.Seen(k, f, self.logit, 200, *self.centre) for k, f in enumerate(frames[1:], start=1)]
                for _ in starts]


class StubPair:
    """A positions source from fixed poses (the truth, for the stub scene): records each pass it is asked for."""
    name, needs_pixels, declared = "stub-pair", True, {"source": "stub"}

    def __init__(self, c2w: dict, depth):
        self.c2w, self.depth, self.asked = c2w, depth, []

    def relative(self, a, b, camera):
        self.asked.append((int(a.index), int(b.index)))
        assert a.rgb is not None and b.rgb is not None                 # the pass reads both pictures
        return Relative(relative_of(self.c2w[int(a.index)], self.c2w[int(b.index)]), self.depth)


class NoPlaceCompare:
    """Stands in for MemoryOfViews with a lookup that lifts no place (step S3's walk): always says gone."""
    name = "stub-walk-compare"

    def __init__(self):
        self.lookup, self.n = SimpleNamespace(name="walk"), 0

    def answer(self, store, query, help, cal, qvec=None):
        self.n += 1
        return Answer(query.id, int(query.frame.index), True, "comparison", None, None, {"configuration": self.name})

    def manifest(self, store, query, help, cal):
        return {"configuration": self.name}


def routed_case(t, centre, logit=2.0, kept=(12, 24, 36, 48, 60), L=5):
    rgb = np.zeros((SIZE, SIZE, 3), np.uint8)
    jp = _jpeg_of(rgb)
    store = SimpleNamespace(jpeg={f: jp for f in kept})
    outline = np.zeros((SIZE, SIZE), bool)
    outline[246:266, 246:266] = True
    depth = np.full((SIZE, SIZE), 2.0, np.float32)
    eye = np.eye(4)
    c2w = {f: eye for f in list(kept) + [L, t]}
    h = Help().with_(sighting=Sighting(Frame(L, rgb), outline), source="test")    # no poses anywhere
    q = Query("q|0", None, Frame(t, rgb), Camera(K, (SIZE, SIZE)))
    cal = Calibration("c", 1.0, 0, 0.5, extra={"watch_threshold": 0.0})
    tr, pair, cmp_ = StubTracker(centre, logit), StubPair(c2w, depth), NoPlaceCompare()
    R = WT.Routed(cmp_, WT.Watch(tr, jpeg_of=lambda f: jp, positions=pair), k=2)
    return R, store, q, h, cal, tr, pair, cmp_


def test_routed_6p_reads_no_poses_and_one_pass():
    R, store, q, h, cal, tr, pair, cmp_ = routed_case(60, (256.0, 256.0))
    a = R.answer(store, q, h, cal)
    assert a.basis == "watching" and not a.gone and a.evidence["state"] == "place"
    assert pair.asked == [(5, 48)] and cmp_.n == 0                    # one pass: the sighting and the latest sighting
    assert a.evidence["judged_by"].startswith("6P") and a.evidence["pair"]["status"] == "judged"
    R, store, q, h, cal, tr, pair, cmp_ = routed_case(60, (420.0, 256.0))
    a = R.answer(store, q, h, cal)
    assert a.gone and a.evidence["state"] == "away" and a.evidence["latest_sighting"] == 48


def test_routed_6p_short_gap_and_no_sighting():
    R, store, q, h, cal, tr, pair, cmp_ = routed_case(24, (256.0, 256.0))
    a = R.answer(store, q, h, cal)
    assert a.basis == "comparison" and cmp_.n == 1 and not pair.asked
    R, store, q, h, cal, tr, pair, cmp_ = routed_case(60, (256.0, 256.0), logit=-5.0)    # never sighted
    a = R.answer(store, q, h, cal)
    assert a.basis == "watching" and not a.gone and a.evidence["state"] is None and not pair.asked


def test_the_ray_rule_watch_still_needs_a_place_lookup():
    with pytest.raises(ValueError):
        WT.Routed(NoPlaceCompare(), WT.Watch(StubTracker((256.0, 256.0))), k=2)
