"""Across a break the comparison takes its relative pose from MASt3R by PnP (docs/break-pose.md, section 8), card-free.

The first study found that across a real break MapAnything's pass on the remembered view and the later visit's frame
gets the rotation about right and the translation wrong, and that this loses the remembered place. The second
attempt keeps the pass for both views' depth and replaces only its relative pose, across a declared break only, by
MASt3R's (study D's contract: the pair both ways in one batch, the pose of the remembered view in the current one by
PnP on the current frame's points in the remembered view's frame, the current camera's intrinsics), its translation
put into the pass's units by the median ratio of the two models' depths of the remembered view (`join_pose`). On
continuous video (no break declared) the pose source is never asked and the pass is the pair exactly as before, so no
Aria Digital Twin row moves.

Stand-in models only."""
from __future__ import annotations

import numpy as np
import pytest

from percept.views import store as ST
from percept.views.inputs import Calibration, Camera, Frame, Help, Query
from percept.views.system import Found, MemoryOfViews
from percept.views.twoview import Reconstruction, join_pose, mast3r_frame, pnp_pose

W, H = 64, 48
K = np.array([[50.0, 0, W / 2], [0, 50.0, H / 2], [0, 0, 1]])
CAL = Calibration("test", 1.0, 0, 0.35, "test")


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rot(axis, deg):
    import cv2
    return cv2.Rodrigues(unit(axis) * np.radians(deg))[0]


def pose(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


# -- MASt3R's own framing of a picture ----------------------------------------------------------------------------------

def test_mast3r_frame_is_its_loaders():
    """The long side to 512, then a centre crop to multiples of 16, as an affine map of pixel-edge coordinates
    (x' = sx x - ox); a square is kept square at 512 (study D's contract on ADT's frames)."""
    assert mast3r_frame((640, 480)) == (0.8, 0.8, 0.0, 0.0, (512, 384))
    assert mast3r_frame((480, 640)) == (0.8, 0.8, 0.0, 0.0, (384, 512))
    assert mast3r_frame((512, 512)) == (1.0, 1.0, 0.0, 0.0, (512, 512))
    sx, sy, ox, oy, size = mast3r_frame((1000, 600))       # resized to 512 x 307, cropped to 512 x 304
    assert size == (512, 304) and (ox, oy) == (0.0, 1.0)
    assert sx == pytest.approx(0.512) and sy == pytest.approx(307 / 600)


# -- the pose by PnP --------------------------------------------------------------------------------------------------

def test_pnp_pose_recovers_a_known_pose():
    """Every pixel of the current frame with its point in the remembered view's frame: PnP gives back the pose of the
    remembered view in the current one (x_t = R x_f + t) and counts its inliers."""
    h, w = 96, 128
    Kp = np.array([[100.0, 0, w / 2], [0, 100.0, h / 2], [0, 0, 1]])     # pixel centres at index + 0.5
    T = pose(rot([0.2, 1, 0.1], 25), [0.4, -0.1, 0.3])
    v, u = np.mgrid[0:h, 0:w]
    z = 2.0 + 0.5 * np.sin(u / 9.0) + 0.3 * np.cos(v / 7.0)            # the current frame's depth
    ray = np.stack([(u + 0.5 - Kp[0, 2]) / Kp[0, 0], (v + 0.5 - Kp[1, 2]) / Kp[1, 1], np.ones_like(z)], -1)
    Xt = ray * z[..., None]
    Xf = (np.linalg.inv(T) @ np.c_[Xt.reshape(-1, 3), np.ones(h * w)].T)[:3].T.reshape(h, w, 3)
    conf = np.random.default_rng(1).uniform(1, 5, (h, w))
    got, n = pnp_pose(Xf, conf, Kp)
    assert np.allclose(got, T, atol=1e-5) and n >= 0.4 * h * w
    bad, n0 = pnp_pose(np.full((h, w, 3), np.nan), conf, Kp)
    assert np.isnan(bad).all() and n0 == 0


# -- the join: MASt3R's pose in the pass's units --------------------------------------------------------------------------

def recon(d0, d1, c2w0=np.eye(4)):
    return Reconstruction((d0.astype(np.float16), d1.astype(np.float16)), (c2w0, c2w0), (K, K), (W, H),
                          "the model's own, the remembered view the reference", {"poses": False, "intrinsics": True},
                          {"model": "stand-in"})


def test_join_pose_puts_the_translation_in_the_passs_units():
    """The pass's depth is a = 1.6 times the truth and MASt3R's b = 0.9 times, its pose's translation 0.9 times the
    true one: the joined pose is the true pose at the pass's scale, the rotation untouched, the reconstruction's depth
    the pass's own."""
    rng = np.random.default_rng(0)
    true = rng.uniform(1.0, 4.0, (H, W))
    d0 = 1.6 * true
    d0[:5] = np.nan                                         # the pass's holes are skipped
    m3 = 0.9 * true
    m3[-5:] = np.nan
    R, t = rot([0, 1, 0], 30), np.array([0.5, 0.05, -0.2])
    c2w0 = pose(rot([1, 0, 0], 10), [1.0, 2.0, 3.0])        # the pass's own frame: only the relative pose matters
    got = join_pose(recon(d0, 1.6 * true, c2w0), pose(R, 0.9 * t), m3)
    assert got is not None
    r, info = got
    assert info["scale"] == pytest.approx(1.6 / 0.9, rel=2e-3)
    T_used = np.linalg.inv(r.c2w[1]) @ r.c2w[0]            # the remembered view in the current one
    assert np.allclose(T_used[:3, :3], R, atol=1e-9)
    assert np.allclose(T_used[:3, 3], 1.6 * t, rtol=3e-3)
    assert np.allclose(r.c2w[0], c2w0) and r.depth[0] is not None
    assert np.array_equal(np.asarray(r.depth[0]), np.asarray(recon(d0, true).depth[0]), equal_nan=True)
    assert r.ident["break_pose"]["scale"] == pytest.approx(info["scale"])


def test_join_pose_refuses_without_common_depth():
    d0 = np.full((H, W), 2.0)
    assert join_pose(recon(d0, d0), np.eye(4), np.full((H, W), np.nan)) is None
    T = np.full((4, 4), np.nan)
    assert join_pose(recon(d0, d0), T, d0) is None


# -- the program --------------------------------------------------------------------------------------------------------

class Desc:
    dim, ident = 4, {"fake": "descriptor"}

    def describe(self, rgb, boxes, window=None):
        return np.tile(unit([1, 0, 0, 0]), (len(boxes), 1)).astype(np.float16)

    def describe_view(self, rgbs):
        raise AssertionError("no whole-view vector is read")


class Pair:
    """Stand-in pass: records each call; a flat scene 2 m away, both cameras at the origin."""
    name, needs_poses, ident = "fake-pair", False, {"fake": "pair"}

    def __init__(self):
        self.calls = []

    def reconstruct(self, remembered, current, camera, poses=None, camera_remembered=None, **kw):
        self.calls.append({"remembered": int(remembered.index), "current": int(current.index), "poses": poses,
                           "kw": dict(kw)})
        return Reconstruction((np.full((H, W), 2.0, np.float16), np.full((H, W), 2.0, np.float16)),
                              (np.eye(4), np.eye(4)), (K, K), (W, H), "fake", {"poses": False, "intrinsics": True},
                              dict(self.ident))


class Pose:
    """Stand-in pose source: the current camera moved 0.3 to the right in MASt3R's units, its depth half the pass's."""
    name, ident = "fake-pose", {"fake": "pose"}

    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def relative(self, remembered, current, camera):
        self.calls.append((int(remembered.index), int(current.index)))
        if self.fail:
            return None
        return {"T": pose(np.eye(3), [-0.3, 0, 0]), "depth0": np.full((H, W), 1.0, np.float32), "inliers": 900}


class Fixed:
    name, declared = "fixed", {"lookup": "fixed"}

    def __init__(self, entry):
        self.entry = entry

    def find(self, store, qvec, query, help, cal=None):
        return Found("view", store.view(self.entry, 1.0))


def store_of(meta):
    from percept.views.system import _jpeg_of
    st = ST.Store(4, (W, H), meta)
    m = np.zeros((1, H, W), bool)
    m[0, 18:30, 26:38] = True
    for f in range(0, 1000, 24):
        st.write(f, _jpeg_of(np.full((H, W, 3), 100, np.uint8)), [[26, 18, 38, 30]], [unit([1, 0, 0, 0])], [0.9], m)
    return st


def ask(t):
    return Query("q", None, Frame(t, np.full((H, W, 3), 90, np.uint8)), Camera(K, (W, H), "test"))


def program(pair, pose_source=None, bridge=0):
    return MemoryOfViews(Desc(), Fixed(10), pair, compare_positions=False, break_pose=pose_source, bridge=bridge)


def spy(monkeypatch):
    """The reconstruction the rule reads."""
    from percept.views import system as SY
    seen, real = [], SY.RL.from_reconstruction

    def rec(mask, r, scale):
        seen.append(r)
        return real(mask, r, scale)
    monkeypatch.setattr(SY.RL, "from_reconstruction", rec)
    return seen


def test_continuous_video_never_asks_the_pose_source(monkeypatch):
    """No break declared (every Aria Digital Twin store): the pose source is never asked, the pass is called exactly
    as the plain program calls it, and the answer is the same."""
    st = store_of({"fps": 30.0})
    seen = spy(monkeypatch)
    p0, p1, src = Pair(), Pair(), Pose()
    a0 = program(p0).answer(st, ask(2000), Help(), CAL, qvec=unit([1, 0, 0, 0]))
    a1 = program(p1, src).answer(st, ask(2000), Help(), CAL, qvec=unit([1, 0, 0, 0]))
    assert src.calls == [] and p0.calls == p1.calls and p1.calls[0]["poses"] is None and p1.calls[0]["kw"] == {}
    assert (a0.gone, a0.basis, a0.evidence, a0.retrieved_view) == (a1.gone, a1.basis, a1.evidence, a1.retrieved_view)
    assert np.allclose(seen[0].c2w[1], seen[1].c2w[1]) and "break_pose" not in a1.manifest


def test_after_a_break_the_pose_is_mast3rs(monkeypatch):
    """Across a declared break: the pass runs as before (no positions, no anchors), and the rule reads its depth with
    MASt3R's pose, the translation doubled into the pass's units (the pass's depth is twice MASt3R's)."""
    st = store_of({"fps": 60.0, "visit_frames": 1000})
    seen = spy(monkeypatch)
    pair, src = Pair(), Pose()
    t = st.after_break(5)
    ans = program(pair, src).answer(st, ask(t), Help(), CAL, qvec=unit([1, 0, 0, 0]))
    assert pair.calls == [{"remembered": 240, "current": t, "poses": None, "kw": {}}] and src.calls == [(240, t)]
    assert np.allclose(seen[-1].c2w[1][:3, 3], [0.6, 0, 0]) and np.allclose(seen[-1].c2w[0], np.eye(4))
    bp = ans.manifest["break_pose"]
    assert bp["used"] is True and bp["scale"] == pytest.approx(2.0) and bp["inliers"] == 900
    assert np.allclose(np.asarray(bp["T_used"])[:3, 3], [-0.6, 0, 0])
    assert np.allclose(np.asarray(bp["c2w_pass"]), np.eye(4))


def test_a_failed_pose_keeps_the_passs_own(monkeypatch):
    st = store_of({"fps": 60.0, "visit_frames": 1000})
    seen = spy(monkeypatch)
    ans = program(Pair(), Pose(fail=True)).answer(st, ask(st.after_break(5)), Help(), CAL, qvec=unit([1, 0, 0, 0]))
    assert np.allclose(seen[-1].c2w[1], np.eye(4))
    assert ans.manifest["break_pose"]["used"] is False and "no pose" in ans.manifest["break_pose"]["why"]


def test_bridging_views_and_mast3rs_pose_are_not_combined():
    with pytest.raises(ValueError, match="bridg"):
        program(Pair(), Pose(), bridge=3)
