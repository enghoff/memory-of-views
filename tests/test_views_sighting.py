"""Step S2's own-sighting lookups and places (percept/views/sighting.py; docs/own-sighting.md), on hand-built cases."""
import numpy as np
import pytest

from percept.views import sighting as SG
from percept.views import store as ST
from percept.views.inputs import Calibration, Camera, Frame, Help, MissingHelp, Poses, Query

K = np.array([[256.0, 0, 256], [0, 256.0, 256], [0, 0, 1]])
CAM = Camera(K, (512, 512))


def test_here_inside_behind_outside_nan():
    X = np.array([[0, 0, 2.0], [0, 0, -2.0], [5.0, 0, 1.0], [np.nan] * 3, [0, 0, 0.05]])
    assert SG.here(X, np.eye(4), K, (512, 512)).tolist() == [True, False, False, False, False]


def test_here_backwards_camera_excludes():
    back = np.diag([-1.0, 1.0, -1.0, 1.0])           # the camera turned to face backwards
    assert not SG.here(np.array([[0, 0, 2.0]]), back, K, (512, 512))[0]


def test_last_good_rho():
    fr = np.array([1, 2, 3])
    s = np.array([0.9, 0.5, 0.85], np.float32)
    c = np.ones(3, bool)
    assert SG.last_good(fr, s, c, 1.0) == 0
    assert SG.last_good(fr, s, c, 0.9) == 2           # 0.85 >= 0.81, the latest
    assert SG.last_good(fr, s, c, 0.5) == 2
    assert SG.last_good(fr, s, np.array([True, True, False]), 0.5) == 1
    assert SG.last_good(fr, s, np.zeros(3, bool), 0.9) == ST.NOT_FOUND
    # rho = 1 is the store's best among the candidates, the latest on ties
    s2 = np.array([0.9, 0.9, 0.1], np.float32)
    assert SG.last_good(fr, s2, c, 1.0) == ST.best(fr, s2, c) == 1


def test_told_last_three_frames():
    fr = np.array([10, 10, 20, 30, 40, 50])
    s = np.array([0.99, 0.2, 0.5, 0.6, 0.7, 0.98], np.float32)
    assert SG.told(fr, s, 40) == 4                    # frames 20, 30, 40: the best is 0.7
    assert SG.told(fr, s, 30) == 0                    # frames 10, 20, 30
    assert SG.told(fr, s, 5) == ST.NOT_FOUND


def _store():
    st = ST.Store(4, (512, 512), {"origin": "test"})
    m = np.zeros((512, 512), bool)
    m[246:266, 246:266] = True
    for f in (0, 12, 24):
        st.write(f, b"jpg", [[240, 240, 270, 270], [0, 0, 10, 10]], ST.unit(np.eye(4)[:2] + 0.01), [1, 1], [m, m * 0])
    return st


def test_places_lift_and_world():
    st = _store()
    P, secs = SG.places_for(st, lambda f, jpg: np.full((512, 512), 2.0, np.float32), K)
    assert secs["frames"] == 3
    assert np.allclose(P.pc[0], [0, 0, 2.0], atol=0.01) and not np.isfinite(P.pc[1]).any()
    assert P.area[0] == 400 and P.area[1] == 0
    poses = Poses({f: np.eye(4) for f in (0, 12, 24)})
    shift = np.eye(4)
    shift[:3, 3] = [1, 0, 0]
    poses = Poses({0: np.eye(4), 12: shift, 24: np.eye(4)})
    W = P.world([0, 2], st.frame, poses, 0.5)
    assert np.allclose(W, [[0, 0, 1.0], [1, 0, 1.0]], atol=0.01)


def test_anywhere_reads_no_help_and_keeps_before_t():
    st = _store()
    h = Help()
    q = Query("q", None, Frame(24, np.zeros((512, 512, 3), np.uint8)), CAM)
    got = SG.BestAnywhere().find(st, np.eye(4)[1], q, h, None)
    assert got.status == "view" and got.view["frame"] == 12 and got.view["entry"] == 3
    assert h.declared() == {"supplied": {}, "read": {}}


def test_here_lookup_needs_positions_and_uses_places():
    st = _store()
    st.places, _ = SG.places_for(st, lambda f, jpg: np.full((512, 512), 2.0, np.float32), K)
    q = Query("q", None, Frame(36, np.zeros((512, 512, 3), np.uint8)), CAM)
    cal = Calibration("c", 1.0, 0, 0.1, lift_scale=1.0)
    with pytest.raises(MissingHelp):
        SG.LastGoodHere(0.9).find(st, np.eye(4)[0], q, Help(), cal)
    h = Help().with_(poses=Poses({f: np.eye(4) for f in (0, 12, 24, 36)}), source="test")
    got = SG.LastGoodHere(0.9).find(st, np.eye(4)[0], q, h, cal)
    assert got.status == "view" and got.view["frame"] == 24 and got.view["entry"] == 4
    assert "sighting" not in h.declared()["read"]
    away = np.eye(4)
    away[:3, 3] = [0, 0, 5]                            # the current camera beyond the places: none is here
    h2 = Help().with_(poses=Poses({0: np.eye(4), 12: np.eye(4), 24: np.eye(4), 36: away}), source="test")
    assert SG.LastGoodHere(0.9).find(st, np.eye(4)[0], q, h2, cal).status == "no candidate"


def test_told_needs_the_time_alone():
    st = _store()
    st.places, _ = SG.places_for(st, lambda f, jpg: np.full((512, 512), 2.0, np.float32), K)
    q = Query("q", None, Frame(36, np.zeros((512, 512, 3), np.uint8)), CAM)
    cal = Calibration("c", 1.0, 0, 0.1, lift_scale=1.0)
    h = Help().with_(poses=Poses({f: np.eye(4) for f in (0, 12, 24, 36)}), source="test")
    with pytest.raises(MissingHelp):
        SG.Told().find(st, np.eye(4)[0], q, h, cal)
    h = h.with_(sighting_time=12, source="test")
    got = SG.Told().find(st, np.eye(4)[0], q, h, cal)
    assert got.status == "view" and got.view["frame"] == 24          # W's lookup around the place: the latest best
    assert set(h.declared()["read"]) == {"sighting_time", "poses"}
