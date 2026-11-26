"""The watch and the rule G(k) (percept/views/watch.py, docs/tracker-part.md).

Card-free: the ray rule, the radius, the belief and the router are checked on hand-built states with a stub tracker
and a stub comparison. On the data (skipped where study T's saved tracks or study J's extraction are absent): the
watch's per-row states equal S5's arm 6 on three sequences (the parity with study T's saved tracks), and the routed
answer path equals the comparison on short gaps and the saved states on the rest.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from percept.views import watch as WT                                   # noqa: E402
from percept.views.inputs import Calibration, Camera, Frame, Help, MissingHelp, Poses, Query, Sighting  # noqa: E402
from percept.views.system import Answer                                 # noqa: E402

K = np.array([[256.0, 0, 256], [0, 256.0, 256], [0, 0, 1]])
EYE = np.eye(4)


# -- geometry and belief -------------------------------------------------------------------------------------------

def test_ray_distance_on_and_off_the_ray():
    p = np.array([0.0, 0.0, 2.0])                                   # straight ahead of an identity camera
    assert WT.ray_distance(p, K, EYE, (256.0, 256.0)) == pytest.approx(0.0, abs=1e-12)
    # a pixel 64 to the right: the ray leaves at atan(0.25); distance from p is 2 sin(atan 0.25)
    assert WT.ray_distance(p, K, EYE, (320.0, 256.0)) == pytest.approx(2 * np.sin(np.arctan(0.25)), rel=1e-9)
    # a point behind the camera is measured to the camera's centre
    assert WT.ray_distance(np.array([0.0, 0.0, -1.0]), K, EYE, (256.0, 256.0)) == pytest.approx(1.0)
    assert not WT.is_away(p, 0.05, K, EYE, (256.0, 256.0))
    assert WT.is_away(p, 0.05, K, EYE, (320.0, 256.0))           # 0.49 m off the ray > 0.05 + 0.10


def test_radius_is_the_outline_as_a_disc_at_the_place_depth():
    r_px, z = 20.0, 3.0
    got = WT.radius_of(np.pi * r_px ** 2, np.array([0.0, 0.0, z]), EYE, K)
    assert got == pytest.approx(r_px * z / 256.0)
    assert WT.radius_of(100.0, np.array([0.0, 0.0, -1.0]), EYE, K) < 0


def seen(k, f, logit, area=100, c=(256.0, 256.0)):
    return WT.Seen(k, f, logit, area, c[0], c[1])


def test_belief_is_the_latest_confident_sighting():
    s = [seen(1, 12, 3.0), seen(2, 24, 3.0), seen(3, 36, -1.0), seen(4, 48, 3.0, area=10)]
    away = [False, True, False, True]
    assert WT.state_of(s, away, 0.0) == ("away", 24, 2)            # 36 under threshold, 48 under 25 pixels
    assert WT.state_of(s, away, -2.0) == ("place", 36, 3)
    assert WT.state_of(s, away, 4.0) == (None, None, 0)
    assert WT.gone_by_threshold(s, away, (-2.0, 0.0, 4.0)).tolist() == [False, True, False]


def test_frames_between_are_strict():
    assert WT.frames_between([0, 12, 24, 36, 48], 12, 48) == [24, 36]
    assert WT.frames_between({0: b"", 12: b""}, 5, 12) == []


# -- the router with stubs -----------------------------------------------------------------------------------------

class StubTracker:
    name, ident = "stub", {"tracker": "stub"}

    def __init__(self, centre):
        self.centre, self.calls = centre, []

    def track(self, frames, jpegs, starts):
        self.calls.append(list(frames))
        return [[seen(k, f, 2.0, 200, self.centre) for k, f in enumerate(frames[1:], start=1)] for _ in starts]


class StubLookup:
    name, routing, declared = "place", False, {"lookup": "stub"}

    def __init__(self, place):
        self._place = place

    def place(self, query, help, cal):
        help.need("sighting", "the place lookup")
        return self._place


class StubCompare:
    """Stands in for MemoryOfViews: always says gone by comparison."""
    name = "stub-compare"

    def __init__(self, place):
        self.lookup, self.n = StubLookup(place), 0

    def answer(self, store, query, help, cal, qvec=None):
        self.n += 1
        return Answer(query.id, int(query.frame.index), True, "comparison", None, None, {"configuration": self.name})

    def manifest(self, store, query, help, cal):
        return {"configuration": self.name}


def case(t, kept=(12, 24, 36, 48, 60), L=5, centre=(256.0, 256.0), place=(0.0, 0.0, 2.0), extra=None):
    store = SimpleNamespace(jpeg={f: b"jpeg" for f in kept})
    rgb = np.zeros((512, 512, 3), np.uint8)
    outline = np.zeros((512, 512), bool)
    outline[246:266, 246:266] = True
    poses = Poses({f: EYE for f in list(kept) + [L, t]})
    h = (Help().with_(sighting=Sighting(Frame(L, rgb), outline), source="test")
         .with_(poses=poses, source="test"))
    q = Query("q|0", None, Frame(t, rgb), Camera(K, (512, 512)))
    cal = Calibration("c", 1.0, 0, 0.5, extra={"watch_threshold": 0.0} if extra is None else extra)
    tr = StubTracker(centre)
    cmp_ = StubCompare(np.array(place))
    R = WT.Routed(cmp_, WT.Watch(tr, jpeg_of=lambda f: b"camera"), k=2)
    return R, store, q, h, cal, tr, cmp_


def test_short_gap_goes_to_the_comparison():
    R, store, q, h, cal, tr, cmp_ = case(t=24)                        # between 5 and 24: one kept frame (12)
    a = R.answer(store, q, h, cal)
    assert a.basis == "comparison" and a.gone and cmp_.n == 1 and not tr.calls
    assert a.manifest["router"]["route"] == "comparison" and a.manifest["router"]["n_between"] == 1


def test_long_gap_goes_to_the_watch_and_reads_the_latest_sighting():
    R, store, q, h, cal, tr, cmp_ = case(t=60, centre=(256.0, 256.0))   # 12, 24, 36, 48 between: n = 4
    a = R.answer(store, q, h, cal)
    assert cmp_.n == 0 and tr.calls == [[5, 12, 24, 36, 48]]
    assert a.basis == "watching" and not a.gone and a.evidence["state"] == "place" and a.evidence["n_between"] == 4
    R, store, q, h, cal, tr, cmp_ = case(t=60, centre=(400.0, 256.0))   # the mask's centre far off the place
    a = R.answer(store, q, h, cal)
    assert a.gone and a.evidence["state"] == "away" and a.evidence["latest_sighting"] == 48


def test_watch_reads_the_camera_picture_of_the_sighting_and_the_store_after():
    R, store, q, h, cal, tr, cmp_ = case(t=60)
    sight = h._v["sighting"]
    frames, _, _ = R.watch_part.replay(store, sight, 60)
    assert frames == [5, 12, 24, 36, 48]
    assert R.watch_part.first_jpeg(store, sight) == b"camera"            # the sighting is not a kept frame
    store.jpeg[5] = b"kept"
    assert R.watch_part.first_jpeg(store, sight) == b"kept"


def test_router_without_sighting_or_threshold():
    R, store, q, h, cal, tr, cmp_ = case(t=60)
    h2 = Help().with_(sighting=None, source="test").with_(poses=h._v["poses"], source="test")
    a = R.answer(store, q, h2, cal)
    assert a.basis == "comparison" and a.manifest["router"]["route"] == "comparison: no sighting"
    R, store, q, h, cal, tr, cmp_ = case(t=60, extra={})
    with pytest.raises(MissingHelp):
        R.answer(store, q, h, cal)
    R, store, q, h, cal, tr, cmp_ = case(t=60, place=(np.nan, 0.0, 2.0))
    a = R.answer(store, q, h, cal)
    assert a.basis == "fallback: no place" and not a.gone


def test_with_watch_uses_the_other_half(monkeypatch):
    from percept.views import adt
    monkeypatch.setattr(adt, "unit_folds", lambda: {"u0": 0, "u1": 1})
    w = {"evidence": "test", "halves": {"0": {"threshold": 1.0}, "1": {"threshold": 2.0}}}
    cal = Calibration("c", 1.0, 0, 0.5)
    assert WT.with_watch(cal, w, "u0").extra["watch_threshold"] == 2.0
    assert WT.with_watch(cal, w, "u1").extra["watch_threshold"] == 1.0


# -- on the data: parity with study T's saved tracks ---------------------------------------------------------------

def _have_data() -> bool:
    from percept.views import adt
    return WT.saved_tracks_dir().exists() and adt.UNITS.exists()


data = pytest.mark.skipif(not _have_data(), reason="study T's saved tracks or study J's extraction are not here")
SEQS = 3


@data
def test_parity_with_s5_arm_6_on_three_sequences():
    S5 = pytest.importorskip("s5_compare")      # a study module: absent from a copy without the studies
    from percept.views import adt, execute_summary as ES
    rs = adt.rows()
    sc = adt.scoring(rs)
    seqs = sorted({r["seq"] for r in rs})[:: max(1, len({r["seq"] for r in rs}) // SEQS)][:SEQS]
    idx = [i for i, r in enumerate(rs) if r["seq"] in seqs]
    E, _ = ES.load((ES.EXEC / "first", ES.EXEC / "second"), rs)
    X = E["place/X"][idx]
    sub = [rs[i] for i in idx]
    R = SimpleNamespace(rs=sub, key=[(r["seq"], int(r["row"])) for r in sub], n=len(sub),
                        sc=SimpleNamespace(area_px=sc.area_px[idx]))
    want = S5.tracker_calls(R, X)
    got = WT.saved_states(WT.saved_tracks_dir(), X, sub)
    assert len(sub) > 50
    assert (got["gone"] == want["sys_lat"]).all()
    assert (got["n_between"] == want["n_recs"]).all()


@data
def test_routed_answers_on_one_sequence():
    from percept.views import adt, run
    rs = adt.rows()
    seq = sorted({r["seq"] for r in rs})[0]
    plain = run.answer_adt(seq)
    routed = run.answer_adt(seq, watch=2, tracker="saved")
    U = adt.Unit(seq)
    for a, b, r in zip(plain, routed, [r for r in rs if r["seq"] == seq]):
        n = len(WT.frames_between(U.kept, int(r["L"]), int(r["t"])))
        assert b["manifest"]["router"]["n_between"] == n
        if n < 2:
            assert (a["gone"], a["basis"]) == (b["gone"], b["basis"])
        else:
            assert b["basis"] == "watching" or b["basis"].startswith("fallback")
