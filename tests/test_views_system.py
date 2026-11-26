"""The memory of views as one program, on a hand-built scene with known answers, with no model run
(percept/views/system.py, store.py, inputs.py; docs/memory-of-views.md, sections 4 and 7): frames in, a store
written, a query answered; the declared help, and what happens when a piece is withheld.

The scene is study G2's (two views of a room; in one version the thing was removed, in the other it is still there
and covered), from tests/views_golden.npz. The remembered frame is painted so that a colour descriptor tells the
thing's region (red) from another region (blue)."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from percept.views import rule as RL, score as SC, store as ST
from percept.views.inputs import Calibration, Camera, Frame, Help, MissingHelp, Photo, Poses, Query, Sighting
from percept.views.proposer import GivenRegions, Regions
from percept.views.system import MemoryOfViews, PlaceLookup, WindowLookup
from percept.views.twoview import SavedMaps

G = np.load(Path(__file__).resolve().parent / "views_golden.npz")
K, CL, CT = G["scene/K"], G["scene/CL"], G["scene/CT"]
CAL = Calibration("test", 1.0, RL.AB_GRID.index((0.0, 1.0)), 0.1, "the hand-built scene", lift_scale=1.0)
REMEMBERED, T = 12, 36


class Colour:
    """A stand-in descriptor: the mean colour inside the box, unit length."""
    name, dim, ident = "colour", 3, {"descriptor": "mean colour (a test stand-in)"}

    def describe(self, rgb, boxes, window=None):
        out = []
        for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4):
            v = rgb[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))].reshape(-1, 3).mean(0) + 1e-6
            out.append(v / np.linalg.norm(v))
        return np.asarray(out, np.float16)


def scene(name: str):
    DL, Dt = G[f"scene/{name}/DL_mm"].astype(np.float32) / 1000.0, G[f"scene/{name}/Dt_mm"].astype(np.float32) / 1000.0
    mask = np.unpackbits(G[f"scene/{name}/mask"])[:512 * 512].reshape(512, 512).astype(bool)
    other = np.roll(mask, 160, axis=1)
    rgb = np.full((512, 512, 3), 90, np.uint8)
    rgb[mask], rgb[other] = (220, 20, 20), (20, 20, 220)
    return DL, Dt, mask, other, rgb


def box_of(m):
    v, u = np.nonzero(m)
    return [float(u.min()), float(v.min()), float(u.max() + 1), float(v.max() + 1)]


def program(name: str, lookup):
    DL, Dt, mask, other, rgb = scene(name)
    regions = Regions(np.asarray([box_of(other), box_of(mask)], np.float32), np.stack([other, mask]), np.array([0.9, 0.8]))
    maps = SavedMaps("saved", pair=lambda a, t: (DL, Dt))
    M = MemoryOfViews(Colour(), lookup, maps, GivenRegions([regions]), kept_step=12)
    store, secs = M.write([Frame(REMEMBERED, rgb)], (512, 512))
    photo = np.full((64, 64, 3), 90, np.uint8)
    photo[16:48, 16:48] = (215, 25, 25)
    q = Query(f"{name}|0", Photo(photo, (16.0, 16.0, 48.0, 48.0), (0, 0, 64, 64), "a test photo"),
              Frame(T, np.zeros((512, 512, 3), np.uint8)), Camera(K, (512, 512), "the hand-built camera"))
    return M, store, q, (DL, mask, rgb)


def helped(window=True, sighting=None, poses=True) -> Help:
    h = Help()
    if window:
        h = h.with_("a test window", search_window=(0, 24))
    if sighting is not None:
        h = h.with_("a test sighting", sighting=sighting)
    if poses:
        h = h.with_("the hand-built poses", poses=Poses({REMEMBERED: CL, T: CT}, "the hand-built poses"))
    return h


def test_frames_in_a_store_written_a_query_answered():
    answers = {}
    for name in ("removed", "covered"):
        M, store, q, _ = program(name, WindowLookup())
        assert len(store) == 2 and store.meta["mask_source"] == "writer" and store.meta["origin"] == "written by this run"
        a = M.answer(store, q, helped(), CAL)
        assert a.basis == "comparison" and a.retrieved_view["entry"] == 1 and a.retrieved_view["frame"] == REMEMBERED
        assert a.evidence["has_footprint"] and len(a.evidence["free_share"]) == 9
        answers[name] = a
    assert answers["removed"].gone and not answers["covered"].gone
    truth = {"removed|0": {"label": 0, "unit": 0, "weight": 1.0}, "covered|0": {"label": 1, "unit": 1, "weight": 1.0}}
    assert SC.score_answers([(a.query, a.gone) for a in answers.values()], truth)["J"] == 1.0


def test_the_manifest_says_what_was_supplied_and_what_was_read():
    M, store, q, _ = program("removed", WindowLookup())
    m = M.answer(store, q, helped(), CAL).record()["manifest"]
    assert set(m["help"]["supplied"]) == {"search_window", "poses"}             # (a) and (c); (b) neither supplied ...
    assert m["help"]["read"] == {"search_window": ["the window lookup"], "poses": ["the comparison"]}   # ... nor read
    assert m["calibration"]["id"] == "test" and m["calibration"]["threshold"] == 0.1
    assert m["configuration"] == "window+saved" and m["store"]["mask_source"] == "writer"
    assert m["camera"]["source"] == "the hand-built camera" and "hidden and still there" in m["answer_scope"]


def test_withheld_help_fails_at_the_part_that_needs_it():
    M, store, q, _ = program("removed", WindowLookup())
    with pytest.raises(MissingHelp, match="the window lookup needs 'search_window'"):
        M.answer(store, q, helped(window=False), CAL)
    with pytest.raises(MissingHelp, match="the comparison needs 'poses'"):
        M.answer(store, q, helped(poses=False), CAL)
    P, store, q, (DL, mask, rgb) = program("removed", PlaceLookup(depth_of=lambda fr: None))
    with pytest.raises(MissingHelp, match="the place lookup needs 'sighting'"):
        P.answer(store, q, helped(window=False), CAL)
    with pytest.raises(MissingHelp, match="no pose was declared for frame"):
        P.answer(store, q, helped(window=False, sighting=Sighting(Frame(REMEMBERED, rgb), mask)).with_(
            "a pose short", poses=Poses({T: CT}, "a pose short")), CAL)


def test_help_is_passed_one_named_piece_at_a_time_with_its_source():
    with pytest.raises(ValueError):
        Help().with_("somewhere", label=1)
    with pytest.raises(ValueError):
        Help().with_("", search_window=(0, 1))
    h = Help().with_("the truth", search_window=None)                           # supplied, and the source has none
    assert h.has("search_window") and h.need("search_window", "a part") is None
    assert h.declared() == {"supplied": {"search_window": "the truth"}, "read": {"search_window": ["a part"]}}
    assert Help().declared() == {"supplied": {}, "read": {}}


def test_the_tasks_own_inputs_have_no_field_for_truth():
    names = lambda c: {f.name for f in dataclasses.fields(c)}                   # noqa: E731
    assert names(Frame) == {"index", "rgb", "time_s"}
    assert names(Photo) == {"rgb", "box", "window", "source"}
    assert names(Query) == {"id", "photo", "frame", "camera"}
    assert names(Camera) == {"K", "size", "source"}


def test_the_place_lookup_lifts_the_sighting_and_finds_the_view_with_no_window():
    for name, gone in (("removed", True), ("covered", False)):
        DL0 = scene(name)[0]
        M, store, q, (DL, mask, rgb) = program(name, PlaceLookup(depth_of=lambda fr, _d=DL0: _d, r=0.05))
        a = M.answer(store, q, helped(window=False, sighting=Sighting(Frame(REMEMBERED, rgb), mask)), CAL)
        assert a.basis == "comparison" and a.retrieved_view["entry"] == 1 and a.gone == gone
        read = a.manifest["help"]["read"]
        assert set(read) == {"sighting", "poses"} and "the place lookup" in read["poses"] and "the comparison" in read["poses"]
        assert a.manifest["lookup"]["routing"] == "off" and a.manifest["lookup"]["margin_m"] == 0.05


def test_nothing_to_compare_is_a_fixed_call_that_says_so():
    M, store, q, _ = program("removed", WindowLookup())
    no_photo = Query(q.id, None, q.frame, q.camera)
    a = M.answer(store, no_photo, helped(), CAL)
    assert not a.gone and a.basis == "fallback: no photo" and a.retrieved_view is None and a.evidence is None
    a = M.answer(store, q, Help().with_("the truth", search_window=None).with_("poses", poses=Poses({}, "none")), CAL)
    assert not a.gone and a.basis == "fallback: no window"
    a = M.answer(store, q, Help().with_("a window with no kept frame", search_window=(1, 5)).with_(
        "poses", poses=Poses({}, "none")), CAL)
    assert not a.gone and a.basis == "fallback: no candidate"
    del store.masks[1]                                                           # a region with no mask
    a = M.answer(store, q, helped(), CAL)
    assert not a.gone and a.basis == "fallback: no mask for the region" and a.retrieved_view["entry"] == 1


def test_a_view_at_or_after_the_test_frame_is_never_returned():
    M, store, q, _ = program("removed", WindowLookup())
    early = Query(q.id, q.photo, Frame(REMEMBERED, q.frame.rgb), q.camera)       # the test frame is the kept frame
    a = M.answer(store, early, helped(), CAL)
    assert a.basis == "fallback: no candidate"


def test_the_store_keeps_its_frames_masks_and_order_and_survives_the_disk(tmp_path):
    M, store, q, (DL, mask, rgb) = program("removed", WindowLookup())
    assert np.array_equal(store.mask(1), mask) and store.mask(7) is None
    nb = store.nbytes()
    assert nb["total"] == nb["frames_jpeg"] + nb["vectors"] + nb["boxes_scores"] + nb["masks"] and nb["frames_jpeg"] > 0
    with pytest.raises(ValueError, match="in order"):
        store.write(REMEMBERED, b"x", np.zeros((0, 4)), np.zeros((0, 3)), np.zeros(0))
    store.save(tmp_path / "s.npz")
    back = ST.Store.load(tmp_path / "s.npz")
    assert np.array_equal(back.frame, store.frame) and np.array_equal(back.vec, store.vec) and back.meta == store.meta
    assert np.array_equal(back.mask(1), mask) and back.jpeg == store.jpeg and back.size == (512, 512)
    assert M.answer(back, q, helped(), CAL).gone


def test_a_lookup_refuses_entries_with_no_vector_and_the_window_keeps_before_the_test_frame():
    st = ST.Store.imported([0, 12, 12, 24], np.zeros((4, 4)), np.zeros(4), np.eye(4, 3), [True, True, False, True], {}, (8, 8), {})
    with pytest.raises(ValueError, match="no vector"):
        st.sims(np.array([1, 2]), np.ones(3))
    assert list(ST.window_candidates(st.frame.astype(np.int64), (0, 24), 24)) == [0, 1, 2]
    assert list(ST.window_candidates(st.frame.astype(np.int64), (6, 24), 30)) == [1, 2, 3]
    assert len(ST.window_candidates(st.frame.astype(np.int64), None, 30)) == 0
    # ties: the latest kept frame, then the later entry
    f, s = np.array([0, 12, 12, 24, 24]), np.array([0.5, 0.9, 0.9, 0.9, 0.9], np.float32)
    assert ST.best(f, s) == 4 and ST.best(f, s, np.array([1, 1, 1, 0, 0], bool)) == 2
    assert ST.place_lookup(f, s, np.zeros(5, bool)) == ST.NOT_FOUND


def test_the_place_filter_widens_with_nearness_and_ignores_what_is_behind_the_camera():
    boxes = np.array([[100.0, 100.0, 120.0, 120.0]] * 3)
    uvz = np.array([[125.0, 110.0, 2.0], [125.0, 110.0, 8.0], [110.0, 110.0, 0.05]])
    # 0.05 m at 2 m is 6.4 pixels, at 8 m 1.6 pixels: the point 5 pixels outside the box is at the place only when near
    assert list(ST.at_place(boxes, uvz, 0.05, 256.0)) == [True, False, False]


def test_the_seen_elsewhere_rule():
    f = np.array([12, 24, 36, 48])
    s = np.array([0.5, 0.6, 0.7, 0.4], np.float32)
    near, far = np.array([1, 0, 0, 0], bool), np.array([0, 1, 1, 1], bool)
    assert ST.seen_elsewhere(f, s, far, near, 12, 0.5, 60) == 2                  # the latest good sighting is elsewhere
    assert ST.seen_elsewhere(f, s, far, near, 36, 0.5, 60) == ST.NOT_FOUND       # nothing as good after the start
    assert ST.seen_elsewhere(f, s, far, near, 12, 0.5, 36) == 1                  # only what is before the test frame
    near2, far2 = np.array([1, 0, 1, 0], bool), np.array([0, 1, 0, 1], bool)
    assert ST.seen_elsewhere(f, s, far2, near2, 12, 0.5, 60) == ST.NOT_FOUND     # a later sighting at the place cancels
    neither = np.zeros(4, bool)
    assert ST.seen_elsewhere(f, s, neither, near, 12, 0.5, 60) == ST.NOT_FOUND   # between the margins: ignored
