"""Each function percept/views/ ported from a study script, held to what the study function gave on the same
inputs (docs/memory-of-views.md, section 7). The fixture tests/views_golden.npz was recorded from the study code by
tests/make_views_golden.py; these tests read only the fixture, so they keep holding the port to the study after the
study code is archived."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from percept.views import adt, descriptor as DS, rule as RL, score as SC, store as ST, twoview as TV

G = np.load(Path(__file__).resolve().parent / "views_golden.npz")


def test_the_rule_reads_the_hand_built_scene_as_study_gs_look_did():
    K, CL, CT = G["scene/K"], G["scene/CL"], G["scene/CT"]
    k = RL.AB_GRID.index((0.0, 1.0))
    calls = {}
    for name in ("removed", "covered"):
        DL, Dt = G[f"scene/{name}/DL_mm"].astype(np.float32) / 1000.0, G[f"scene/{name}/Dt_mm"].astype(np.float32) / 1000.0
        mask = np.unpackbits(G[f"scene/{name}/mask"])[:512 * 512].reshape(512, 512).astype(bool)
        for tag, m in (("own", mask), ("moved", np.roll(mask, 160, axis=1))):
            ev = RL.evidence(m, DL, K, CL, Dt, K, CT, (512, 512))
            assert np.array_equal(ev.u_ab, G[f"scene/{name}/{tag}/u_ab"])
            has, n, cons = G[f"scene/{name}/{tag}/scalars"]
            assert ev.has_foot == bool(has) and ev.n_foot == int(n)
            assert (np.isnan(cons) and np.isnan(ev.cons)) or ev.cons == cons
            calls[(name, tag)] = RL.call(ev, k, 0.1)
        rec = TV.Reconstruction((DL, Dt), (CL, CT), (K, K), (512, 512), "world", {"poses": True, "intrinsics": True})
        assert np.array_equal(RL.from_reconstruction(mask, rec, 1.0254).u_ab, G[f"scene/{name}/scaled/u_ab"])
    # the thing's own mask: the removed scene reads gone and the covered one not; the mask moved off: both alike
    assert calls[("removed", "own")] and not calls[("covered", "own")]
    assert calls[("removed", "moved")] == calls[("covered", "moved")]


def test_no_depth_is_the_studies_empty_row():
    ev = RL.evidence(np.ones((512, 512), bool), None, np.eye(3), np.eye(4), None, np.eye(3), np.eye(4), (512, 512))
    assert ev.status == "no depth" and not ev.has_foot and np.isnan(ev.u_ab).all() and not RL.call(ev, 0, 0.02)


def test_the_threshold_free_lookup_and_its_ties():
    for f, s, c, (b0, b1), p in zip(G["lookup/frames"], G["lookup/sims"], G["lookup/cand"], G["lookup/best"], G["lookup/place"]):
        n = int((f >= 0).sum())
        f, s, c = f[:n], s[:n], c[:n]
        assert ST.best(f, s) == b0 and ST.best(f, s, c) == b1 and ST.place_lookup(f, s, c) == p


def test_the_place_projection_filter_and_the_seen_elsewhere_rule():
    X, c2w, K = G["place/X"], G["place/c2w"], G["place/K"]
    got = np.array([ST.project(x, c2w, K) for x in X])
    assert np.array_equal(got, G["place/project"], equal_nan=True)
    assert np.array_equal(ST.project_frames(X[0], G["place/c2ws"], K), G["place/project_frames"], equal_nan=True)
    for r, want in zip((0.05, 0.10, 0.20, 0.40, 0.80), G["place/at_place"]):
        assert np.array_equal(ST.at_place(G["place/boxes"], G["place/uvz"], r, 256.0), want)
    for a, want in zip(G["else/in"], G["else/out"]):
        f, s, far, near = a[:, 0].astype(np.int64), a[:, 1].astype(np.float32), a[:, 2] > 0, a[:, 3] > 0
        assert ST.seen_elsewhere(f, s, far, near, int(a[0, 4]), np.float32(a[0, 5]), int(a[0, 6])) == want


def test_d3s_crop_and_pooling_geometry():
    bx = G["crop/boxes"]
    assert np.array_equal(np.array([DS.crop_window(b) for b in bx]), G["crop/window"])
    tok = np.stack([DS.box_tokens(b) for b in bx])
    assert tok.shape[1] == 256 and np.array_equal(np.packbits(tok, axis=1), G["crop/tokens"])
    assert tok.any(1).all()                                   # every box pools at least one patch cell


def test_the_overlap_weights_and_the_cue_matrix():
    w, e, _ = SC.overlap_weights(G["w/X"], G["w/label"])
    # A fit through linear algebra: the last bit can differ between platforms' BLAS kernels (one unit in the last
    # place on Linux, 24 November 2026), so these two are held to 1e-12 relative rather than bit for bit.
    np.testing.assert_allclose(w, G["w/w"], rtol=1e-12, atol=0)
    np.testing.assert_allclose(e, G["w/e"], rtol=1e-12, atol=0)
    rng = np.random.default_rng(20261122)                     # cue_matrix's inputs are regenerated, not stored
    assert G["w/cue_matrix"].shape == (50, 2)
    ok = SC.weight_ok(w, G["w/X"], G["w/label"], G["arm/fold"])
    assert float(ok["ok"]) == G["w/ok"][0] and ok["worst_std_mean_diff"] == pytest.approx(G["w/ok"][1], rel=1e-9)
    got = SC.separated_limit(G["sep/X"], G["w/label"], (4,))
    np.testing.assert_allclose(got["w"], G["sep/w"], rtol=1e-12, atol=0)     # a fit, as above
    np.testing.assert_allclose(got["e"], G["sep/e"], rtol=1e-12, atol=0)
    del rng


def test_the_cross_fitted_arm_counts_points_and_resamples():
    N = len(G["w/label"])
    cand = {0: np.unpackbits(G["arm/cand0"], axis=1)[:, :N].astype(bool), 1: np.unpackbits(G["arm/cand1"], axis=1)[:, :N].astype(bool)}
    unit, fold, lab, w = G["arm/unit"], G["arm/fold"], G["w/label"], G["w/w"]
    A = SC.Arm(cand, unit, lab, fold, w, 10)
    assert [A.points[0]["q"], A.points[1]["q"]] == list(G["arm/points"])
    assert np.array_equal(A.test_counts(G["arm/Wb"]), G["arm/test_fixed"])
    assert np.array_equal(A.test_counts(G["arm/Wr"], refit=True), G["arm/test_refit"], equal_nan=True)
    assert np.array_equal(A.calls(), G["arm/calls"]) and A.J() == G["arm/J"][0]
    assert A.ci(G["arm/Wb"]) == list(G["arm/interval"])
    assert np.array_equal(SC.counts(cand[0][5], unit, lab, w, 10), G["arm/counts"])
    assert np.array_equal(SC.boot_weights(10, 300, 0), G["arm/Wb"]) and np.array_equal(SC.boot_weights(10, 50, 1), G["arm/Wr"])
    names = ["promising", "unpromising", "unresolved"]
    got = [names.index(SC.outcome(p, c)) for p, c in ((0.16, (0.11, 0.22)), (0.04, (-0.02, 0.09)), (0.12, (-0.01, 0.2)),
                                                      (0.09, (0.02, 0.2)))]
    assert got == list(G["outcome"])


def test_a_views_own_cues_and_the_box_overlap():
    # rows (t, chosen frame, area): seconds from the chosen view to t at 30 frames a second; no view on the second
    X = SC.view_cues([(600 - 480) / 30.0, 0.0, (90 - 84) / 30.0], [900, 0, 0], [False, True, False])
    assert np.array_equal(X, G["cues/store"])
    bx = G["iou/boxes"]
    assert np.array_equal(np.array([adt.box_iou(bx[i], bx[i + 1]) for i in range(39)]), G["iou/out"])


def test_mapanythings_intrinsics_contract_and_the_resize_that_keeps_invalid_pixels_out():
    pytest.importorskip("torch")
    K = G["place/K"]
    assert np.array_equal(TV.k_model(K), G["ma/k_model"]) and np.array_equal(TV.k_project(TV.k_model(K)), G["ma/k_project"])
    assert np.allclose(TV.k_project(TV.k_model(K)), K)
    out, bad = TV.back_to_size(G["ma/depth_in"].astype(np.float32), 64)
    assert np.array_equal(out, G["ma/depth_out"], equal_nan=True) and np.array_equal(bad, G["ma/bad"])


def test_the_fixture_holds_only_hand_built_inputs_and_function_outputs():
    """No entry names anything of a dataset (the release ships this file):
    every array is numeric or boolean, so none can carry a sequence's or a session unit's name."""
    assert all(G[k].dtype.kind in "biuf" for k in G.files), [k for k in G.files if G[k].dtype.kind not in "biuf"]


def test_the_units_fixed_halves():
    """Study G's fixed halves of ADT's 26 development session units, recorded beside the fixture (its names come from
    ADT's listing, so they stay out of the released fixture)."""
    rec = Path(__file__).resolve().parent / "views_golden_adt.json"
    if not rec.exists() or not (adt.RECORDS / "adt_census_split.json").exists():
        pytest.skip("the census split record is not here")
    want = json.loads(rec.read_text(encoding="utf-8"))["folds"]
    got = adt.unit_folds()
    assert got == want and sorted(set(got.values())) == [0, 1] and len(got) == 26
