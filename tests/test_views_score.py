"""The hidden-or-gone instrument against known answers (percept/views/score.py; docs/memory-of-views.md,
section 7): no model is run, nothing of the system is imported."""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from percept.views import score as SC

ROOT = Path(__file__).resolve().parents[1]


def rows(n=400, seed=0):
    rng = np.random.default_rng(seed)
    label = (rng.random(n) < 0.7).astype(int)
    unit = rng.integers(0, 8, n)
    return label, unit, (unit % 2).astype(int), rng


def test_the_instrument_imports_nothing_of_the_project():
    tree = ast.parse((ROOT / "percept" / "views" / "score.py").read_text(encoding="utf-8"))
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
           {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert mods <= {"__future__", "numpy"}, mods


def test_a_caller_equal_to_the_label_reads_one_a_constant_zero_a_reversed_minus_one():
    label, unit, _, _ = rows()
    w = np.ones(len(label))
    assert SC.J_calls(label == 0, unit, label, w)["J"] == 1.0
    assert SC.J_calls(np.ones(len(label), bool), unit, label, w)["J"] == 0.0
    assert SC.J_calls(np.zeros(len(label), bool), unit, label, w)["J"] == 0.0
    assert SC.J_calls(label == 1, unit, label, w)["J"] == -1.0


def test_j_is_the_weighted_shares_difference():
    label = np.array([0, 0, 1, 1, 1])
    called = np.array([1, 0, 1, 0, 0], bool)
    w = np.array([3.0, 1.0, 1.0, 1.0, 2.0])
    got = SC.J_calls(called, np.zeros(5, int), label, w)
    assert got["removed_called_gone"] == pytest.approx(0.75) and got["covered_called_gone"] == pytest.approx(0.25)
    assert got["J"] == pytest.approx(0.5)


def test_scoring_answers_keeps_the_calls_and_refuses_missing_duplicate_or_unknown_queries():
    truth = {f"q{i}": {"label": i % 2, "unit": i % 3, "weight": 1.0} for i in range(12)}
    perfect = [(k, v["label"] == 0) for k, v in truth.items()]
    assert SC.score_answers(perfect, truth)["J"] == 1.0
    assert SC.score_answers(perfect[::-1], truth)["J"] == 1.0            # the order of the answers does not matter
    assert SC.score_answers([(k, False) for k in truth], truth)["J"] == 0.0
    with pytest.raises(ValueError, match="unanswered"):
        SC.score_answers(perfect[:-1], truth)
    with pytest.raises(ValueError, match="twice"):
        SC.score_answers(perfect + perfect[:1], truth)
    with pytest.raises(ValueError, match="unknown"):
        SC.score_answers(perfect + [("other", True)], truth)
    with pytest.raises(ValueError, match="both labels"):
        SC.score_answers([(k, True) for k in list(truth)[::2]], {k: truth[k] for k in list(truth)[::2]})


def test_overlap_weights_balance_their_cues_between_the_labels():
    label, unit, fold, rng = rows(2000, 1)
    X = np.c_[rng.normal(0, 1, len(label)) + 0.9 * (label == 0), rng.normal(0, 1, len(label)) - 0.4 * (label == 0)]
    w, e, _ = SC.overlap_weights(X, label)
    for j in range(2):
        a = np.average(X[label == 0, j], weights=w[label == 0])
        b = np.average(X[label == 1, j], weights=w[label == 1])
        assert abs(a - b) < 1e-9
    assert w[label == 0].sum() == pytest.approx(w[label == 1].sum())
    assert SC.weight_ok(w, X, label, fold)["ok"]
    # a caller that is the cue itself gains nothing under the weights, and plenty without them
    called = X[:, 0] > 0.45
    assert abs(SC.J_calls(called, unit, label, w)["J"]) < 0.08 < SC.J_calls(called, unit, label, np.ones(len(w)))["J"]


def test_unusable_weights_are_refused():
    label, unit, fold, rng = rows(200, 2)
    X = rng.normal(0, 1, (len(label), 2))
    assert not SC.weight_ok(np.full(len(label), np.nan), X, label, fold)["ok"]
    w = np.ones(len(label))
    w[(fold == 0) & (label == 0)] = 0.0
    assert SC.weight_ok(w, X, label, fold)["why"] == "a label without weight in a half"
    X[:, 0] += 2.0 * (label == 0)
    assert SC.weight_ok(np.ones(len(label)), X, label, fold)["why"] == "columns not balanced"


def test_the_separated_fits_limit_sets_the_one_label_rows_aside():
    label, unit, fold, rng = rows(1500, 3)
    X = np.c_[rng.normal(0, 1, (len(label), 4)), np.zeros(len(label))]
    nv = (rng.random(len(label)) < 0.02) & (label == 1)                  # no-view rows, all covered: the fit separates
    X[nv, 2:4], X[nv, 4] = 0.0, 1.0
    got = SC.separated_limit(X, label, (4,))
    assert (got["w"][nv] == 0).all() and (got["e"][nv] == 0).all() and got["coef"]["separated_rows"] == int(nv.sum())
    assert SC.weight_ok(got["w"], X, label, fold)["ok"]
    X[np.flatnonzero(nv)[0], 4] = 0.0                                     # an indicator row less: still one label
    assert SC.separated_limit(X, label, (4,))["coef"]["separated_rows"] == int(nv.sum()) - 1
    lab2 = label.copy()
    lab2[np.flatnonzero(nv)[1]] = 0                                       # both labels among them: nothing separates
    assert SC.separated_limit(X, lab2, (4,)) is None
    got = SC.second_weighting(X, lab2, (4,))
    assert got["rule"] == "as declared" and SC.weight_ok(got["w"], X, lab2, fold)["ok"]


def test_nested_indicators_are_set_aside_together():
    label, unit, fold, rng = rows(1500, 8)
    X = np.c_[rng.normal(0, 1, (len(label), 2)), np.zeros(len(label)), np.zeros(len(label))]
    inner = np.zeros(len(label), bool)
    inner[np.flatnonzero(label == 0)[:3]] = True                          # three removed rows
    outer = inner.copy()
    outer[np.flatnonzero(label == 1)[:20]] = True                         # ... inside a set that also holds covered rows
    X[inner, 3], X[outer, 2] = 1.0, 1.0
    got = SC.separated_limit(X, label, (2, 3))
    assert got["coef"]["separated_rows"] == 23 and (got["w"][outer] == 0).all()


def evidence(label, sep: float, rng):
    """A free share that is high for removed rows: nine margins, the fifth the cleanest."""
    u = rng.random((len(label), 9)) * 0.3
    u[:, 4] = np.where(label == 0, 0.6, 0.0) * sep + rng.random(len(label)) * (1 - sep) * 0.6
    return u


def test_the_cross_fitted_grid_finds_a_clean_operating_point_and_reads_the_other_half():
    label, unit, fold, rng = rows(800, 4)
    u = evidence(label, 1.0, rng)
    has = np.ones(len(label))
    arm = SC.grid_arm({0: u, 1: u}, {0: has, 1: has}, unit, label, fold, np.ones(len(label)), 8)
    assert arm.J() == 1.0 and (arm.calls() == (label == 0)).all()
    for f in (0, 1):
        pt = SC.operating_point(arm, f)
        assert pt["margin_index"] == 4 and 0.02 <= pt["threshold"] <= 0.5
    # the program's own calls at those points score what the protocol reads
    assert SC.J_calls(arm.calls(), unit, label, np.ones(len(label)), 8)["J"] == arm.J()


def test_a_row_with_no_footprint_is_never_called_gone():
    label, unit, fold, rng = rows(300, 5)
    u = np.ones((len(label), 9))
    has = np.zeros(len(label))
    arm = SC.grid_arm({0: u, 1: u}, {0: has, 1: has}, unit, label, fold, np.ones(len(label)), 8)
    assert not arm.calls().any() and arm.J() == 0.0
    u[:, :] = np.nan
    assert not SC.grid_candidates(u, np.ones(len(label))).any()


def test_candidates_run_margin_major_in_the_studies_order():
    u = np.zeros((1, 9))
    u[0, 3] = 0.12
    c = SC.grid_candidates(u, np.ones(1))
    T = len(SC.THRESHOLDS)
    assert c.shape == (9 * T, 1)
    assert [int(q) for q in np.flatnonzero(c[:, 0])] == [3 * T + k for k in range(3)]      # 0.02, 0.05, 0.10


def test_a_difference_between_identical_arms_is_exactly_zero_and_the_outcome_rule():
    label, unit, fold, rng = rows(600, 6)
    u = evidence(label, 0.5, rng)
    has = (rng.random(len(label)) < 0.9).astype(float)
    w = rng.random(len(label)) + 0.1
    a = SC.grid_arm({0: u, 1: u}, {0: has, 1: has}, unit, label, fold, w, 8)
    b = SC.grid_arm({0: u, 1: u}, {0: has, 1: has}, unit, label, fold, w, 8)
    Wb, Wr = SC.boot_weights(8, 200, 0), SC.boot_weights(8, 40, 1)
    d = SC.diff(a, b, Wb, Wr)
    assert d["diff"] == 0.0 and d["ci"] == [0.0, 0.0] and d["ci_refit"] == [0.0, 0.0] and d["outcome"] == "unpromising"
    assert SC.diff_of_diffs(a, b, a, b, Wb, Wr)["diff"] == 0.0
    assert SC.outcome(0.16, (0.11, 0.22)) == "promising" and SC.outcome(0.12, (-0.01, 0.2)) == "unresolved"
    assert SC.outcome(0.04, (-0.02, 0.09)) == "unpromising"


def test_resamples_are_seeded_whole_units_and_the_interval_holds_the_point():
    assert (SC.boot_weights(26, 50, 0) == SC.boot_weights(26, 50, 0)).all()
    assert (SC.boot_weights(26, 50, 0).sum(1) == 26).all()
    label, unit, fold, rng = rows(4000, 7)
    called = np.where(label == 0, rng.random(len(label)) < 0.7, rng.random(len(label)) < 0.2)
    got = SC.J_calls(called, unit, label, np.ones(len(label)), 8, SC.boot_weights(8, 400, 0))
    assert got["ci"][0] < got["J"] < got["ci"][1] and got["ci"][1] - got["ci"][0] < 0.2
    # one unit, every resample the same rows: no spread
    one = SC.J_calls(called, np.zeros(len(label), int), label, np.ones(len(label)), 1, SC.boot_weights(1, 50, 0))
    assert one["ci"][0] == pytest.approx(one["J"]) and one["ci"][1] == pytest.approx(one["J"])
