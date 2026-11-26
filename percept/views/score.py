"""The hidden-or-gone instrument (docs/memory-of-views.md, section 2): how a caller that answers "gone" or "not gone"
about a remembered thing is scored. It imports nothing else of `percept.views` and nothing of the project: numpy
alone, so that it can be released by itself and can score any caller's answers, the memory of views' or another
method's.

**The score.** Each row is one question about one thing at one moment, labelled *removed* (0: the thing was taken
away) or *covered* (1: it is still at its place and something hides it). Hidden-or-gone **J** is the share of
removed rows called gone less the share of covered rows called gone: 1 perfect, 0 a caller that ignores its input,
-1 exactly backwards. With row weights it is the weighted shares' difference.

**Cue balance.** Rows built from a dataset's own events carry cues that separate the labels without looking at the
revisit (on Aria Digital Twin: the time from the stored sighting to the test frame, and the thing's size).
`overlap_weights` fits the propensity of *removed* from such cues by one unpenalised logistic regression and
weights a removed row by 1 - e and a covered row by e (Li, Morgan and Zaslavsky, 2018): at the fit's solution the
weighted means of every cue are equal between the labels, so a caller linear in the cues reads about 0.
`separated_limit` is the same fit's limit when an indicator column's rows all hold one label; `weight_ok` says
whether a weighting is usable.

**Operating points, cross-fitted.** A caller with a tunable operating point (here the depth rule's margin and
threshold, `grid_candidates`) is read by `Arm`: the session units are in two fixed halves; the point maximising
weighted J on one half's rows (the first best within `TIE`) is read on the other half's rows, and the two test
halves are pooled. Evidence may differ by half (a constant fitted on one half applied to the other), so candidates
are given per fitting half. A caller with fixed calls is read by `J_calls`.

**Uncertainty.** Session units are resampled with replacement (`boot_weights`); intervals are the 2.5th and 97.5th
percentiles with the operating points fixed (`J_ci`, `diff`), and again with the points refitted inside each
resample (`refit=True`). `outcome` is the studies' three-way rule on a paired difference.

Ported from the study scripts that made the recorded readings (experiments/cue_balance.py, study_j_join.py,
study_j_read_w2.py, study_j2.py, study_w.py, revisit_geometry.py: `outcome`); tests/test_views_ported.py holds each
function to the one it came from, and tests/test_views_score.py to known answers.
"""
from __future__ import annotations

import numpy as np

REMOVED, COVERED = 0, 1
LABELS = {"removed": REMOVED, "covered": COVERED}
THRESHOLDS = (0.02, 0.05, 0.10, 0.15, 0.25, 0.35, 0.50)   # the free share at or above which a row is called gone
TIE = 1e-12
B, B_REFIT = 10_000, 400         # unit resamples: operating points fixed (seed 0), refitted (seed 1)
MARGIN = 0.10                    # the useful gain in J the studies judge a paired difference against
GAP_EPS = 0.01                   # seconds added before a time cue's logarithm


# -- counts and J --------------------------------------------------------------------------------------------------

def counts(called, unit, label, w, U: int) -> np.ndarray:
    """(U, 4) per session unit: weighted removed called gone, removed, covered called gone, covered."""
    called = np.asarray(called, bool)
    rem = np.asarray(label) == REMOVED
    cov = np.asarray(label) == COVERED
    out = np.zeros((U, 4))
    for k, m in enumerate((rem & called, rem, cov & called, cov)):
        out[:, k] = np.bincount(np.asarray(unit)[m], weights=np.asarray(w, float)[m], minlength=U)
    return out


def J_from(c) -> np.ndarray:
    """J from pooled counts (..., 4)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return c[..., 0] / c[..., 1] - c[..., 2] / c[..., 3]


def boot_weights(U: int, B: int = B, seed: int = 0) -> np.ndarray:
    """(B, U): how many times each of U session units is drawn in each of B resamples with replacement."""
    idx = np.random.default_rng(seed).integers(0, U, size=(B, U))
    W = np.zeros((B, U))
    for r in range(B):
        W[r] = np.bincount(idx[r], minlength=U)
    return W


def interval(x) -> list:
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


def shares_called(called, label, w) -> dict:
    """The weighted share of each label's rows called gone."""
    called, label, w = np.asarray(called, bool), np.asarray(label), np.asarray(w, float)
    return {n: float((w * called)[label == v].sum() / max(w[label == v].sum(), 1e-12)) for n, v in LABELS.items()}


def J_calls(called, unit, label, w, U: int | None = None, W: np.ndarray | None = None) -> dict:
    """A caller's own fixed calls: J, the shares called gone and, with unit resamples W, J's 95% interval."""
    U = int(U if U is not None else np.max(unit) + 1)
    c = counts(called, unit, label, w, U)
    out = {"J": float(J_from(c.sum(0)))} | {f"{k}_called_gone": v for k, v in shares_called(called, label, w).items()}
    if W is not None:
        out["ci"] = interval(J_from(W @ c))
    return out


def score_answers(answers, truth: dict, W: np.ndarray | None = None) -> dict:
    """Score a caller's answers as supplied. `answers` is a sequence of (query id, gone); `truth` maps each query
    id to {"label": 0 removed or 1 covered, "unit": its session unit's index, "weight": its row weight}. Every
    query of `truth` must be answered exactly once and no other: a missing, duplicate or unknown id is refused, so a
    caller cannot drop the queries it finds hard. The calls are never changed or refitted here."""
    ids = [str(k) for k, _ in answers]
    if len(set(ids)) != len(ids):
        raise ValueError("an answer is given twice for one query")
    if set(ids) != {str(k) for k in truth}:
        missing, extra = {str(k) for k in truth} - set(ids), set(ids) - {str(k) for k in truth}
        raise ValueError(f"{len(missing)} queries unanswered, {len(extra)} answers to unknown queries")
    tr = {str(k): v for k, v in truth.items()}
    called = np.array([bool(g) for _, g in answers])
    label = np.array([int(tr[k]["label"]) for k in ids])
    unit = np.array([int(tr[k]["unit"]) for k in ids])
    w = np.array([float(tr[k]["weight"]) for k in ids])
    if not set(label.tolist()) <= {REMOVED, COVERED} or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("labels are 0 (removed) or 1 (covered) and weights finite and not negative")
    if w[label == REMOVED].sum() <= 0 or w[label == COVERED].sum() <= 0:
        raise ValueError("J needs weight on both labels")
    return J_calls(called, unit, label, w, None, W) | {"rows": len(ids), "what": "the caller's own calls, as supplied"}


# -- cross-fitted operating points ---------------------------------------------------------------------------------

class Arm:
    """Cross-fitted operating points chosen on weighted J. `cand[f]` is a (Q, n) boolean array: row i called gone
    at candidate point q, in the evidence of fitting half f; the point is fitted on half f's rows (fold == f) and
    read on the others."""

    def __init__(self, cand: dict, unit, label, fold, w, U: int | None = None):
        self.U = int(U if U is not None else np.max(unit) + 1)
        unit, label, fold, w = map(np.asarray, (unit, label, fold, w))
        self.grid, self.points, self.cand = {}, {}, cand
        self.fold, self.label, self.w = fold, label, np.asarray(w, float)
        for f in (0, 1):
            C = np.asarray(cand[f], bool)
            tr, te = fold == f, fold != f
            self.grid[f] = {"train": np.stack([counts(c & tr, unit, label, w * tr, self.U) for c in C]),
                            "test": np.stack([counts(c & te, unit, label, w * te, self.U) for c in C])}
            Jtr = J_from(self.grid[f]["train"].sum(1))
            Jtr = np.where(np.isfinite(Jtr), Jtr, -np.inf)
            q = int(np.flatnonzero(Jtr >= Jtr.max() - TIE)[0])
            self.points[f] = {"q": q, "train_J": float(Jtr[q])}

    def test_counts(self, W: np.ndarray, refit: bool = False) -> np.ndarray:
        """(B, 4) pooled weighted test counts for resample weights W (B, U)."""
        tot = 0
        for f in (0, 1):
            if refit:
                Jtr = J_from(np.einsum("bu,quk->bqk", W, self.grid[f]["train"]))
                Jtr = np.where(np.isfinite(Jtr), Jtr, -np.inf)
                q = np.argmax(Jtr >= Jtr.max(1, keepdims=True) - TIE, axis=1)
                te = np.einsum("bu,buk->bk", W, self.grid[f]["test"][q])
                te[~np.isfinite(Jtr).any(1)] = np.nan          # the resample's training half lacks a label
            else:
                te = W @ self.grid[f]["test"][self.points[f]["q"]]
            tot = tot + te
        return tot

    def calls(self) -> np.ndarray:
        """Each row's call at the point fitted on the other half."""
        out = np.zeros(len(self.fold), bool)
        for f in (0, 1):
            m = self.fold != f
            out[m] = np.asarray(self.cand[f][self.points[f]["q"]], bool)[m]
        return out

    def J(self) -> float:
        return float(J_from(self.test_counts(np.ones((1, self.U))))[0])

    def ci(self, W: np.ndarray, refit: bool = False) -> list:
        return interval(J_from(self.test_counts(W, refit=refit)))

    def called(self) -> dict:
        return shares_called(self.calls(), self.label, self.w)


def grid_candidates(u_ab, has_foot, thresholds=THRESHOLDS) -> np.ndarray:
    """The depth rule's candidate calls from its evidence: `u_ab` (n, K) is each row's free share at each of K
    margins, `has_foot` whether the remembered place has a footprint in the current view. Returns (K x T, n): the
    row is called gone at (margin k, threshold t) when it has a footprint and its share at k reaches t; candidates
    run margin-major, as the studies' grid does."""
    u = np.asarray(u_ab, float)
    has = np.asarray(has_foot) > 0
    rows = []
    for k in range(u.shape[1]):
        for thr in thresholds:
            rows.append(has & np.isfinite(u[:, k]) & (u[:, k] >= thr))
    return np.stack(rows)


def grid_arm(u_ab: dict, has_foot: dict, unit, label, fold, w, U: int | None = None, thresholds=THRESHOLDS) -> Arm:
    """The depth rule read with its operating point cross-fitted: `u_ab[f]` and `has_foot[f]` are every row's
    evidence under fitting half f's constants."""
    return Arm({f: grid_candidates(u_ab[f], has_foot[f], thresholds) for f in (0, 1)}, unit, label, fold, w, U)


def operating_point(arm: Arm, f: int, thresholds=THRESHOLDS) -> dict:
    """Half f's fitted point as the rule reads it: the margin's index and the threshold."""
    q = arm.points[f]["q"]
    return {"margin_index": int(q // len(thresholds)), "threshold": float(thresholds[q % len(thresholds)]),
            "q": int(q), "train_J": arm.points[f]["train_J"]}


# -- paired differences and the outcome rule -----------------------------------------------------------------------

def outcome(pt: float, ci, margin: float = MARGIN) -> str:
    lo, hi = ci
    if pt >= margin and lo > 0:
        return "promising"
    if hi < margin:
        return "unpromising"
    return "unresolved"


def diff(x: Arm, y: Arm, W: np.ndarray, Wr: np.ndarray) -> dict:
    """J(x) - J(y), paired over the same unit resamples: the interval with the points fixed (W) and refitted
    (Wr), the class, and unresolved when the refitted interval puts it in another class."""
    d = J_from(x.test_counts(W)) - J_from(y.test_counts(W))
    dr = J_from(x.test_counts(Wr, refit=True)) - J_from(y.test_counts(Wr, refit=True))
    o = {"diff": x.J() - y.J(), "ci": interval(d), "se": float(np.nanstd(d)), "ci_refit": interval(dr)}
    o["outcome_nominal"] = outcome(o["diff"], o["ci"])
    o["outcome"] = o["outcome_nominal"] if outcome(o["diff"], o["ci_refit"]) == o["outcome_nominal"] else "unresolved"
    return o


def diff_of_diffs(x0: Arm, x1: Arm, y0: Arm, y1: Arm, W: np.ndarray, Wr: np.ndarray) -> dict:
    """(J(x0) - J(x1)) - (J(y0) - J(y1)) over the same unit resamples."""
    def f(Wm, refit):
        j = [J_from(a.test_counts(Wm, refit=refit)) for a in (x0, x1, y0, y1)]
        return (j[0] - j[1]) - (j[2] - j[3])
    d, dr = f(W, False), f(Wr, True)
    return {"diff": (x0.J() - x1.J()) - (y0.J() - y1.J()), "ci": interval(d), "se": float(np.nanstd(d)),
            "ci_refit": interval(dr)}


# -- cue balance ---------------------------------------------------------------------------------------------------

def cue_matrix(gap_s, area_px) -> np.ndarray:
    """The two construction cues: log(|time gap| in seconds + 0.01) and log(max(area in pixels, 1))."""
    gap_s = np.asarray(gap_s, float)
    area_px = np.asarray(area_px, float)
    return np.stack([np.log(np.abs(gap_s) + GAP_EPS), np.log(np.maximum(area_px, 1.0))], 1)


def view_cues(gap_s, area_px, no_view) -> np.ndarray:
    """A retrieval's own cues per row: log(time from the chosen view to the test frame + 0.01), log(max(the lifted
    mask's area, 1)), both 0 on a row with no view, and the no-view indicator."""
    no_view = np.asarray(no_view, bool)
    X = np.zeros((len(no_view), 3))
    X[:, 2] = no_view
    g, a = np.asarray(gap_s, float), np.asarray(area_px, float)
    X[~no_view, 0] = np.log(g[~no_view] + GAP_EPS)
    X[~no_view, 1] = np.log(np.maximum(a[~no_view], 1.0))
    return X


def _newton_logistic(Z, y, it: int = 100) -> np.ndarray:
    """Unpenalised logistic regression by Newton's method on [1, Z]; coefficients."""
    A = np.c_[np.ones(len(Z)), Z]
    beta = np.zeros(A.shape[1])
    for _ in range(it):
        p = 1.0 / (1.0 + np.exp(-(A @ beta)))
        g = A.T @ (y - p)
        H = (A * (p * (1 - p))[:, None]).T @ A
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.max(np.abs(g)) < 1e-11 and np.max(np.abs(step)) < 1e-12:
            break
    return beta


def overlap_weights(X, label) -> tuple:
    """(w, e, coef): overlap weights for rows labelled removed (0) or covered (1), 0 elsewhere; e is the
    propensity of removed, fitted on those rows on the standardised cues. Raises numpy.linalg.LinAlgError when the
    fit has no maximum (a cue separates the labels)."""
    X = np.asarray(X, float)
    label = np.asarray(label)
    rc = np.isin(label, (REMOVED, COVERED)) & np.all(np.isfinite(X), 1)
    mu, sd = X[rc].mean(0), X[rc].std(0)
    sd = np.where(sd > 0, sd, 1.0)
    beta = _newton_logistic((X[rc] - mu) / sd, (label[rc] == REMOVED).astype(float))
    e = np.full(len(label), np.nan)
    e[rc] = 1.0 / (1.0 + np.exp(-(np.c_[np.ones(rc.sum()), (X[rc] - mu) / sd] @ beta)))
    w = np.zeros(len(label))
    w[rc & (label == REMOVED)] = 1.0 - e[rc & (label == REMOVED)]
    w[rc & (label == COVERED)] = e[rc & (label == COVERED)]
    coef = {"intercept": float(beta[0]), "w": beta[1:].tolist(), "mean": mu.tolist(), "scale": sd.tolist()}
    return w, e, coef


def separated_limit(X, label, indicator_cols) -> dict | None:
    """The overlap weights at the limit of a separated fit: the rows of any indicator column (value 1) whose rows
    all hold one label weigh 0, their propensity at that label's bound, and the weights are fitted on the other
    rows over their non-constant columns; repeated until no indicator separates the rows left. None when no
    indicator separates."""
    X, label = np.asarray(X, float), np.asarray(label)
    sep = np.zeros(len(label), bool)
    more = True
    while more:
        more = False
        for c in indicator_cols:
            on = (X[:, c] == 1) & ~sep
            if on.any() and len(set(label[on].tolist())) == 1:
                sep |= on
                more = True
    if not sep.any():
        return None
    keep = X[~sep].std(0) > 0
    wv, ev, coef = overlap_weights(X[~sep][:, keep], label[~sep])
    w, e = np.zeros(len(label)), np.empty(len(label))
    w[~sep], e[~sep] = wv, ev
    e[sep] = np.where(label[sep] == REMOVED, 1.0, 0.0)
    return {"w": w, "e": e, "coef": coef | {"separated_rows": int(sep.sum())}}


def second_weighting(X, label, indicator_cols) -> dict:
    """The studies' second weighting on cue matrix X: the overlap weights on its non-constant columns as declared;
    where that fit is not finite, its limit with the separating indicator's rows set aside. `rule` says which."""
    X, label = np.asarray(X, float), np.asarray(label)
    keep = X.std(0) > 0
    try:
        w, e, coef = overlap_weights(X[:, keep], label)
        if np.isfinite(w).all():
            return {"w": w, "e": e, "coef": coef, "rule": "as declared"}
    except np.linalg.LinAlgError:
        pass
    try:
        got = separated_limit(X, label, indicator_cols)
    except np.linalg.LinAlgError:
        got = None
    if got is None:
        return {"w": np.full(len(label), np.nan), "e": np.full(len(label), np.nan), "coef": {},
                "rule": "unavailable: the fit has no maximum"}
    return got | {"rule": "limit of the separated fit"}


def weight_ok(w, X, label, fold) -> dict:
    """Whether a weighting is usable: finite; a positive weighted total for each label in each fitting half; and
    every column it was fitted on balanced between the labels to 1e-6 of the column's spread among the weighted
    rows (a balance test, not a separate proof that the solver converged)."""
    w, X, label, fold = np.asarray(w, float), np.asarray(X, float), np.asarray(label), np.asarray(fold)
    if not np.isfinite(w).all():
        return {"ok": False, "why": "weights not finite"}
    tot = {f"half{h}_{name}": float(w[(fold == h) & (label == v)].sum()) for h in (0, 1)
           for name, v in LABELS.items()}
    if min(tot.values()) <= 0:
        return {"ok": False, "why": "a label without weight in a half", "totals": tot}
    on, worst = w > 0, 0.0
    for j in range(X.shape[1]):
        x = X[on, j]
        if x.std() == 0:
            continue
        a, b = (label == REMOVED) & on, (label == COVERED) & on
        worst = max(worst, abs(np.average(X[a, j], weights=w[a]) - np.average(X[b, j], weights=w[b])) / x.std())
    return {"ok": bool(worst <= 1e-6), "why": None if worst <= 1e-6 else "columns not balanced",
            "worst_std_mean_diff": float(worst), "totals": tot}


def kish(w) -> float:
    """Kish's effective number of rows of a weighting."""
    w = np.asarray(w, float)
    return float(w.sum() ** 2 / max((w ** 2).sum(), 1e-300))


# -- a whole reading -----------------------------------------------------------------------------------------------

def read(arms: dict, pairs: dict, W: np.ndarray, Wr: np.ndarray) -> dict:
    """Every arm's J with its interval and the shares it calls gone, and the paired differences `pairs`:
    {name: (x, y)} for J(x) - J(y), or {name: ((x0, x1), (y0, y1))} for a difference of differences."""
    r = {"J": {n: {"J": a.J(), "ci": a.ci(W)} for n, a in arms.items()},
         "called": {n: a.called() for n, a in arms.items()}}
    for k, (x, y) in pairs.items():
        r[k] = diff_of_diffs(arms[x[0]], arms[x[1]], arms[y[0]], arms[y[1]], W, Wr) if isinstance(x, tuple) \
            else diff(arms[x], arms[y], W, Wr)
    return r
