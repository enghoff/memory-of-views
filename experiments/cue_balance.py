"""The shared cue-balance rule for readings on study G's ADT development rows (docs/study-v-vlm-revisit.md,
section 3; adopted by study J). Two cues from how route 8 built the rows separate removed from covered
without looking at the revisit at all: the time from the stored frame L to the test frame t (a covered
row's test frames lie in a short unseen stretch just after L) and the pixel area of the thing's lifting
mask at L (only small things get hidden whole). Cross-fitted over study G's two halves, a logistic caller
on the two reads hidden-or-gone J 0.683 [0.645, 0.722] (95%, over the 26 session units) on the 3,754
removed and covered rows -- against 0.454 for one view's depth and 0.750 for G2's pose-conditioned pair,
which does not ride on them.

**The rule.** For each removed or covered row of study G's manifest (`revisit_geometry_rows.json`):
the cues x = (log(|t - L| / 30 s + 0.01), log(max(mask area at L in pixels, 1))); the propensity
e = P(removed | x) from one unpenalised logistic regression (Newton's method to convergence) on all
3,754 rows; the **overlap weight** (Li, Morgan and Zaslavsky, 2018) is 1 - e for a removed row and e
for a covered row, 0 for every other row. At the regression's solution the weighted means of both cues
(and the weighted label totals) are equal between removed and covered, so a caller linear in these
cues gains nothing from them. Equal means are not equal distributions: a flexible caller can keep
some residual, which the design's calibration measures. The weights are fixed per row (keyed by sequence, row index,
L and t, committed in `cue_balance_weights.json`), shared by every arm of every study that adopts
them, and held fixed when the 26 session units are resampled.

**Weighted ("balanced") J** is the weighted share of removed rows called gone less the weighted share
of covered rows called gone: 1 perfect, 0 a caller ignoring its input, -1 exactly backwards; a caller
linear in the two cues reads about 0, a flexible one on them little (+0.026 in the calibration), and
other cues of the rows' construction remain (the design's section 3). With all weights 1 it is study
G's all-rows J.

**Operating points.** `Arm` takes each half's candidate calls (one boolean row per candidate operating
point, computed in that half's features where an arm has two feature sets, as study G's), fits the
point maximising the weighted J of the training half (the first best within `TIE`), and reads the other
half; `test_counts(W, refit)` gives pooled weighted test counts for unit-resample weights W, with the
points refitted inside each resample when `refit`. `ThresholdArm` is the same for a score called gone
at or above a threshold (candidates: every distinct training-half score and the two constant calls); `grid_arm`
for study G's DRt grid (9 margins by 7 thresholds) on its feature tables. `study_g_calls` reproduces a
study G `Arm`'s own cross-fitted calls (points fitted on all-rows J), for reading weighted J at them;
`caller_scores` gives a fitted caller's per-half scores for `ThresholdArm`.

    python experiments/cue_balance.py build <frames_dir>     # cue_balance_weights.json from route 8's frames
    python experiments/cue_balance.py show                   # the committed rule's summary
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

WEIGHTS = ROOT / "experiments" / "cue_balance_weights.json"
MANIFEST = ROOT / "experiments" / "revisit_geometry_rows.json"
LABEL = {"removed": 0, "covered": 1}
FPS = 30.0                       # ADT's ground-truth frame numbers, 30 a second
GAP_EPS = 0.01                   # seconds added before the logarithm
TIE = 1e-12
B, SEED = 10_000, 0              # support_real's resamples (study G's intervals)


# -- the cues and the weights ------------------------------------------------------------------------------

def cue_matrix(gap_s, area_px) -> np.ndarray:
    gap_s = np.asarray(gap_s, float)
    area_px = np.asarray(area_px, float)
    return np.stack([np.log(np.abs(gap_s) + GAP_EPS), np.log(np.maximum(area_px, 1.0))], 1)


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
    """(w, e, coef): overlap weights for rows labelled removed (0) or covered (1), 0 elsewhere; the
    propensity of removed, fitted on those rows on the standardised cues."""
    X = np.asarray(X, float)
    label = np.asarray(label)
    rc = np.isin(label, (0, 1)) & np.all(np.isfinite(X), 1)
    mu, sd = X[rc].mean(0), X[rc].std(0)
    sd = np.where(sd > 0, sd, 1.0)
    beta = _newton_logistic((X[rc] - mu) / sd, (label[rc] == 0).astype(float))
    e = np.full(len(label), np.nan)
    e[rc] = 1.0 / (1.0 + np.exp(-(np.c_[np.ones(rc.sum()), (X[rc] - mu) / sd] @ beta)))
    w = np.zeros(len(label))
    w[rc & (label == 0)] = 1.0 - e[rc & (label == 0)]
    w[rc & (label == 1)] = e[rc & (label == 1)]
    coef = {"intercept": float(beta[0]), "w": beta[1:].tolist(), "mean": mu.tolist(), "scale": sd.tolist(),
            "cues": ["log(|t-L|/30 s + 0.01)", "log(max(mask area at L, 1 px))"]}
    return w, e, coef


def digest(rec: dict) -> str:
    body = {k: rec[k] for k in ("key", "label", "gap_s", "area_px", "w")}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def load(path: Path = WEIGHTS) -> dict:
    rec = json.loads(Path(path).read_text())
    rec["key"] = [tuple(k) for k in rec["key"]]
    if digest(rec) != rec["digest"]:
        raise SystemExit(f"{path}: its digest does not match its contents")
    return rec


def _index(rec: dict) -> dict:
    return {tuple(k): i for i, k in enumerate(rec["key"])}


def weights_for(meta: list, rec: dict | None = None) -> np.ndarray:
    """The overlap weight of each row of a table's metadata (study G's `Table.meta`), 0 for rows that are
    neither removed nor covered; refused if a removed or covered row has no weight."""
    rec = rec or load()
    ix = _index(rec)
    w = np.zeros(len(meta))
    for n, m in enumerate(meta):
        if m["label"] not in LABEL:
            continue
        k = (m["seq"], int(m["row"]), int(m["L"]), int(m["t"]))
        if k not in ix:
            raise SystemExit(f"no cue-balance weight for row {k}")
        i = ix[k]
        if rec["label"][i] != m["label"]:
            raise SystemExit(f"row {k}: label {m['label']} here, {rec['label'][i]} in the weights")
        w[n] = rec["w"][i]
    return w


def cues_for(meta: list, rec: dict | None = None) -> tuple:
    """(gap_s, area_px) per row, NaN for rows that are neither removed nor covered."""
    rec = rec or load()
    ix = _index(rec)
    gap = np.full(len(meta), np.nan)
    area = np.full(len(meta), np.nan)
    for n, m in enumerate(meta):
        k = (m["seq"], int(m["row"]), int(m["L"]), int(m["t"]))
        if m["label"] in LABEL and k in ix:
            gap[n], area[n] = rec["gap_s"][ix[k]], rec["area_px"][ix[k]]
    return gap, area


# -- weighted counts and J ----------------------------------------------------------------------------------

def counts(called, unit, label, w, U: int) -> np.ndarray:
    """(U, 4) per session unit: weighted removed called, removed, covered called, covered."""
    called = np.asarray(called, bool)
    rem = np.asarray(label) == 0
    cov = np.asarray(label) == 1
    out = np.zeros((U, 4))
    for k, m in enumerate((rem & called, rem, cov & called, cov)):
        out[:, k] = np.bincount(np.asarray(unit)[m], weights=np.asarray(w, float)[m], minlength=U)
    return out


def J_from(c) -> np.ndarray:
    """J from pooled counts (..., 4)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return c[..., 0] / c[..., 1] - c[..., 2] / c[..., 3]


def J_of(cnt) -> float:
    return float(J_from(np.asarray(cnt).sum(0)))


def J_boot(cnt, W) -> np.ndarray:
    return J_from(W @ cnt)


def boot_W(U: int, B: int = B, seed: int = SEED) -> np.ndarray:
    """Unit-resample weights, support_real.boot_W's draws for the default B and seed."""
    idx = np.random.default_rng(seed).integers(0, U, size=(B, U))
    W = np.zeros((B, U))
    for r in range(B):
        W[r] = np.bincount(idx[r], minlength=U)
    return W


def interval(x) -> list:
    lo, hi = np.nanpercentile(x, [2.5, 97.5])
    return [float(lo), float(hi)]


# -- cross-fitted operating points ------------------------------------------------------------------------

class Arm:
    """Cross-fitted operating points chosen on weighted J. `cand[f]` is a (Q, n) boolean array: row i
    called gone at candidate point q, in the features half f's points are fitted and read in; the point
    is fitted on half f's rows (fold == f) and read on the others."""

    def __init__(self, cand: dict, unit, label, fold, w, U: int | None = None):
        self.U = int(U if U is not None else np.max(unit) + 1)
        unit, label, fold, w = map(np.asarray, (unit, label, fold, w))
        self.grid, self.points, self.cand = {}, {}, cand
        self.fold = fold
        for f in (0, 1):
            C = np.asarray(cand[f], bool)
            tr, te = fold == f, fold != f
            self.grid[f] = {"train": np.stack([counts(c & tr, unit, label, w * tr, self.U) for c in C]),
                            "test": np.stack([counts(c & te, unit, label, w * te, self.U) for c in C])}
            Jtr = J_from(self.grid[f]["train"].sum(1))
            Jtr = np.where(np.isfinite(Jtr), Jtr, -np.inf)
            q = int(np.flatnonzero(Jtr >= Jtr.max() - TIE)[0])
            self.points[f] = {"q": q, "train_J": float(Jtr[q])}

    def _valid(self, f: int, W: np.ndarray):
        """(B, Q) candidates a resample may choose from, or None for all (a fixed grid)."""
        return None

    def test_counts(self, W: np.ndarray, refit: bool = False) -> np.ndarray:
        """(B, 4) pooled weighted test counts for resample weights W (B, U)."""
        tot = 0
        for f in (0, 1):
            if refit:
                Jtr = J_from(np.einsum("bu,quk->bqk", W, self.grid[f]["train"]))
                valid = self._valid(f, W)
                ok = np.isfinite(Jtr) if valid is None else np.isfinite(Jtr) & valid
                Jtr = np.where(ok, Jtr, -np.inf)
                q = np.argmax(Jtr >= Jtr.max(1, keepdims=True) - TIE, axis=1)
                te = np.einsum("bu,buk->bk", W, self.grid[f]["test"][q])
                te[~np.isfinite(Jtr).any(1)] = np.nan          # the resample's training half lacks a class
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


def threshold_counts(s, unit, label, w, sel, th, U: int) -> np.ndarray:
    """(Q, U, 4) weighted counts of the removed and covered rows in `sel`, called gone where s >= th[q]
    (NaN never), for each threshold, by cumulative sums over the scores in descending order."""
    s = np.asarray(s, float)
    label, unit, w = np.asarray(label), np.asarray(unit), np.asarray(w, float)
    m = np.asarray(sel, bool) & np.isin(label, (0, 1))
    out = np.zeros((len(th), U, 4))
    lab, un, ww, sc = label[m], unit[m], w[m], s[m]
    out[:, :, 1] = np.bincount(un[lab == 0], weights=ww[lab == 0], minlength=U)
    out[:, :, 3] = np.bincount(un[lab == 1], weights=ww[lab == 1], minlength=U)
    fin = np.isfinite(sc)
    order = np.argsort(-sc[fin], kind="stable")
    sv, uv, lv, wv = sc[fin][order], un[fin][order], lab[fin][order], ww[fin][order]
    oh = np.zeros((len(sv), U, 2))
    oh[np.arange(len(sv)), uv, lv] = wv
    cum = np.concatenate([np.zeros((1, U, 2)), np.cumsum(oh, 0)])          # cum[k]: the k highest scores
    k = np.searchsorted(-sv, -np.asarray(th, float), side="right")           # how many scores are >= th
    out[:, :, 0] = cum[k][:, :, 0]
    out[:, :, 2] = cum[k][:, :, 1]
    return out


class ThresholdArm(Arm):
    """A score called gone at or above a threshold fitted per half (NaN never called). `score` is one
    array, or a dict of one array per half (a caller fitted on that half, or per-half features). The
    candidates are every distinct finite score of the training half's removed and covered rows, plus
    the two constant calls (always gone: -inf; never gone: +inf). Refitted inside a unit resample, the
    candidates are those of the resample's own training rows (units drawn at least once) and the two
    constant calls, as a literal resample of the rows would make them."""

    def __init__(self, score, unit, label, fold, w, U: int | None = None):
        unit, label, fold, w = map(np.asarray, (unit, label, fold, w))
        self.U = int(U if U is not None else np.max(unit) + 1)
        self.fold = fold
        self.grid, self.points, self.thresholds, self.score, self.inc = {}, {}, {}, {}, {}
        for f in (0, 1):
            s = np.asarray(score[f] if isinstance(score, dict) else score, float)
            tr, te = fold == f, fold != f
            m = tr & np.isin(label, (0, 1)) & np.isfinite(s) & (w > 0)
            ts = s[m]
            uniq = np.unique(ts)
            th = np.concatenate([[-np.inf], uniq, [np.inf]])
            inc = np.zeros((len(th), self.U), bool)            # candidate q is a training score of unit u
            inc[np.searchsorted(uniq, ts) + 1, unit[m]] = True
            inc[0] = inc[-1] = True
            self.inc[f] = inc
            self.thresholds[f], self.score[f] = th, s
            self.grid[f] = {"train": threshold_counts(s, unit, label, w, tr, th, self.U),
                            "test": threshold_counts(s, unit, label, w, te, th, self.U)}
            Jtr = J_from(self.grid[f]["train"].sum(1))
            Jtr = np.where(np.isfinite(Jtr), Jtr, -np.inf)
            q = int(np.flatnonzero(Jtr >= Jtr.max() - TIE)[0])
            self.points[f] = {"q": q, "thr": float(th[q]), "train_J": float(Jtr[q])}

    def _valid(self, f: int, W: np.ndarray):
        return ((np.asarray(W) > 0).astype(float) @ self.inc[f].T.astype(float)) > 0

    def calls(self) -> np.ndarray:
        out = np.zeros(len(self.fold), bool)
        for f in (0, 1):
            m = self.fold != f
            s = self.score[f]
            out[m] = (np.isfinite(s) & (np.where(np.isfinite(s), s, -np.inf) >= self.points[f]["thr"]))[m]
        return out


def grid_arm(T: dict, prefix: str, w, ab_grid: int = 9) -> Arm:
    """Study G's DRt grid (margins by thresholds) for arm `prefix` of study G's feature tables T (one per
    half), its points chosen on weighted J with weights w."""
    import support_real as SR
    cand = {}
    for f in (0, 1):
        u = T[f].c[f"{prefix}/u_ab"]
        has = T[f].c[f"{prefix}/has_foot"] > 0
        rows = []
        for k in range(len(SR.AB_GRID)):
            for thr in SR.U_GRID_T:
                rows.append(has & np.isfinite(u[:, k]) & (u[:, k] >= thr))
        cand[f] = np.stack(rows)
    T0 = T[0]
    return Arm(cand, T0.unit, T0.label, T0.fold, w, len(T0.unit_names))


def study_g_calls(T: dict, A, prefix: str) -> np.ndarray:
    """The cross-fitted calls of a study G `Arm` A (its points fitted on all-rows J), as its counting reads them."""
    out = np.zeros(len(T[0].label), bool)
    for f in (0, 1):
        pt = A.points[f]
        u = T[f].c[f"{prefix}/u_ab"][:, pt["ab"]]
        has = T[f].c[f"{prefix}/has_foot"] > 0
        m = T[f].fold != f
        out[m] = (has & np.isfinite(u) & (u >= pt["thr"]))[m]
    return out


# -- a fitted caller ------------------------------------------------------------------------------------------

def fit_predict(Xtr, ytr, wtr, Xte, C: float = 1.0) -> np.ndarray:
    """Route 8's caller (standardised features, L2 penalty C) with sample weights, its classes balanced by
    weighted mass: each class's weights are scaled so that both classes carry half of the training rows'
    total weight (both masses computed before either is changed). The probability of class 1 for Xte;
    NaN for every row if the training rows lack a class."""
    from sklearn.linear_model import LogisticRegression
    Xtr, ytr, Xte = np.asarray(Xtr, float), np.asarray(ytr), np.asarray(Xte, float)
    sw = np.asarray(wtr, float)
    mass = {c: float(sw[ytr == c].sum()) for c in (0, 1)}
    if min(mass.values()) <= 0:
        return np.full(len(Xte), np.nan)
    total = mass[0] + mass[1]
    sw = np.where(ytr == 1, sw * 0.5 * total / mass[1], sw * 0.5 * total / mass[0])
    mu = np.average(Xtr, axis=0, weights=sw)                 # weighted, so that weights act as duplicated rows
    sd = np.sqrt(np.average((Xtr - mu) ** 2, axis=0, weights=sw))
    sd = np.where(sd > 1e-12, sd, 1.0)
    m = LogisticRegression(C=C, max_iter=5000, tol=1e-8).fit((Xtr - mu) / sd, ytr, sample_weight=sw)
    return m.predict_proba((Xte - mu) / sd)[:, 1]


def caller_scores(Xd: dict, label, fold, w, fit=None) -> dict:
    """Per half f: a caller fitted on half f's removed and covered rows with finite features (weights w,
    y = 1 for removed) and its predictions for every row, in the features Xd[f] (one matrix per half, as
    an arm's per-half feature tables give them). Feed the dict to `ThresholdArm`, so that each half's
    threshold is fitted on the scores of the model fitted on that same half and read on the other half
    (an assembled vector of out-of-half predictions would let the evaluation half's labels choose its
    threshold). `fit` replaces `fit_predict` (same signature)."""
    fit = fit or fit_predict
    label, fold, w = np.asarray(label), np.asarray(fold), np.asarray(w, float)
    out = {}
    for f in (0, 1):
        X = np.asarray(Xd[f], float)
        ok = np.all(np.isfinite(X), 1)
        tr = (fold == f) & np.isin(label, (0, 1)) & ok & (w > 0)
        s = np.full(len(label), np.nan)
        s[ok] = fit(X[tr], (label[tr] == 0).astype(int), w[tr], X[ok])
        out[f] = s
    return out


# -- building the weights ------------------------------------------------------------------------------------

def cmd_build(a) -> None:
    man = json.loads(MANIFEST.read_text())["sequences"]
    key, lab, gap, area = [], [], [], []
    for s in sorted(man):
        v = man[s]
        u = json.loads((Path(a.frames) / s / "units.json").read_text())["rows"]
        z = np.load(Path(a.frames) / s / "frames.npz")
        masks = {(int(f), int(uid)): b for (f, uid), b in zip(z["mask_key"], z["mask_bits"])}
        for i, L, t, label in zip(v["rows"], v["L"], v["t"], v["label"]):
            if label not in LABEL:
                continue
            r = u[i]
            if int(r["L"]) != L or int(r["t"]) != t or r["label"] != label:
                raise SystemExit(f"{s} row {i}: units.json does not match the manifest")
            b = masks.get((int(L), int(r["uid"])))
            if b is None:
                raise SystemExit(f"{s} row {i}: no mask at L")
            key.append((s, int(i), int(L), int(t)))
            lab.append(label)
            gap.append((t - L) / FPS)
            area.append(int(np.unpackbits(b).sum()))
    y = np.array([LABEL[x] for x in lab])
    w, e, coef = overlap_weights(cue_matrix(gap, area), y)
    rec = {"status": "CURRENT -- the shared cue-balance rule's overlap weights (experiments/cue_balance.py; "
                     "docs/study-v-vlm-revisit.md, section 3), one per removed or covered row of study G's manifest",
           "rule": "propensity of removed from log gap and log area at L, unpenalised logistic on all 3,754 rows; "
                   "weight 1 - e (removed), e (covered)",
           "coef": coef, "key": key, "label": lab, "gap_s": [round(x, 6) for x in gap], "area_px": area,
           "e": [round(float(x), 12) for x in e], "w": [round(float(x), 12) for x in w]}
    rec["w"] = [float(x) for x in rec["w"]]
    rec["digest"] = digest(rec)
    WEIGHTS.write_text(json.dumps(rec, separators=(",", ":")))
    show(rec)


def show(rec: dict) -> None:
    y = np.array([LABEL[x] for x in rec["label"]])
    w = np.array(rec["w"])
    X = cue_matrix(rec["gap_s"], rec["area_px"])
    ess = {n: float(w[y == c].sum() ** 2 / (w[y == c] ** 2).sum()) for n, c in LABEL.items()}
    bal = {n: [float(np.average(X[y == 0, j], weights=w[y == 0]) - np.average(X[y == 1, j], weights=w[y == 1]))]
           for j, n in enumerate(("log_gap", "log_area"))}
    print(json.dumps({"rows": len(y), "removed": int((y == 0).sum()), "covered": int((y == 1).sum()),
                      "effective_rows": ess, "weighted_mean_difference": bal, "coef": rec["coef"],
                      "digest": rec["digest"]}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("frames")
    sub.add_parser("show")
    a = ap.parse_args()
    if a.cmd == "build":
        cmd_build(a)
    else:
        show(load())


if __name__ == "__main__":
    main()
