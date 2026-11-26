"""Stages 8 to 10 of the release's rebuild route (docs/rebuilding-rows.md, steps 8 to 10): the
evidence the package's answer path gives with no fitted point, the calibrations fitted from that evidence, and the
calls made from it.

On built rows (a records folder of two session units, one in each fitting half), with stand-ins for the models and
the system's own answer code (`MemoryOfViews.answer`'s decision, `Watch.watch_pair`, `Routed`'s router):

- the evidence mode's records, called through `evidence.calls`, give the calls `Routed.answer` gives at every point
  tried, row for row and route for route: the evidence mode is the answer path with the calibration taken out;
- the watch's evidence holds, at each threshold of its grid, the latest sighting that threshold picks and its pair
  judgement, from one replay of the row;
- the evidence is read under the configuration's depth scale and no operating point;
- evidence that is incomplete, duplicated, missing a margin or made under other settings is refused.
"""
from __future__ import annotations

import dataclasses
import itertools
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from percept.views import adt, config as CF, evidence as EV, rule as RL, run as RUN, watch as WT   # noqa: E402
from percept.views.inputs import Camera, Frame, Help, Query, Sighting                             # noqa: E402
from percept.views.positions import SavedPositions                                                # noqa: E402
from percept.views.system import Found, MemoryOfViews                                            # noqa: E402

K = np.array([[256.0, 0, 256], [0, 256.0, 256], [0, 0, 1]])
SIZE = 512
KEPT = tuple(range(12, 1200, 12))
LIMIT = 40                       # a small replay limit, so that a built row lies beyond it
AT_PLACE, AWAY = (256.0, 256.0), (5.0, 5.0)


# -- a built records folder: two session units, one in each fitting half -------------------------------------------

def _units():
    a, b = "Built/seq1", "Built/seq2"
    split = {"sequences": {"S_a": {"unit": a, "share": "development"}, "S_b": {"unit": b, "share": "development"}}}
    return a, b, split


# (L, t, label, whether L has a sighting): n_between from 0 to beyond the limit, removed and covered in both units
# (kept frames between: 0, 1, 2, 8, 21, 29, 69 beyond the limit, none, 30, 38)
ROWS = [(12, 20, "removed", True), (12, 30, "covered", True), (12, 40, "removed", True), (24, 130, "covered", True),
        (36, 300, "removed", True), (48, 400, "covered", True), (60, 900, "removed", True), (72, 500, "covered", False),
        (84, 450, "removed", True), (96, 560, "covered", True)]


def build_records(d: Path) -> Path:
    a, b, split = _units()
    d.mkdir(parents=True, exist_ok=True)
    rows, key, label, w, gap, area = {}, [], [], [], [], []
    for seq, unit in (("S_a", a), ("S_b", b)):
        rr = []
        for i, (L, t, lab, _) in enumerate(ROWS):
            rr.append({"row": i, "uid": 100 + i, "L": L, "t": t, "label": lab, "event": f"e{i}", "box": [0, 0, 0]})
            key.append([seq, i, L, t]), label.append(lab), w.append(1.0 + 0.1 * i), gap.append((t - L) / 30)
            area.append(400.0)
        rows[seq] = {"unit": unit, "rows": rr}
    (d / "adt_census_split.json").write_text(json.dumps(split))
    (d / "study_j_rows.json").write_text(json.dumps({"status": "built for tests", "sequences": rows}))
    (d / "study_j_photos.json").write_text(json.dumps({"photos": []}))
    (d / "cue_balance_weights.json").write_text(json.dumps({"key": key, "label": label, "w": w, "gap_s": gap,
                                                            "area_px": area}))
    return d


@pytest.fixture
def built(tmp_path):
    src = adt.Source(build_records(tmp_path / "records"), tmp_path / "units", "built")
    with adt.using(src):
        yield src


# -- the stand-ins: the comparison's lookup and pass, the tracker -------------------------------------------------------

def comparison_table():
    """Per query: what the walk found and the rule's evidence there. Rows differ in margin and footprint so that
    every point of the grid gives some rows each call."""
    rng = np.random.default_rng(3)
    out = {}
    for seq in ("S_a", "S_b"):
        for i in range(len(ROWS)):
            q = f"{seq}|{i}"
            if i in (1, 3):
                out[q] = ("no candidate", None)                         # the walk found nothing (or hit its cap)
            elif i in (5, 7):
                out[q] = ("view", RL.Evidence("no footprint", False, np.full(9, np.nan)))
            else:
                u = rng.uniform(0.0, 0.6, 9)
                if i == 6:
                    u[4] = np.nan                                       # a margin with no free share read
                out[q] = ("view", RL.Evidence("ok", True, u, n_foot=50))
    return out


class StandInComparison(MemoryOfViews):
    """`MemoryOfViews.answer` as it is, its lookup and two-view pass replaced: the found view and the rule's evidence
    come from a table by query, and the depth scale each answer read is kept."""

    def __init__(self, table):
        super().__init__(None, SimpleNamespace(name="walk", declared={}), SimpleNamespace(name="stand-in pair"))
        self.table, self.scales = table, []

    def retrieve(self, store, query, help, cal=None, qvec=None):
        kind, _ = self.table[query.id]
        return Found(kind, {"entry": 0, "frame": 12, "box": [0.0, 0.0, 9.0, 9.0], "score": 1.0} if kind == "view"
                     else None)

    def reconstruct(self, store, found, query, help):
        return query.id

    def manifest(self, store, query, help, cal):
        return {"configuration": self.name}


class StandInTracker:
    """Each kept frame replayed after a sighting at L is seen with a logit and a place drawn from (L, frame): at one
    threshold the latest sighting may be away, at a higher one an earlier sighting at the place."""
    name, ident = "stand-in tracker", {"tracker": "stand-in"}

    def __init__(self):
        self.calls = []

    @staticmethod
    def seen(L, f):
        r = np.random.default_rng(1000 * L + f)
        return float(r.choice(WT.S_GRID) + r.uniform(-0.5, 0.5)), (AWAY if r.uniform() < 0.4 else AT_PLACE)

    def track(self, frames, jpegs, starts):
        self.calls.append(list(frames))
        L = int(frames[0])
        out = []
        for k, f in enumerate(frames[1:], start=1):
            logit, c = self.seen(L, f)
            out.append(WT.Seen(k, int(f), logit, 200, *c))
        return [out for _ in starts]


class CountedPositions(SavedPositions):
    """Saved passes that put the thing where the sighting was; each pass asked is counted."""

    def __init__(self):
        super().__init__({f: np.eye(4) for f in KEPT}, place={f: np.array([0.0, 0.0, 2.0]) for f in KEPT})
        self.asked = []

    def relative(self, a, b, camera):
        self.asked.append((int(a.index), int(b.index)))
        return super().relative(a, b, camera)


def system(table, stride=2, k=2, limit=LIMIT):
    cmp_ = StandInComparison(table)
    tr, pos = StandInTracker(), CountedPositions()
    R = WT.Routed(cmp_, WT.Watch(tr, jpeg_of=lambda f: b"", positions=pos, stride=stride), k=k, limit=limit)
    return R, cmp_, tr, pos


def store():
    return SimpleNamespace(jpeg={f: b"" for f in KEPT}, mask=lambda entry: np.ones((SIZE, SIZE), bool), meta={},
                           visit_frames=None, check_question=lambda t: None)


def inputs(seq, i):
    L, t, _, has = ROWS[i]
    outline = np.zeros((SIZE, SIZE), bool)
    outline[246:266, 246:266] = True
    h = Help().with_("built", sighting=Sighting(Frame(L, None), outline) if has else None)
    q = Query(f"{seq}|{i}", None, Frame(t, None), Camera(K, (SIZE, SIZE)))
    return q, h


@pytest.fixture
def table(monkeypatch):
    tab = comparison_table()
    seen_scales = []

    def from_reconstruction(mask, recon, scale):
        seen_scales.append(float(scale))
        return tab[recon][1]
    monkeypatch.setattr(RL, "from_reconstruction", from_reconstruction)
    return SimpleNamespace(rows=tab, scales=seen_scales)


def evidence_records(R, cfg):
    st = store()
    cal = EV.evidence_calibration(cfg)
    out = []
    for seq in ("S_a", "S_b"):
        for i in range(len(ROWS)):
            q, h = inputs(seq, i)
            out.append(EV.row_evidence(R, st, q, h, cal, settings=cfg))
    return out


def cals_at(points, wths):
    """Calibration records with each half's (margin index, threshold) and the watch's threshold."""
    pt = lambda m, t: {"margin_index": m, "threshold": t, "depth_scale": 1.0, "lift_scale": None, "train_J": 0.0}
    return ({"configurations": {"place+pair": {str(f): pt(*points[f]) for f in (0, 1)}}},
            {"evidence": "built", "halves": {str(f): {"q": WT.S_GRID.index(wths[f]), "threshold": wths[f]}
                                             for f in (0, 1)}})


# -- stage 8: the evidence mode is the answer path with the calibration taken out ----------------------------------

def test_calls_from_the_evidence_equal_the_answer_paths_at_every_point(built, table):
    cfg = CF.get("realtime")
    R, cmp_, tr, pos = system(table.rows, limit=LIMIT)
    recs = evidence_records(R, cfg)
    ev = EV.from_records(recs, cfg)
    assert list(ev.query) == [adt.query_id(r) for r in adt.rows()]
    st, units = store(), {r["seq"]: r["unit"] for r in adt.rows()}
    tried = 0
    points = [(0, 0.10), (0, 0.35), (2, 0.25), (8, 0.02), (4, 0.50)]
    for p0, p1, w0, w1 in itertools.product(points[:3], points[2:], WT.S_GRID[2:5], WT.S_GRID[3:6]):
        cals, wcals = cals_at({0: p0, 1: p1}, {0: w0, 1: w1})
        got = EV.calls(ev, cals, wcals, k=2, limit=LIMIT)
        for g, r in zip(got, adt.rows()):
            q, h = inputs(r["seq"], int(r["row"]))
            cal = WT.with_watch(RUN.calibration_for(cals, "place+pair", r["unit"]), wcals, r["unit"])
            a = R.answer(st, q, h, cal)
            assert g["gone"] == a.gone, (g, a.basis)
            assert g["route"] == a.manifest["router"]["route"]
            tried += 1
    assert tried == 3 * 3 * 3 * 3 * 2 * len(ROWS)
    routes = {g["route"] for g in got}
    assert routes == {"comparison", "watch", WT.BEYOND_LIMIT, "comparison: no sighting"}
    assert units                                                         # both units read


def test_the_comparisons_evidence_is_read_under_the_configurations_scale_and_no_point(built, table):
    cfg = CF.get("realtime")
    R, cmp_, tr, pos = system(table.rows)
    recs = evidence_records(R, cfg)
    assert table.scales and set(table.scales) == {cfg.depth_scale} == {1.0}
    cal = EV.evidence_calibration(cfg)
    assert cal.threshold > 1.0                 # above any free share (at most 1): the comparison's call is never "gone"
    assert not any(RL.call(RL.Evidence("ok", True, np.ones(9)), m, cal.threshold) for m in range(9))
    assert all(r["evidence"]["calibration"]["threshold"] == cal.threshold for r in recs)
    other = CF.override(cfg, depth_scale=1.25)
    evidence_records(system(table.rows)[0], other)
    assert table.scales[-1] == 1.25            # a reader's single constant, given
    with pytest.raises(ValueError):
        EV.evidence_calibration(CF.get("earlier"))       # per-half study constants: not this route


def test_the_watchs_evidence_is_each_thresholds_latest_sighting_from_one_replay(built, table):
    cfg = CF.get("realtime")
    R, cmp_, tr, pos = system(table.rows)
    st = store()
    q, h = inputs("S_a", 6)                                           # L 60, t 900: a long replay
    rec = EV.row_evidence(R, st, q, h, EV.evidence_calibration(cfg), settings=cfg)
    assert len(tr.calls) == 1                                          # one replay for the seven thresholds
    between = WT.frames_between(st.jpeg, 60, 900)[::2]
    assert tr.calls[0] == [60] + between
    w = rec["watch"]
    assert w["thresholds"] == list(WT.S_GRID) and len(w["gone"]) == len(w["at"]) == 7
    seen = []
    for k, f in enumerate(between, start=1):
        logit, (cx, cy) = StandInTracker.seen(60, f)
        seen.append(WT.Seen(k, f, logit, 200, cx, cy))
    for th, gone, at in zip(WT.S_GRID, w["gone"], w["at"]):
        s = WT.latest_sighting(seen, th)
        assert at["latest_sighting"] == (None if s is None else s.frame)
        assert gone == (s is not None and (s.cx, s.cy) == AWAY)
        assert at["threshold"] == th
    picked = {at["latest_sighting"] for at in w["at"]} - {None}
    assert len(picked) > 1                                             # the thresholds pick different sightings
    assert sorted(set(pos.asked)) == sorted({(60, f) for f in picked})


def test_a_row_without_a_sighting_has_no_watch_and_goes_to_the_comparison(built, table):
    cfg = CF.get("realtime")
    R, cmp_, tr, pos = system(table.rows)
    q, h = inputs("S_b", 7)
    rec = EV.row_evidence(R, store(), q, h, EV.evidence_calibration(cfg), settings=cfg)
    assert rec["watch"] is None and rec["n_between"] is None and rec["route"] == "comparison: no sighting"
    assert not tr.calls


def test_the_evidence_is_refused_where_incomplete_duplicated_missing_a_margin_or_made_otherwise(built, table):
    cfg = CF.get("realtime")
    recs = evidence_records(system(table.rows)[0], cfg)
    with pytest.raises(ValueError, match="no evidence"):
        EV.from_records(recs[1:], cfg)                                 # every row is needed to fit
    assert len(EV.from_records(recs[1:], cfg, complete=False).query) == len(recs) - 1     # to call, the rows given
    with pytest.raises(ValueError, match="twice"):
        EV.from_records(recs + recs[:1], cfg)
    bad = json.loads(json.dumps(recs))
    bad[0]["comparison"]["evidence"]["free_share"] = bad[0]["comparison"]["evidence"]["free_share"][:8]
    with pytest.raises(ValueError, match="margin"):
        EV.from_records(bad, cfg)
    bad = json.loads(json.dumps(recs))
    bad[2]["watch"]["gone"] = bad[2]["watch"]["gone"][:6]
    with pytest.raises(ValueError, match="threshold"):
        EV.from_records(bad, cfg)
    with pytest.raises(ValueError, match="walk_cap"):
        EV.from_records(recs, CF.get("every-frame"))                   # made at cap 4 and stride 2
    unknown = json.loads(json.dumps(recs[:1]))
    unknown[0]["query"] = "S_c|0"
    with pytest.raises(ValueError, match="not a row"):
        EV.from_records(recs + unknown, cfg)


def test_the_evidence_records_survive_a_round_trip_through_json(built, table):
    cfg = CF.get("realtime")
    recs = evidence_records(system(table.rows)[0], cfg)
    a = EV.from_records(recs, cfg)
    b = EV.from_records([json.loads(json.dumps(r)) for r in recs], cfg)
    for h in (0, 1):
        assert np.array_equal(np.nan_to_num(a.u_ab[h], nan=-1), np.nan_to_num(b.u_ab[h], nan=-1))
        assert np.array_equal(a.has_foot[h], b.has_foot[h])
    assert np.array_equal(a.watch_gone, b.watch_gone) and np.array_equal(a.n_between, b.n_between)
    assert dataclasses.asdict(cfg)["depth_scale"] == 1.0


# -- the answer path's evidence mode reads no calibration -------------------------------------------------------------

class _StandInUnit:
    def __init__(self, seq, root=None, truth=True):
        self.seq, self.kept = seq, list(KEPT)
        self.camera = Camera(K, (SIZE, SIZE))
        self.dir = Path(seq)

    def frame(self, f):
        return Frame(int(f), None)

    def jpeg(self, f):
        return b""

    def adt_mask(self, f, uid):
        m = np.zeros((SIZE, SIZE), bool)
        m[246:266, 246:266] = True
        return m


class _StandInModel:
    needs_poses, name, ident = False, "stand-in", {"model": "stand-in"}

    def __init__(self, *a, **k):
        pass


def test_the_answer_paths_evidence_mode_reads_no_calibration_and_the_configurations_scale(built, monkeypatch):
    from percept.views import descriptor, twoview
    monkeypatch.setattr(adt, "Unit", _StandInUnit)
    monkeypatch.setattr(descriptor, "D3", _StandInModel)
    monkeypatch.setattr(twoview, "MapAnythingPair", _StandInModel)
    monkeypatch.setattr(twoview, "EachViewDepth", type("EVD", (_StandInModel,), {"depth_of": lambda self, f: None}))
    meta = {"proposer": {"proposer": "SAM 3 (stand-in)", "boxes": 50}}
    monkeypatch.setattr(RUN.Store, "load", staticmethod(lambda path: SimpleNamespace(meta=meta, jpeg={})))
    built_with = {}

    def routed(M, U, k, tracker, device, sam_ckpt, positions=None, stride=1, limit=None, tracks=None):
        built_with.update(k=k, tracker=tracker, stride=stride, limit=limit, pair=type(positions).__name__,
                          walk_cap=M.lookup.cap)
        return WT.Routed(M, WT.Watch(StandInTracker(), positions=positions, stride=stride), k, limit)
    monkeypatch.setattr(WT, "routed_for_adt", routed)
    seen, trackers = [], []

    def row_evidence(system, store, query, help, cal, qvec=None, settings=None):
        seen.append((query.id, cal.depth_scale, cal.threshold, settings.name))
        trackers.append(settings.tracker)
        return {"query": query.id}
    monkeypatch.setattr(EV, "row_evidence", row_evidence)
    assert not any((adt.records_dir() / n).exists() for n in ("views_calibration_realtime.json",
                                                             "views_watch6p_s2_calibration.json"))
    got = RUN.answer_adt("S_b", models="live", stores=Path("stores"), sam_ckpt="sam.pt", configuration="realtime",
                         evidence=True)
    assert [g["query"] for g in got] == [f"S_b|{i}" for i in range(len(ROWS))]
    assert {(s, t, n) for _, s, t, n in seen} == {(1.0, EV.NO_POINT, "realtime")}
    assert built_with == {"k": 2, "tracker": "cached", "stride": 2, "limit": 342, "pair": "PairPositions",
                          "walk_cap": 4}
    assert all(g["configuration"]["calibrations"].startswith("none") and g["unit"] == "Built/seq2" for g in got)
    assert set(trackers) == {"cached"}
    RUN.answer_adt("S_b", models="live", stores=Path("stores"), sam_ckpt="sam.pt", configuration="realtime",
                   tracker="sam21", evidence=True)
    assert trackers[-1] == "sam21" and built_with["tracker"] == "sam21"   # the tracker run is the one recorded
    with pytest.raises(SystemExit, match="calibrate"):                 # answering still needs the records
        RUN.answer_adt("S_b", models="live", stores=Path("stores"), sam_ckpt="sam.pt", configuration="realtime")
    with pytest.raises(ValueError):
        RUN.answer_adt("S_b", models="live", stores=Path("stores"), configuration="earlier", evidence=True)


# -- the evidence's depth scale binds the calibrations read with it (Codex design round, point 1) ----------------------

def test_calls_refuse_a_calibration_at_another_depth_scale_than_the_evidences(built, table):
    cfg = CF.get("realtime")
    ev = EV.from_records(evidence_records(system(table.rows)[0], cfg), cfg)
    cals, wcals = cals_at({0: (0, 0.35), 1: (0, 0.35)}, {0: 1.0, 1: 1.0})
    assert len(EV.calls(ev, cals, wcals, k=2, limit=LIMIT)) == len(ev.query)
    for f in ("0", "1"):
        cals["configurations"]["place+pair"][f]["depth_scale"] = 1.25
        with pytest.raises(ValueError, match="depth scale"):
            EV.calls(ev, cals, wcals, k=2, limit=LIMIT)
        cals["configurations"]["place+pair"][f]["depth_scale"] = 1.0


def test_the_fit_writes_the_evidences_scale_and_refuses_another(built, table):
    cfg = CF.get("realtime")
    ev = EV.from_records(evidence_records(system(table.rows)[0], cfg), cfg)
    cals, _ = EV.fit(ev, "built")
    assert {cals["configurations"]["place+pair"][f]["depth_scale"] for f in "01"} == {1.0}
    assert cals["configurations"]["place+pair"]["0"]["scales_from"] == EV.OWN_SCALE
    given = CF.override(cfg, depth_scale=1.25)
    ev = EV.from_records(evidence_records(system(table.rows)[0], given), cfg)
    cals, _ = EV.fit(ev, "built")
    assert {cals["configurations"]["place+pair"][f]["depth_scale"] for f in "01"} == {1.25}
    assert "given" in cals["configurations"]["place+pair"]["1"]["scales_from"]
    with pytest.raises(ValueError, match="depth scale"):
        EV.fit(ev, "built", depth_scale=1.0)


# -- stage 9: calibrations fitted from the evidence (test c) ---------------------------------------------------------

def built_record(q, u, foot, gone, cfg, n=5):
    """A minimal evidence record: the comparison's free shares and footprint, the watch's call at each threshold."""
    return {"query": q, "n_between": n, "route": "watch",
            "comparison": {"basis": "comparison" if foot else "fallback: no candidate",
                           "evidence": {"status": "ok", "has_footprint": True, "free_share": list(u)} if foot else None},
            "watch": {"thresholds": list(WT.S_GRID), "gone": [bool(g) for g in gone]},
            "evidence": {"settings": dataclasses.asdict(cfg), "calibration": EV.evidence_calibration(cfg).declared()}}


def test_the_comparisons_refit_recovers_a_known_best_point(built):
    cfg = CF.get("realtime")
    best_m, best_t = 3, 0.25
    recs = []
    for r in adt.rows():
        u = [0.6] * RL.NAB                                 # every other margin calls every row gone: J 0
        u[best_m] = 0.30 if r["label"] == "removed" else 0.20
        recs.append(built_record(adt.query_id(r), u, True, [False] * 7, cfg))
    cals, _ = EV.fit(EV.from_records(recs, cfg), "built")
    for f in "01":
        p = cals["configurations"]["place+pair"][f]
        assert (p["margin_index"], p["threshold"]) == (best_m, best_t) and p["train_J"] == pytest.approx(1.0)
    assert cals["configurations"]["place+pair"]["J_w1_cross_fitted"] == pytest.approx(1.0)
    bad = json.loads(json.dumps(recs))
    del bad[4]["comparison"]["evidence"]["free_share"][best_m]
    with pytest.raises(ValueError, match="margin"):
        EV.from_records(bad, cfg)


class TwoSightings:
    """Removed rows: the thing seen away, confidently, in the last frame replayed. Covered rows: seen at its place
    confidently early, then a faint sighting away later (a false find on what covers it), which only the lowest
    thresholds take as the latest sighting."""
    name, ident = "two sightings", {"tracker": "two sightings"}

    def __init__(self, removed_L):
        self.removed_L = set(removed_L)

    def track(self, frames, jpegs, starts):
        L, after = int(frames[0]), [int(f) for f in frames[1:]]
        if L in self.removed_L:
            seen = [WT.Seen(len(after), after[-1], 3.0, 200, *AWAY)]
        else:
            seen = [WT.Seen(1, after[0], 3.0, 200, *AT_PLACE), WT.Seen(len(after), after[-1], -1.5, 200, *AWAY)]
        return [seen for _ in starts]


def test_the_watchs_refit_takes_the_call_the_higher_thresholds_sighting_gives(built, table):
    cfg = CF.get("realtime")
    removed_L = {L for L, t, lab, has in ROWS if lab == "removed"}
    R, cmp_, tr, pos = system(table.rows)
    R.watch_part.tracker = TwoSightings(removed_L)
    recs = evidence_records(R, cfg)
    long_covered = [r for r in recs if r["watch"] and r["n_between"] >= 4 and
                    ROWS[int(r["query"].split("|")[1])][2] == "covered"]
    assert long_covered
    for r in long_covered:                       # raising the threshold changes the latest sighting and the call
        at = {a["threshold"]: a for a in r["watch"]["at"]}
        assert at[-2.0]["latest_sighting"] != at[-1.0]["latest_sighting"]
        assert r["watch"]["gone"][WT.S_GRID.index(-2.0)] and not r["watch"]["gone"][WT.S_GRID.index(-1.0)]
    ev = EV.from_records(recs, cfg)
    _, wcals = EV.fit(ev, "built")
    assert {wcals["halves"][f]["threshold"] for f in "01"} == {-1.0}
    cals, _ = cals_at({0: (0, 0.35), 1: (0, 0.35)}, {0: 0.0, 1: 0.0})
    got = EV.calls(ev, cals, wcals, k=2, limit=None)
    for g, r in zip(got, adt.rows()):
        if g["route"] == "watch":
            assert g["gone"] == (r["label"] == "removed"), g


def test_a_half_without_weight_on_both_labels_is_refused(built):
    cfg = CF.get("realtime")
    folds = adt.unit_folds()
    recs = [built_record(adt.query_id(r), [0.3] * RL.NAB, True, [False] * 7, cfg) for r in adt.rows()]
    ev = EV.from_records(recs, cfg)
    one = next(u for u, f in folds.items() if f == 1)
    unit_of = {r["seq"]: r["unit"] for r in adt.rows()}
    w = json.loads((adt.records_dir() / "cue_balance_weights.json").read_text())
    for i, k in enumerate(w["key"]):
        if unit_of[k[0]] == one and w["label"][i] == "covered":
            w["w"][i] = 0.0
    (adt.records_dir() / "cue_balance_weights.json").write_text(json.dumps(w))
    with pytest.raises(ValueError, match="half 1"):
        EV.fit(ev, "built")


# -- stages 9 and 10 from files: the records written, the rows called ----------------------------------------------

def test_calibrate_writes_both_records_and_call_reads_them(built, table, tmp_path):
    cfg = CF.get("realtime")
    recs = evidence_records(system(table.rows)[0], cfg)
    f1, f2 = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    f1.write_text("".join(json.dumps(r) + "\n" for r in recs[:7]))
    f2.write_text("".join(json.dumps(r) + "\n" for r in recs[7:]))
    out = tmp_path / "cals"
    got = EV.calibrate_from_evidence(cfg, [f1, f2], out)
    C = json.loads((out / cfg.cals).read_text())
    Wc = json.loads((out / cfg.watch_cals).read_text())
    assert got["points"] == EV.points(C, Wc)
    assert C["fitted_on"]["rows"] == len(recs) == Wc["fitted_on"]["rows"]
    assert C["fitted_on"]["rows_status"] == "built for tests"
    assert EV.calibrate_from_evidence(cfg, [f1, f2], out)["points"] == got["points"]      # the same fit: no refusal
    (out / cfg.watch_cals).write_text(json.dumps(Wc | {"note": "another"}))
    with pytest.raises(SystemExit, match="force"):
        EV.calibrate_from_evidence(cfg, [f1, f2], out)
    EV.calibrate_from_evidence(cfg, [f1, f2], out, force=True)
    answers = EV.call_from_evidence(cfg, [f2], out / cfg.cals, out / cfg.watch_cals)
    ev = EV.from_records(recs, cfg)
    want = {g["query"]: g["gone"] for g in EV.calls(ev, C, Wc, cfg.k, cfg.replay_limit)}
    assert [a["query"] for a in answers] == [r["query"] for r in recs[7:]]
    assert all(a["gone"] == want[a["query"]] and a["called_from"].startswith("evidence") for a in answers)
    assert RUN.score_adt(answers, subset=True)["scored"].startswith("a subset")
    with pytest.raises(SystemExit, match="calibrate"):                 # no records in the records folder
        EV.call_from_evidence(cfg, [f2])


def test_the_command_line_fits_calls_and_scores_from_evidence_files(built, table, tmp_path, monkeypatch, capsys):
    from percept.views import __main__ as MAIN
    cfg = CF.get("realtime")
    recs = evidence_records(system(table.rows)[0], cfg)
    ev_file = tmp_path / "evidence.jsonl"
    ev_file.write_text("".join(json.dumps(r) + "\n" for r in recs))

    def cli(*args):
        monkeypatch.setattr(sys, "argv", ["percept.views", *map(str, args)])
        MAIN.main()
        return capsys.readouterr().out
    out = tmp_path / "cals"
    got = json.loads(cli("calibrate", "--configuration", "realtime", "--evidence", ev_file, "--out-dir", out))
    assert sorted(p.name for p in out.iterdir()) == sorted([cfg.cals, cfg.watch_cals]) and got["rows"] == len(recs)
    cli("call", "--evidence", ev_file, "--cals", out / cfg.cals, "--watch-cals", out / cfg.watch_cals,
        "--out", tmp_path / "answers.jsonl")
    answers = [json.loads(x) for x in (tmp_path / "answers.jsonl").read_text().splitlines()]
    assert len(answers) == len(recs)
    scored = json.loads(cli("score", tmp_path / "answers.jsonl", "--subset"))
    assert scored["scored"].startswith("a subset") and "J" in scored
