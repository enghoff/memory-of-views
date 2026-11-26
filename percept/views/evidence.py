"""Calls made from evidence, card-free (docs/memory-of-views.md).

The memory of views' answer to a question is fixed by a little evidence and the calibration it is read under: for the
comparison, the remembered place's free share at each of the rule's 9 margins and whether it had a footprint in the
current view; for the watch, its call at each logit threshold of its grid (a different threshold can pick a
different latest sighting and reverse the call); and for the router, how many kept frames lie between the sighting
and the question. `Evidence` holds that for a set of rows, `calls` reads each row at the operating point and
threshold its own half did not fit and routes it by G(k) and the replay limit, `fit` fits those points from the
evidence (the instrument's margin-by-threshold search and the watch's threshold search, under w1, per half), and the
instrument scores the calls (`run.score_adt`).

`saved_development` builds the evidence of a configuration from the project's saved development outputs through
the package's own parts: walk B's saved evidence, with what the walk found after the configuration's cap discarded
(`cap_walk`); the saved tracks replayed by `watch.Watch` at the configuration's stride; and the saved two-view passes
of arm 6P read through `positions.SavedPositions` by `Watch.watch_pair`. `parity` runs it through `calls`, the router
and the instrument and checks the result against the reading's: J 0.68789 for `realtime` and 0.7630 for
`every-frame`, and the reading's call on every row. It is parity downstream of the walk: the saved walk holds evidence,
not the candidate poses and lifted places the live walk needs, and saved comparison evidence cannot pass through
`MemoryOfViews.answer`, which rebuilds views. Without the saved outputs it is skipped.

    python -m percept.views parity [--configuration realtime] [--cals F] [--watch-cals F] [--out FILE]
    python -m percept.views calibrate --configuration realtime          # the records, fitted from that evidence
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from percept.views import adt, rule as RL, score as SC, watch as WT
from percept.views.inputs import Calibration
from percept.views.positions import SavedPositions

SAVED_ROOT = adt.ROOT
WALK_RAN_AT = 8                 # the cap walk B's saved evidence was made at (step S3; run.WALK_CAP)
OWN_SCALE = "the two-view model's own scale (1.0, not fitted)"

# What the reading gave, the check `parity` makes: J under w1 cross-fitted, and the shares called gone.
READING = {
    "realtime": {"J_w1": 0.6878896428168553, "removed_called_gone_w1": 0.7391390044518752,
                 "covered_called_gone_w1": 0.05124936163501992,
                 "from": "experiments/s4_stride_reading.json: at cap 4, G2 with B at 4 and 6P, stride 2",
                 "calls_arm": "system"},
    "every-frame": {"J_w1": 0.7629767906006807,
                    "from": "experiments/arm6p_reading.json: G(2) with B and 6P (study T's stride-1 tracks)",
                    "calls_arm": "stride1_cap8"},
}
J_TOL = 1e-6
# The reading's per-row calls, by digest: sha256 of the calls (gone 1) in the development rows' order, bit-packed
# (`calls_digest`). Computed on 24 November 2026 by the reading's own construction (experiments/s4_stride_j.py
# cmd_score: arm6p.Parts, s4_cap_j.cap_parts at the cap, G(2) cross-fitted); tests/test_views_config.py compares
# with that code row by row. The realtime calls equal the 'system' arm of S6's development record
# (experiments/s6_read.py dev-adt, its calls.json's sha256 28f3428d... in experiments/s6_dry_run_adt.json) on
# every row.
CALLS_DIGEST = {"realtime": "c752b41637fe1dda36abcbefb89c04497aabc5d03e82267ed83509b3ff1c6418",      # 966 gone
                "every-frame": "3075140762700ac720c11608efe30790cbdbeb316e157311e2a5247c5038d485"}   # 1,002 gone


def calls_digest(gone) -> str:
    return hashlib.sha256(np.packbits(np.asarray(gone, bool)).tobytes()).hexdigest()


# -- the evidence ------------------------------------------------------------------------------------------------------

@dataclass
class Evidence:
    query: list                        # each row's query id (adt.query_id)
    unit: list                         # each row's session unit: it is read under the other half's calibration
    n_between: np.ndarray              # (n,) kept frames strictly between the sighting and the question, every one
    u_ab: dict                         # {half: (n, 9)} the comparison's free share at each margin, under that half's constants
    has_foot: dict                     # {half: (n,)} whether the remembered place had a footprint in the current view
    watch_gone: np.ndarray             # (len(thresholds), n) the watch's call at each logit threshold
    passes: np.ndarray | None = None   # (n,) kept frames the walk tested, the one it stopped on included
    stop: np.ndarray | None = None     # (n,) 1 where the walk stopped on a region
    thresholds: tuple = WT.S_GRID
    source: dict = field(default_factory=dict)


def cap_walk(ev: Evidence, cap: int, ran_at: int = WALK_RAN_AT) -> Evidence:
    """The evidence as a walk capped at `cap` kept frames would have found it: where the walk stopped on a region
    after testing more than `cap` kept frames, the capped walk finds no candidate, so the comparison has no
    footprint (no free share, no footprint: the fixed "not gone"). A cap above the one the walk ran at is refused."""
    if cap > ran_at:
        raise ValueError(f"the walk's evidence was made at a cap of {ran_at}: a cap of {cap} cannot be read from it")
    if ev.passes is None or ev.stop is None:
        raise ValueError("the evidence does not say where the walk stopped")
    cut = (np.asarray(ev.stop) == 1) & (np.asarray(ev.passes) > int(cap))
    u = {h: np.where(cut[:, None], np.nan, np.asarray(v, float)) for h, v in ev.u_ab.items()}
    foot = {h: np.where(cut, 0.0, np.asarray(v, float)) for h, v in ev.has_foot.items()}
    return dataclasses.replace(ev, u_ab=u, has_foot=foot,
                               source=dict(ev.source) | {"walk_cap": int(cap), "rows_cut_by_the_cap": int(cut.sum())})


def calls(ev: Evidence, cals: dict, wcals: dict | None, k: int | None, limit: int | None = None,
          config: str = "place+pair") -> list[dict]:
    """Each row called from its evidence: routed by G(k) and the replay limit (`watch.route`; no k, the comparison
    alone), then read at the point (comparison) or threshold (watch) its own half did not fit, as `run.answer_adt`
    reads them (`run.calibration_for`, `watch.with_watch`). Evidence that names the depth scale it was read under
    (`from_records`) is called only under calibrations at that scale: its free shares hold at that scale alone."""
    from percept.views import run as RUN
    folds = adt.unit_folds()
    by_unit = {u: RUN.calibration_for(cals, config, u) for u in sorted(set(ev.unit))}
    scale = ev.source.get("depth_scale")
    off = sorted({float(c.depth_scale) for c in by_unit.values()} - ({float(scale)} if scale is not None else set()))
    if scale is not None and off:
        raise ValueError(f"the calibration's depth scale {off} is not the one the evidence was read under ({scale}): "
                         "its free shares hold at that scale only")
    if wcals is not None:
        by_unit = {u: WT.with_watch(c, wcals, u) for u, c in by_unit.items()}
    out = []
    for i, (qid, unit) in enumerate(zip(ev.query, ev.unit)):
        n = int(ev.n_between[i])
        n = None if n < 0 else n                   # no sighting (fresh evidence): the comparison, as `Routed` sends it
        where = "comparison" if k is None else WT.route(n, k, limit)
        cal = by_unit[unit]
        f = 1 - int(folds[unit])
        if where == "watch":
            th = float(cal.extra["watch_threshold"])
            gone, basis, at = bool(ev.watch_gone[list(ev.thresholds).index(th), i]), "watch", {"watch_threshold": th}
        else:
            foot = bool(ev.has_foot[f][i] > 0)
            e = RL.Evidence("ok" if foot else "no footprint", foot, np.asarray(ev.u_ab[f][i], float))
            gone, basis = RL.call(e, cal.margin_index, cal.threshold), "comparison"
            at = {"margin_index": int(cal.margin_index), "threshold": float(cal.threshold)}
        out.append({"query": qid, "gone": bool(gone), "basis": basis, "route": where, "n_between": n, "half": f} | at)
    return out


def fit(ev: Evidence, what: str, depth_scale: float | None = None,
        scales_from: str | None = None) -> tuple[dict, dict]:
    """The comparison's and the watch's calibration records fitted on the evidence of every development row, in the
    package's forms (`run.fit_calibrations`'s for `place+pair`, `watch.fit_watch_calibration`'s): each half's point,
    the first best under w1 on that half's rows. The depth scale is the one the evidence was read under (as
    `from_records` names it: the configuration's, or a reader's single constant; the saved evidence's is the
    two-view model's own, 1.0), recorded, never fitted here; another scale given is refused. A half without weight on
    both labels has no point to fit, and is refused."""
    rs = adt.rows()
    if list(ev.query) != [adt.query_id(r) for r in rs]:
        raise ValueError("the evidence is not every development row in order: it cannot be fitted")
    read_at = ev.source.get("depth_scale")
    if read_at is not None and depth_scale is not None and float(depth_scale) != float(read_at):
        raise ValueError(f"the evidence was read under depth scale {read_at}, not {depth_scale}")
    depth_scale = float(read_at if read_at is not None else 1.0 if depth_scale is None else depth_scale)
    scales_from = scales_from or ev.source.get("scales_from") or OWN_SCALE
    sc = adt.scoring(rs)
    for f in (0, 1):
        for lab, name in ((0, "removed"), (1, "covered")):
            w = sc.w1[(sc.fold == f) & (sc.label == lab)]
            if not (np.isfinite(w).all() and w.sum() > 0):
                raise ValueError(f"half {f} has no weight on {name} rows: no point can be fitted there")
    arm = SC.grid_arm(ev.u_ab, ev.has_foot, sc.unit, sc.label, sc.fold, sc.w1, len(sc.unit_names))
    folds = adt.unit_folds()
    cals = {"what": "the comparison's calibration on Aria Digital Twin's development rows under own positions: the "
                    "operating point fitted on one half of the session units under w1 (the first best on the grid, "
                    "margins major); a row is answered under the calibration its own half did not fit",
            "weighting": "w1 (study V's committed overlap weights)", "thresholds": list(SC.THRESHOLDS),
            "evidence": what, "halves": {str(f): [u for u in sc.unit_names if folds[u] == f] for f in (0, 1)},
            "configurations": {"place+pair": {
                str(f): SC.operating_point(arm, f) | {"depth_scale": float(depth_scale), "lift_scale": None,
                                                      "scales_from": scales_from}
                for f in (0, 1)} | {"J_w1_cross_fitted": arm.J()}}}
    return cals, WT.fit_watch_calibration(ev.watch_gone, what, ev.thresholds)


def points(cals: dict, wcals: dict | None, config: str = "place+pair") -> dict:
    """The points a pair of records sets: each half's margin index and threshold, and the watch's threshold."""
    c = cals["configurations"][config]
    return {str(f): {"margin_index": int(c[str(f)]["margin_index"]), "threshold": float(c[str(f)]["threshold"])} | (
        {} if wcals is None else {"watch_threshold": float(wcals["halves"][str(f)]["threshold"])}) for f in (0, 1)}


# -- fresh evidence: the answer path with no fitted point (docs/rebuilding-rows.md, step 8) --------------------------

NO_POINT = 2.0           # the evidence mode's threshold: above any free share (at most 1), so its call is never "gone"
# the settings the evidence depends on: it is read only under a configuration that has the same (G(k)'s k and the
# replay limit route the rows at call time and are not among them)
SETTINGS = ("positions", "walk_cap", "walk_margin_m", "watch_stride", "writer", "boxes", "tracker", "sighting")


def evidence_calibration(cfg) -> Calibration:
    """The calibration the evidence mode answers under: the configuration's depth scale (the two-view model's own,
    1.0, or a reader's single constant) and no operating point (margin 0 at a threshold no free share reaches)."""
    if cfg.positions != "own" or cfg.depth_scale is None:
        raise ValueError(f"the {cfg.name} configuration reads per-half depth constants held in its record: the "
                         "evidence mode runs an own-positions configuration")
    return Calibration(f"evidence/{cfg.name}", float(cfg.depth_scale), 0, NO_POINT,
                       "none: the evidence mode reads no fitted point", lift_scale=None)


def row_evidence(system, store, query, help, cal, qvec=None, settings=None) -> dict:
    """One row's evidence through the answer path's own parts, with no fitted point read: the comparison's answer
    under `cal` (`evidence_calibration`; the walk, the pass, and the rule's free share at each of the 9 margins and
    whether it had a footprint; its call is not read), on every row, those the router would send to the watch
    included; the router's count and route, which read no fitted value; and, on a row with a sighting, the watch's
    answer at each logit threshold of its grid (`Watch.watch_pair` asked once a threshold, the row's replay run once):
    the latest sighting that threshold picks, the pass's judgement of it and the call. `settings`, the configuration,
    is recorded so that the evidence is read only under the settings it was made in."""
    if not isinstance(system, WT.Routed) or system.watch_part.positions is None:
        raise ValueError("the evidence mode runs G(k) with arm 6P's watch (the two-view model's own positions)")
    ans = system.compare.answer(store, query, help, cal, qvec)
    if ans.basis == "seen elsewhere":
        raise ValueError(f"{query.id}: 'seen elsewhere' is not evidence a calibration reads")
    sighting = help.need("sighting", "the router")
    t = int(query.frame.index)
    n = None if sighting is None else len(WT.frames_between(store.jpeg, int(sighting.frame.index), t))
    route = WT.route(n, system.k, system.limit)
    watch = None
    if sighting is not None:
        W = system.watch_part
        once = WT.Watch(_Once(W.tracker), jpeg_of=W.jpeg_of, positions=W.positions, stride=W.stride)
        at = [once.watch_pair(store, sighting, t, query.camera, float(th)) for th in WT.S_GRID]
        watch = {"thresholds": [float(th) for th in WT.S_GRID], "gone": [bool(w.gone) for w in at],
                 "at": [w.record() for w in at], "replay_seconds": float(at[0].seconds),
                 "pair_seconds": [float(w.pair_seconds) for w in at]}
    return {"query": query.id, "t": t, "n_between": n, "route": route,
            "comparison": {"basis": ans.basis, "evidence": ans.evidence, "retrieved_view": ans.retrieved_view,
                           "seconds": {k: float(v) for k, v in ans.seconds.items()}},
            "watch": watch, "router": system.router(n, route),
            "evidence": {"mode": "no fitted point (docs/rebuilding-rows.md, step 8)",
                         "calibration": cal.declared(),
                         "settings": None if settings is None else dataclasses.asdict(settings)},
            "manifest": ans.manifest}


def read_records(paths) -> list[dict]:
    """Evidence records from files of JSON lines (`python -m percept.views evidence`)."""
    return [json.loads(line) for p in paths for line in Path(p).read_text().splitlines() if line.strip()]


def from_records(recs: list[dict], cfg, complete: bool = True) -> Evidence:
    """Evidence records (`row_evidence`, one a row) as `Evidence`, in the records folder's row order: every row once
    (with `complete`, as a fit needs; otherwise the rows given), every comparison's free share at all 9 margins,
    every watch at the thresholds of its grid, all made under `cfg`'s settings and one depth scale. Refused otherwise.
    The two halves read the same evidence: own positions read no per-half constant."""
    rs = adt.rows()
    ids = [adt.query_id(r) for r in rs]
    known, by = set(ids), {}
    for rec in recs:
        q = rec["query"]
        if q not in known:
            raise ValueError(f"{q} is not a row of the records folder ({adt.records_dir()})")
        if q in by:
            raise ValueError(f"{q}: evidence given twice")
        by[q] = rec
    missing = [q for q in ids if q not in by]
    if complete and missing:
        raise ValueError(f"no evidence for {len(missing)} of the {len(ids)} rows of the records folder (first: "
                         f"{missing[0]}): a fit reads every row")
    keep = [(r, by[q]) for r, q in zip(rs, ids) if q in by]
    n, NS, want = len(keep), len(WT.S_GRID), {k: getattr(cfg, k) for k in SETTINGS}
    u, foot = np.full((n, RL.NAB), np.nan), np.zeros(n)
    nb, gone, scales = np.full(n, -1, np.int64), np.zeros((NS, n), bool), set()
    for i, (r, rec) in enumerate(keep):
        q, e = rec["query"], rec.get("evidence") or {}
        got = e.get("settings") or {}
        bad = [k for k in SETTINGS if got.get(k) != want[k]]
        if bad:
            raise ValueError(f"{q}: the evidence was made with other settings than the {cfg.name} configuration's: "
                             + ", ".join(f"{k} {got.get(k)!r}, not {want[k]!r}" for k in bad))
        scales.add(float(e["calibration"]["depth_scale"]))
        c = rec["comparison"]
        ce = c.get("evidence")
        if c["basis"] == "seen elsewhere":
            raise ValueError(f"{q}: 'seen elsewhere' is not evidence a calibration reads")
        if ce is not None:
            fs = ce.get("free_share") or []
            if len(fs) != RL.NAB:
                raise ValueError(f"{q}: the comparison's free share holds {len(fs)} margins, not {RL.NAB}")
            u[i] = [np.nan if x is None else float(x) for x in fs]
            foot[i] = float(bool(ce["has_footprint"]))
        if bool(foot[i]) != (c["basis"] == "comparison"):
            raise ValueError(f"{q}: the comparison's basis {c['basis']!r} disagrees with its footprint")
        w = rec.get("watch")
        if rec["n_between"] is not None:
            nb[i] = int(rec["n_between"])
            if w is None:
                raise ValueError(f"{q}: a sighting, and no watch evidence")
        if w is not None:
            if [float(x) for x in w["thresholds"]] != list(WT.S_GRID) or len(w["gone"]) != NS:
                raise ValueError(f"{q}: the watch's evidence is not at the {NS} thresholds of its grid")
            gone[:, i] = [bool(x) for x in w["gone"]]
    if len(scales) > 1:
        raise ValueError(f"the evidence was read under more than one depth scale: {sorted(scales)}")
    scale = scales.pop() if scales else None
    given = any("depth_scale" in ((rec.get("evidence") or {}).get("settings") or {}).get("overridden", ())
                for _, rec in keep)
    return Evidence([rec["query"] for _, rec in keep], [r["unit"] for r, _ in keep], nb, {0: u, 1: u.copy()},
                    {0: foot, 1: foot.copy()}, gone,
                    source={"from": "evidence records (percept.views.evidence.row_evidence)", "configuration": cfg.name,
                            "depth_scale": scale, "scales_from": (
                                f"a single constant given with the evidence ({scale}, --depth-scale), not fitted"
                                if given else OWN_SCALE if scale == 1.0
                                else f"the configuration's ({scale}), not fitted"),
                            "rows": n, "every_row": not missing, "records": str(adt.records_dir())})


def calibrate_from_evidence(cfg, files, out_dir=None, force: bool = False) -> dict:
    """Stage 9: both calibration records of `cfg` fitted (`fit`) on the evidence records in `files`, which must hold
    every row of the records folder, and written under the configuration's record names to `out_dir` (default the
    records folder). A different record already there is left as it is unless `force`. Each record says which rows it
    was fitted on and the rows record's status line (a subset's says so)."""
    files = [Path(f) for f in files]
    ev = from_records(read_records(files), cfg)
    what = (f"fresh evidence: the {cfg.name} configuration's evidence on the {len(ev.query)} rows of the records folder "
            f"(percept.views.evidence.row_evidence; {', '.join(f.name for f in files)})")
    cals, wcals = fit(ev, what)
    on = {"rows": len(ev.query), "records": str(adt.records_dir()),
          "rows_status": json.loads((adt.records_dir() / "study_j_rows.json").read_text()).get("status")}
    out = Path(out_dir) if out_dir is not None else adt.records_dir()
    out.mkdir(parents=True, exist_ok=True)
    texts = {out / Path(cfg.cals).name: json.dumps(cals | {"fitted_on": on}, indent=1),
             out / Path(cfg.watch_cals).name: json.dumps(wcals | {"fitted_on": on}, indent=1)}
    for path, text in texts.items():
        if path.exists() and path.read_text() != text and not force:
            raise SystemExit(f"{path} is there and holds another fit: left as it is (--force replaces it)")
    for path, text in texts.items():
        path.write_text(text)
    return {"cals": str(list(texts)[0]), "watch_cals": str(list(texts)[1]), "points": points(cals, wcals),
            "J_w1_cross_fitted": {"comparison": cals["configurations"]["place+pair"]["J_w1_cross_fitted"],
                                  "watch": wcals["J_w1_cross_fitted"]}, "rows": len(ev.query)}


def call_from_evidence(cfg, files, cals=None, watch_cals=None) -> list[dict]:
    """Stage 10: each row of the evidence records in `files` called through `calls` under `cfg`'s calibration
    records (the records folder's, or the files given), routed by its G(k) and replay limit: the answer records
    `python -m percept.views score` reads."""
    from percept.views import config as CF
    C, Wc = CF.load_calibrations(cfg, cals, watch_cals, watch=cfg.k is not None)
    ev = from_records(read_records(files), cfg, complete=False)
    used = {"comparison": str(cals) if cals is not None else cfg.cals,
            "watch": None if Wc is None else str(watch_cals) if watch_cals is not None else cfg.watch_cals}
    return [g | {"called_from": "evidence (percept.views.evidence.calls)", "configuration": cfg.name,
                 "calibrations": used} for g in calls(ev, C, Wc, cfg.k, cfg.replay_limit)]


# -- the project's saved development outputs ---------------------------------------------------------------------------

def saved_paths(stride: int) -> dict:
    """Where each saved output of a configuration at `stride` lies, by sequence: walk B's evidence (step S3), the
    tracks the watch replays, and arm 6P's packs (each row's latest sighting at each threshold, the passes' index)
    and passes. Stride 1 is the reading's reference: study T's tracks with arm 6P's own passes."""
    R = SAVED_ROOT
    walk = lambda s: R / "runs" / "views" / "s3_j_sam3" / "res" / s / "res.npz"
    if stride == 2:
        u = R / "tmp" / "s4stride" / "units"
        return {"walk": walk, "tracks": lambda s: u / s / "s2" / "track.json", "packs": lambda s: u / s / "s2" / "pack.npz",
                "passes": lambda s: u / s / "s2" / "res.npz"}
    if stride == 1:
        return {"walk": walk, "tracks": lambda s: WT.saved_tracks_dir() / f"{s}.json",
                "packs": lambda s: R / "tmp" / "s4stride" / "refpacks" / f"{s}.npz",
                "passes": lambda s: R / "tmp" / "arm6p" / "res" / s / "res.npz"}
    raise ValueError(f"no saved outputs at stride {stride}")


# Each saved set's digest over the development sequences (sha256 of "<sequence> <file's sha256>" lines, sorted): the
# configurations read these files and no others, so a newer run of the same stage is not taken in their place (the
# stride-1 rerun on rented cards gave 0.7656, not the reading's 0.7630). Pinned 24 November 2026, when the parity
# reproduced the reading's calls on every row from them.
PINS = {
    "walk": "be44d61c3f411f93d6f3e8d14be0ce2cf32477ab3925ced86ba56dca2efed27a",
    "2/tracks": "b927f399b85730adcaa13b1030d79ecae8de2d2d409b6dcb33de93932adbd6c8",
    "2/packs": "c0c6a6e9a25f1dab86bf64962cc807b66fb9181da9b9942c4af431796439b013",
    "2/passes": "bf87a8b4dd6869ecb7b7fc4557253cc36af3cddd02618bb76126983a917def78",
    "1/tracks": "bbcc32ba0af2cf2849cd6ac2e8b802f8d2a14b5a678047f4d9a352655e6ae9f7",
    "1/packs": "493585e12b71694eb64253b351c989df41b7b888a697b4607a64a32df1ce4a21",
    "1/passes": "e8b44d82baa6ddd94c95039a5daf3a9afcf4e810d3b1da6762fa858f4329fb2d",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(path_of, seqs) -> str:
    return hashlib.sha256("".join(f"{s} {_sha(path_of(s))}\n" for s in sorted(seqs)).encode()).hexdigest()


def _sets(cfg) -> dict:
    P = saved_paths(cfg.watch_stride)
    return {"walk": P["walk"]} | {f"{cfg.watch_stride}/{k}": P[k] for k in ("tracks", "packs", "passes")}


def missing_saved(cfg) -> list[str]:
    """The saved outputs a configuration's parity reads that are not here (empty when all are)."""
    try:
        seqs = adt.sequences()
    except FileNotFoundError as e:
        return [f"the development rows: {e}"]
    try:
        P = saved_paths(cfg.watch_stride)
    except ValueError as e:
        return [str(e)]
    return [str(P[k](s)) for k in ("walk", "tracks", "packs", "passes") for s in seqs if not P[k](s).exists()][:5]


def check_pins(cfg) -> dict:
    seqs = adt.sequences()
    got = {name: digest(p, seqs) for name, p in _sets(cfg).items()}
    return {name: {"digest": d, "pinned": PINS.get(name, ""), "equal": d == PINS.get(name, "")} for name, d in got.items()}


def saved_development(cfg, pins: bool = True) -> Evidence:
    """A configuration's evidence on every development row from the project's saved outputs (`saved_paths`), made
    through the package's parts; refused where a saved set differs from its pin."""
    if cfg.positions != "own" or cfg.k is None:
        raise ValueError("the saved development outputs are own positions' (walk B and arm 6P) under G(k)")
    if pins:
        bad = {k: v for k, v in check_pins(cfg).items() if not v["equal"]}
        if bad:
            raise SystemExit(f"saved outputs differ from their pins (evidence.PINS): {json.dumps(bad)}")
    rs = adt.rows()
    P = saved_paths(cfg.watch_stride)
    n, NS = len(rs), len(WT.S_GRID)
    by: dict = {}
    for i, r in enumerate(rs):
        by.setdefault(r["seq"], []).append(i)
    u_ab = {h: np.full((n, 9), np.nan) for h in (0, 1)}
    foot = {h: np.zeros(n) for h in (0, 1)}
    passes, stop, nb = np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64)
    gone = np.zeros((NS, n), bool)
    status = {"no sighting": 0, "n_between differs from the pack's": 0}
    for seq, idx in sorted(by.items()):
        rows = [int(rs[i]["row"]) for i in idx]
        z = np.load(P["walk"](seq))
        if "row" in z.files and [int(x) for x in z["row"]] != rows:
            raise SystemExit(f"{seq}: the walk's rows are not these rows")
        for h in (0, 1):
            u_ab[h][idx] = z[f"B/pair/{h}/u_ab"]
            foot[h][idx] = z[f"B/pair/{h}/has_foot"]
        passes[idx], stop[idx] = z["B/passes"], z["B/stop"]
        pk, res = np.load(P["packs"](seq)), np.load(P["passes"](seq))
        for what, zz in (("pack", pk), ("passes", res)):
            if [int(x) for x in zz["row"]] != rows:
                raise SystemExit(f"{seq}: the {what}' rows are not these rows")
        U = adt.Unit(seq)
        tracks = _Once(WT.SavedTracks(P["tracks"](seq), U.adt_mask))
        store = SimpleNamespace(jpeg=dict.fromkeys(U.kept, b""))
        for j, i in enumerate(idx):
            r = rs[i]
            t = int(r["t"])
            nb[i] = len(WT.frames_between(U.kept, int(r["L"]), t))
            status["n_between differs from the pack's"] += int(nb[i] != int(pk["n_between"][j]))
            sighting = adt.help_for(U, r, sighting=True).need("sighting", "the watch")
            if sighting is None:
                status["no sighting"] += 1
            T, X = {}, {}
            for q in range(NS):                    # the pass each threshold's latest sighting was judged by
                f = int(pk["latest/frame"][j, q])
                if f < 0:
                    continue
                if f in T and not (_same(T[f], res["T"][j, q]) and _same(X[f], res["place"][j, q])):
                    raise SystemExit(f"{seq} row {rows[j]}: two passes saved for one frame pair")
                T[f], X[f] = res["T"][j, q], res["place"][j, q]
            pos = SavedPositions(T, X, name="arm 6P's saved passes",
                                 declared={"source": "saved: arm 6P's two-view passes (the reading's)"})
            W = WT.Watch(tracks, jpeg_of=_no_picture, positions=pos, stride=cfg.watch_stride)
            for q, th in enumerate(WT.S_GRID):
                gone[q, i] = W.watch_pair(store, sighting, t, U.camera, float(th)).gone
        del U, tracks
    ev = Evidence([adt.query_id(r) for r in rs], [r["unit"] for r in rs], nb, u_ab, foot, gone, passes, stop,
                  source={"stride": cfg.watch_stride, "files": {k: str(p("<seq>")) for k, p in P.items()},
                          "checks": status})
    return cap_walk(ev, cfg.walk_cap)


def _no_picture(frame: int) -> bytes:
    return b""                         # saved tracks and saved passes read no picture


def _same(a, b) -> bool:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


class _Once:
    """A tracker that replays a given track once: the watch is asked at each threshold of its grid, and a saved
    track's answer does not change between them."""

    def __init__(self, tracker):
        self.tracker, self.name, self.ident, self._memo = tracker, tracker.name, tracker.ident, {}

    def track(self, frames, jpegs, starts):
        key = (tuple(int(f) for f in frames), tuple(id(s) for s in starts))
        if key not in self._memo:
            self._memo = {key: self.tracker.track(frames, jpegs, starts)}
        return self._memo[key]


# -- parity ------------------------------------------------------------------------------------------------------------

def parity(name: str, cals: str | Path | None = None, watch_cals: str | Path | None = None,
           calls_file: str | Path | None = None) -> dict:
    """The configuration's calls on every development row from the saved outputs, scored by the instrument and
    checked against the reading's J and per-row calls (and the records' points against a fit on the same evidence)."""
    from percept.views import config as CF, run as RUN
    cfg = CF.get(name)
    if name not in READING:
        raise SystemExit(f"no reading to check the {name} configuration against: one of {', '.join(READING)}")
    missing = missing_saved(cfg)
    if missing:
        return {"configuration": name, "skipped": "the saved development outputs are not here", "missing": missing}
    pins = check_pins(cfg)
    ev = saved_development(cfg)
    C, Wc = CF.load_calibrations(cfg, cals, watch_cals)
    got = calls(ev, C, Wc, cfg.k, cfg.replay_limit)
    sc = RUN.score_adt(got)
    exp = READING[name]
    fc, fw = fit(ev, "parity")
    have, fitted = points(C, Wc), points(fc, fw)
    checks = {
        "pins": {k: v["equal"] for k, v in pins.items()},
        "J equals the reading's": {"got": sc["J"], "reading": exp["J_w1"], "tol": J_TOL,
                                   "equal": abs(sc["J"] - exp["J_w1"]) <= J_TOL},
        "the records' points equal a fit on this evidence": {"records": have, "fit": fitted, "equal": have == fitted},
        "evidence": ev.source.get("checks", {}) | {"rows_cut_by_the_cap": ev.source.get("rows_cut_by_the_cap")}}
    for key in ("removed_called_gone_w1", "covered_called_gone_w1"):
        if key in exp:
            v = sc[key.replace("_w1", "")]
            checks[f"{key} equals the reading's"] = {"got": v, "reading": exp[key], "equal": abs(v - exp[key]) <= J_TOL}
    d = calls_digest([g["gone"] for g in got])
    checks["per-row calls equal the reading's"] = {"of": len(got), "digest": d, "reading": CALLS_DIGEST[name],
                                                   "equal": d == CALLS_DIGEST[name]}
    if calls_file is not None:              # a record of the reading's calls by row: how many differ, and where
        ref = json.loads(Path(calls_file).read_text())["arms"][exp["calls_arm"]]
        rs = adt.rows()
        diff = [g["query"] for g, r in zip(got, rs) if ref[f"{r['seq']}/{int(r['row'])}"]["gone"] != g["gone"]]
        rdiff = [g["query"] for g, r in zip(got, rs) if ref[f"{r['seq']}/{int(r['row'])}"]["basis"] != g["basis"]]
        checks["per-row calls equal the record's"] = {"file": str(calls_file), "arm": exp["calls_arm"], "of": len(got),
                                                      "differing": len(diff), "routes_differing": len(rdiff),
                                                      "first_differing": diff[:5], "equal": not diff and not rdiff}
    routes: dict = {}
    for g in got:
        routes[g["basis"]] = routes.get(g["basis"], 0) + 1
    must = [checks["J equals the reading's"]["equal"], all(checks["pins"].values())] + [
        v["equal"] for k, v in checks.items() if k.endswith(("equals the reading's", "equal the reading's",
                                                             "equal the record's"))
    ] + [checks["the records' points equal a fit on this evidence"]["equal"]]
    return {"configuration": name, "settings": dataclasses.asdict(cfg), "reading": exp["from"],
            "J_w1": sc["J"], "removed_called_gone_w1": sc["removed_called_gone"],
            "covered_called_gone_w1": sc["covered_called_gone"], "rows": sc["rows"], "routes": routes,
            "checks": checks, "passed": bool(all(must))}


def write_calibrations(name: str, out: str | Path | None = None) -> dict:
    """The configuration's comparison record fitted on its saved development evidence, written to the records folder
    (or `out`); the watch's record is checked against the same fit and written only where absent."""
    from percept.views import config as CF
    cfg = CF.get(name)
    missing = missing_saved(cfg)
    if missing:
        raise SystemExit(f"no evidence to fit the {name} configuration on: {missing[0]} is not here (the evidence "
                         "of your own development rows is not yet collected by the package)")
    ev = saved_development(cfg)
    what = (f"own positions, the {name} configuration: walk B's saved evidence at cap {cfg.walk_cap} and arm 6P at "
            f"stride {cfg.watch_stride} (percept.views.evidence.saved_development)")
    cals, wcals = fit(ev, what)
    path = Path(out) if out is not None else adt.records_dir() / cfg.cals
    path.write_text(json.dumps(cals, indent=1))
    wpath = adt.records_dir() / cfg.watch_cals
    if wpath.exists():
        have = json.loads(wpath.read_text())
        if points(cals, have) != points(cals, wcals):
            raise SystemExit(f"{wpath.name} holds other thresholds than a fit on this evidence: left as it is")
    else:
        wpath.write_text(json.dumps(wcals, indent=1))
    return {"cals": str(path), "watch_cals": str(wpath), "points": points(cals, wcals)}


def main(argv: list[str] | None = None) -> None:
    import argparse
    from percept.views import config as CF
    ap = argparse.ArgumentParser(prog="python -m percept.views parity",
                                 description="the configuration's calls from the saved development evidence, "
                                             "checked against the reading's (card-free)")
    ap.add_argument("--configuration", default=CF.DEFAULT, choices=sorted(READING))
    ap.add_argument("--cals", default=None)
    ap.add_argument("--watch-cals", dest="watch_cals", default=None)
    ap.add_argument("--calls", default=None, help="a record of the reading's calls by row (S6's calls.json form), "
                                                  "to count and name differing rows; the digest is checked always")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    got = parity(a.configuration, a.cals, a.watch_cals, a.calls)
    text = json.dumps(got, indent=1, default=float)
    if a.out:
        Path(a.out).write_text(text)
    if "skipped" in got:
        print(f"parity {a.configuration}: skipped, {got['skipped']} ({got['missing'][0]})")
        return
    rc = got["checks"]["per-row calls equal the reading's"]
    print(f"parity {a.configuration}: J {got['J_w1']:.5f} (the reading's {READING[a.configuration]['J_w1']:.5f}); "
          f"removed called gone {got['removed_called_gone_w1']:.3f}, covered {got['covered_called_gone_w1']:.3f}; "
          f"the calls on all {rc['of']} rows {'equal' if rc['equal'] else 'DIFFER FROM'} the reading's; "
          f"{'PASSED' if got['passed'] else 'FAILED'}")
    if not got["passed"]:
        print(text, file=sys.stderr)
        raise SystemExit(1)
