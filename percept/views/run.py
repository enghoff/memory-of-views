"""The memory of views run as a program on Aria Digital Twin's development sequences: one calibration file, a store
written from a sequence's frames, and each row answered from the store, the query and the declared help
(docs/memory-of-views.md, sections 3-5). `python -m percept.views` is its command line.

A calibration is fitted per configuration and per fitting half on labelled development rows under w1; a row is
answered under the calibration its own half did not fit. `models="saved"` answers with what the studies saved (the
photos' vectors, study W's places and maps) and needs no card; `models="live"` runs the program's own models and
needs the environment that holds them (where the pair and the one-view depth live in two environments, as on the studies' card, a
place lookup with the pair runs as `execute.py`'s two passes).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from percept.views import adt, adt_saved as SV, score as SC
from percept.views import parity as PR
from percept.views.execute_summary import CONFIGS, routed
from percept.views.inputs import Calibration
from percept.views.store import Store
from percept.views.system import MemoryOfViews, PlaceLookup, WindowLookup
from percept.views.twoview import SavedMaps

CALIBRATION = adt.RECORDS / "views_calibration.json"
WALK_CAP, WALK_MARGIN_M = 8, 0.15      # step S3's bound walk B (docs/own-positions.md section 11)


# -- calibration ---------------------------------------------------------------------------------------------------

def fit_calibrations(columns: dict | None = None) -> dict:
    """One calibration per configuration and fitting half, under w1, from evidence columns (the replay's by default,
    which equal the studies'): the depth scale (study G2's and G's, imported), the scale the place is lifted with,
    and the rule's operating point fitted on that half's rows."""
    rs = adt.rows()
    sc = adt.scoring(rs)
    C = PR.load_replay(rs) if columns is None else columns
    scales, U = SV.scales(), len(sc.unit_names)
    out = {"what": "the memory of views' calibrations on Aria Digital Twin's development rows: for each configuration, "
           "the operating point fitted on one half of the 26 session units under w1 (the first best on the grid, "
           "margins major); a row is answered under the calibration its own half did not fit",
           "weighting": "w1 (study V's committed overlap weights)", "thresholds": list(SC.THRESHOLDS),
           "evidence": "the replay's (equal to studies J2's and W's)" if columns is None else "supplied",
           "halves": {str(f): [u for u, g in zip(sc.unit_names, [adt.unit_folds()[u] for u in sc.unit_names]) if g == f]
                      for f in (0, 1)}, "configurations": {}}
    for name, cfg in CONFIGS.items():
        arm = SC.grid_arm(*routed(C, *cfg), sc.unit, sc.label, sc.fold, sc.w1, U)
        key = PR.SCALE_KEY[cfg[1]]
        out["configurations"][name] = {
            str(f): SC.operating_point(arm, f) | {
                "depth_scale": float(scales[f][key]), "lift_scale": float(scales[f]["G0"]) if cfg[0] == "place" else None,
                "scales_from": "study G2's (pair) and G's (one view) per-half constants, imported"}
            for f in (0, 1)}
        out["configurations"][name]["J_w1_cross_fitted"] = arm.J()
    return out


def calibration_for(cals: dict, config: str, unit: str) -> Calibration:
    """The calibration a row of session unit `unit` is answered under: the one its own half did not fit."""
    f = 1 - adt.unit_folds()[unit]
    c = cals["configurations"][config][str(f)]
    return Calibration(f"{config}/w1/half{f}", c["depth_scale"], c["margin_index"], c["threshold"],
                       f"half {f} of the development session units, w1", lift_scale=c["lift_scale"],
                       extra={"train_J": c["train_J"]})


# -- writing and answering -----------------------------------------------------------------------------------------

def write_adt(seq: str, out: Path, sam_ckpt: Path | None, device: str = "cuda", limit: int = 0,
              writer: str = "sam3", boxes: int = 50) -> dict:
    """A sequence's store from its kept frames, saved to `out/<sequence>.npz`: SAM 3's detector at `boxes` a kept
    frame (`sam3`, the default; docs/store-proposals.md) or SAM 2.1's automatic masks (`sam21`), and D3."""
    from percept.views.descriptor import D3
    from percept.views.execute import write_sequence
    from percept.views.proposer import make
    sam = make(writer, device, sam_ckpt, boxes=boxes)
    return write_sequence(seq, sam, D3(device), Path(out), limit)


def answer_adt(seq: str, config: str = "place+pair", rows=None, cals: dict | None = None, models: str = "saved",
               stores: Path | None = None, device: str = "cuda", watch: int | None = None, tracker: str | None = None,
               sam_ckpt: Path | None = None, positions: str = "dataset", watch_cals: dict | None = None,
               configuration=None, evidence: bool = False) -> list[dict]:
    """Every row of one sequence (or those of `rows`) answered: the answer records, in the rows' order. With `watch`
    = k the rule G(k) routes each question between the comparison and the watch (`percept.views.watch`), whose
    `tracker` is SAM 2.1 large on a card (`sam21`, the default, from `sam_ckpt`; or `cached`, its image features kept
    once a kept frame) or saved tracks (`saved`, no card).

    `positions="own"` runs with no dataset position anywhere (live models, `place+pair` only): the lookup is step S3's
    bound walk B on the pair's own poses (near-first 40 s, a cap of 8 kept frames, 0.15 m, the place lifted in each
    pass; docs/own-positions.md section 11), the comparison is given no poses, the watch is arm 6P on the same pair
    (docs/tracker-part.md section 9), and the help carries no poses; `cals` and `watch_cals` must then hold the
    operating points fitted under own positions.

    `configuration` (a name or a `config.Configuration`, `realtime` among them) sets the positions, the walk's cap,
    the watch's stride, the replay limit and G(k) from the record, and the tracker unless one is given; `watch` and
    `positions` are then not read, and the calibrations not given are the configuration's, from the records folder.

    `evidence=True` (an own-positions configuration under G(k)) reads no calibration: each row's record is its
    evidence instead of its answer (`evidence.row_evidence`; docs/rebuilding-rows.md, step 8), the same parts
    run under the configuration's depth scale and no operating point."""
    stride, limit, cap, margin, named, c = 1, None, WALK_CAP, WALK_MARGIN_M, {}, None
    if evidence and (configuration is None or cals is not None or watch_cals is not None):
        raise ValueError("the evidence mode runs a named configuration and reads no calibration")
    if configuration is not None:
        from percept.views import config as CF
        c = CF.get(configuration) if isinstance(configuration, str) else configuration
        if c.positions == "own" and config != "place+pair":
            raise ValueError(f"the {c.name} configuration runs place+pair")
        positions, watch, stride, limit = c.positions, c.k, c.watch_stride, c.replay_limit
        cap, margin = (c.walk_cap if c.walk_cap is not None else WALK_CAP), c.walk_margin_m
        tracker = c.tracker if tracker is None else tracker
        if evidence and tracker != c.tracker:                  # the evidence records the tracker it ran
            c = CF.override(c, tracker=tracker)
        used = {"comparison": "given by the caller" if cals is not None else c.cals,
                "watch": None if watch is None else "given by the caller" if watch_cals is not None else c.watch_cals}
        if evidence:
            used = "none: the evidence mode reads no fitted point"
        else:
            cals = CF.load_record(c, "cals") if cals is None else cals          # only what is needed and not given
            if watch is not None and watch_cals is None:
                watch_cals = CF.load_record(c, "watch_cals")
        named = {"configuration": {"name": c.name, "overridden": list(c.overridden), "calibrations": used} | (
            {"note": "the settings or calibrations differ from the named configuration's, whose calibrations were "
                     "fitted for its own settings"} if c.overridden else {})}
    tracker = "sam21" if tracker is None else tracker
    lk, s, routing = CONFIGS[config]
    if positions not in ("dataset", "own"):
        raise ValueError("positions is 'dataset' or 'own'")
    if positions == "own" and (models != "live" or config != "place+pair" or (not evidence and (
            cals is None or (watch is not None and watch_cals is None)))):
        raise ValueError("own positions run the live place+pair program with calibrations fitted under them")
    if evidence:
        from percept.views import evidence as EV
        if watch is None:
            raise ValueError("the evidence mode runs G(k): the comparison's and the watch's evidence")
        ecal = EV.evidence_calibration(c)
    cals = json.loads(CALIBRATION.read_text()) if cals is None and not evidence else cals
    U = adt.Unit(seq)
    rs = [r for r in adt.rows() if r["seq"] == seq and (rows is None or int(r["row"]) in set(rows))]
    if c is not None and c.positions == "own" and stores is None:
        raise ValueError(f"the {c.name} configuration answers from a store {c.writer} wrote at {c.boxes} boxes, not "
                         f"study J's imported one: write it with `python -m percept.views write {seq} STORES "
                         f"--configuration {c.name}` and give STORES")
    if stores is None:
        store = SV.import_store(U)
        SV.import_masks(store, PR.MASK_HOME[lk], seq)
    else:
        store = Store.load(Path(stores) / f"{seq}.npz")
        if c is not None and c.positions == "own":
            check_writer(store.meta, c)
    if models == "saved":
        maps, places, qv, desc = SV.Maps(seq), SV.w_places(seq), SV.photo_vectors(), None
        tv = SavedMaps("pair", pair=maps.pair) if s == "pair" else SavedMaps("oneview", single=maps.single)
        tv.ident = {"source": "study W's saved maps"}
        lookup = WindowLookup() if lk == "window" else PlaceLookup(
            routing=routing, place_of=lambda q: places[int(q.id.rsplit("|", 1)[1])], place_source="imported: study W's prep")
    elif models == "live":
        from percept.views.descriptor import D3
        from percept.views.twoview import EachViewDepth, MapAnythingPair
        qv, desc = {}, D3(device)
        evd = EachViewDepth(device, local_only=True) if (lk == "place" or s == "oneview") else None
        tv = MapAnythingPair(device) if s == "pair" else evd
        lookup = WindowLookup() if lk == "window" else PlaceLookup(depth_of=evd.depth_of, routing=routing)
    else:
        raise ValueError("models is 'saved' or 'live'")
    own = None
    if positions == "own":
        from percept.views.positions import PairPositions, WalkLookup
        own = PairPositions(tv)
        lookup = WalkLookup(own, cap=cap, r=margin, order="near-first", lift="pass")
    M = MemoryOfViews(desc, lookup, tv, compare_positions=positions == "dataset")
    if watch is not None:
        from percept.views import watch as WT
        tracks = None
        if tracker == "saved" and stride != 1:                 # the tracks made at that stride (card-free)
            from percept.views import evidence as EV
            tracks = EV.saved_paths(stride)["tracks"](seq)
        M = WT.routed_for_adt(M, U, watch, tracker, device, sam_ckpt,
                              positions=None if own is None else PairPositions(tv), stride=stride, limit=limit,
                              tracks=tracks)
        wcals = WT.load_calibration() if watch_cals is None and not evidence else watch_cals
    ph, units, out = adt.photos(), {seq: U}, []
    for r in rs:
        p = ph.get((int(r["uid"]), r["unit"]))
        if p is not None and p["seq"] not in units:
            units[p["seq"]] = adt.Unit(p["seq"], truth=False)
        q = adt.query_of(U, r, adt.photo_of(r, ph, units))
        hp = adt.help_for(U, r, window=lk == "window", sighting=lk == "place" or watch is not None,
                          poses=positions == "dataset")
        if evidence:
            out.append({"seq": seq, "row": int(r["row"]), "unit": r["unit"]} |
                       EV.row_evidence(M, store, q, hp, ecal, qvec=qv.get(SV.photo_key(r)), settings=c) | named)
            continue
        cal = calibration_for(cals, config, r["unit"])
        cal = cal if watch is None else WT.with_watch(cal, wcals, r["unit"])
        ans = M.answer(store, q, hp, cal, qvec=qv.get(SV.photo_key(r)))
        out.append(ans.record() | ({"photo_vector": "imported: store coverage's"} if models == "saved" else {}) | named)
    return out


WRITERS = {"sam3": "SAM 3", "sam21": "SAM 2.1"}       # how each writer's proposer names itself in a store's meta


def check_writer(meta: dict, c) -> None:
    """Refuse a store another writer made than the configuration's (its proposer and, for SAM 3, its boxes a kept
    frame), from the identity the writer recorded in the store."""
    p = (meta or {}).get("proposer") or {}
    name = str(p.get("proposer", ""))
    if not name.startswith(WRITERS[c.writer]) or (c.writer == "sam3" and int(p.get("boxes", -1)) != int(c.boxes)):
        raise ValueError(f"the store was written by {name or 'an unnamed writer'}"
                         f"{'' if 'boxes' not in p else ' at ' + str(p['boxes']) + ' boxes'}; the {c.name} configuration "
                         f"answers from {WRITERS[c.writer]}'s at {c.boxes} boxes (`--writer`/`--boxes` override it)")


def score_adt(answers: list[dict], subset: bool = False) -> dict:
    """The instrument on answer records: J of the calls as supplied, under w1. Every development row must be
    answered once unless `subset`, which scores the rows answered and says so."""
    rs = adt.rows()
    sc = adt.scoring(rs)
    truth = {adt.query_id(r): {"label": int(sc.label[i]), "unit": int(sc.unit[i]), "weight": float(sc.w1[i])}
             for i, r in enumerate(rs)}
    if subset:
        truth = {k: v for k, v in truth.items() if k in {a["query"] for a in answers}}
    got = SC.score_answers([(a["query"], a["gone"]) for a in answers], truth)
    basis: dict = {}
    for a in answers:
        basis[a["basis"]] = basis.get(a["basis"], 0) + 1
    return got | {"basis": basis, "scored": "a subset of the rows: not a reading" if subset else "every development row"}
