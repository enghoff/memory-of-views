"""Parity of the memory of views with studies J2 and W on Aria Digital Twin's development rows
(docs/memory-of-views.md, section 6).

    python -m percept.views.parity replay  [--workers 4] [--only SEQ,...]    # processors: every row, both lookups
    python -m percept.views.parity summary [--out experiments/views_parity_replay.json]

**Replay** runs the program's own lookup, rule, calibration and scoring on what the studies saved: study J's
stores with store coverage's and W's D3 vectors, the photos' saved vectors, W's saved places, J2's and W's
regenerated masks and W's saved maps. For every row it runs the window lookup (J2's) and the place lookup with
routing recorded (W's), then the comparison on each depth source (the pair, one view's depth, rendered depth) and
the rule under each fitting half's depth scales. One file a sequence under `runs/views/replay/`.

**Summary** holds each stage to the study's own output of that stage, row for row: the lookup's choice against the
selections (P2), the evidence against the feature tables (P3), the cross-fitted protocol's J against the reading
records (P1 on the program's own evidence), and the program's calls against the studies' calls at their operating
points (P5), with the w1-weighted share of removed and of covered rows whose call differs.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from percept.views import adt, adt_saved as SV, score as SC
from percept.views.inputs import Calibration, Query
from percept.views.rule import NAB, from_reconstruction
from percept.views.system import MemoryOfViews, PlaceLookup, WindowLookup
from percept.views.twoview import SavedMaps

OUT = adt.ROOT / "runs" / "views" / "replay"
SOURCES = ("pair", "oneview", "rendered")
SCALE_KEY = {"pair": "G1M", "oneview": "G0", "rendered": None}
LOOKUPS = ("window", "place")
MASK_HOME = {"window": SV.J2_HOME, "place": SV.W_HOME}
# the studies' arms each (lookup, source) reproduces
ARM = {("window", "pair"): "PD3", ("window", "oneview"): "G0D3", ("window", "rendered"): "RD3",
       ("place", "pair"): "PW", ("place", "oneview"): "G0W", ("place", "rendered"): "RW"}
STATUS = ("view", "seen elsewhere", "no photo", "no window", "no candidate", "no place")


def replay_sequence(seq: str) -> dict:
    U = adt.Unit(seq)
    rs = [r for r in adt.rows() if r["seq"] == seq]
    qv, places, maps, scales = SV.photo_vectors(), SV.w_places(seq), SV.Maps(seq), SV.scales()
    folds = adt.unit_folds()
    store = SV.import_store(U)
    src = {"pair": SavedMaps("pair", pair=maps.pair), "oneview": SavedMaps("oneview", single=maps.single),
           "rendered": SavedMaps("rendered", single=U.rendered)}
    n = len(rs)
    out = {"row": np.array([int(r["row"]) for r in rs])}
    for lk in LOOKUPS:
        SV.import_masks(store, MASK_HOME[lk], seq)
        lookup = WindowLookup() if lk == "window" else PlaceLookup(
            routing=True, place_of=lambda q, _p=places: _p[int(q.id.rsplit("|", 1)[1])],
            place_source="imported: study W's prep")
        M = MemoryOfViews(None, lookup, src["pair"])
        entry, frame, status = np.full(n, -1, np.int64), np.full(n, -1, np.int64), np.zeros(n, np.int64)
        else_entry, has_mask = np.full(n, -1, np.int64), np.zeros(n, bool)
        ev = {(s, h): (np.full((n, NAB), np.nan), np.zeros(n)) for s in SOURCES for h in (0, 1)}
        for i, r in enumerate(rs):
            q = Query(adt.query_id(r), None, U.frame(int(r["t"])), U.camera)
            hp = adt.help_for(U, r, window=lk == "window", sighting=lk == "place", poses=True)
            h_read = 1 - folds[r["unit"]]                       # the half whose constants read this row
            cal = Calibration("replay", 1.0, 0, 1.0, lift_scale=scales[h_read]["G0"])
            found = M.retrieve(store, q, hp, cal, qvec=qv.get(SV.photo_key(r)))
            status[i] = STATUS.index(found.status)
            if found.view is None:
                continue
            entry[i], frame[i] = found.view["entry"], found.view["frame"]
            if found.elsewhere is not None:
                else_entry[i] = found.elsewhere["entry"]
            mask = store.mask(found.view["entry"])
            has_mask[i] = mask is not None
            if mask is None:
                continue
            for s in SOURCES:
                M.twoview = src[s]
                rec = M.reconstruct(store, found, q, hp)
                for h in (0, 1):
                    e = from_reconstruction(mask, rec, 1.0 if SCALE_KEY[s] is None else scales[h][SCALE_KEY[s]])
                    ev[(s, h)][0][i], ev[(s, h)][1][i] = e.u_ab, float(e.has_foot)
        out |= {f"{lk}/entry": entry, f"{lk}/frame": frame, f"{lk}/status": status, f"{lk}/else_entry": else_entry,
                f"{lk}/has_mask": has_mask}
        for (s, h), (u, hf) in ev.items():
            out[f"{lk}/{s}/{h}/u_ab"], out[f"{lk}/{s}/{h}/has_foot"] = u, hf
    return out


def _one(seq: str) -> tuple:
    try:
        t0 = time.time()
        got = replay_sequence(seq)
        OUT.mkdir(parents=True, exist_ok=True)
        tmp = OUT / f"{seq}.tmp.npz"
        np.savez_compressed(tmp, **got)
        tmp.replace(OUT / f"{seq}.npz")
        return seq, f"{len(got['row'])} rows {time.time() - t0:.0f} s"
    except BaseException:  # noqa: BLE001 -- reported per sequence; the command then fails
        import traceback
        return seq, "ERROR " + traceback.format_exc(limit=8)


def cmd_replay(a) -> None:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    only = {s for s in (a.only or "").split(",") if s}
    todo = [s for s in adt.sequences() if (not only or s in only) and not (OUT / f"{s}.npz").exists()]
    bad = 0
    if a.workers <= 1:
        results = (_one(s) for s in todo)
    else:
        pp = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn"))
        results = (f.result() for f in as_completed([pp.submit(_one, s) for s in todo]))
    for k, (seq, msg) in enumerate(results):
        bad += msg.startswith("ERROR")
        print(f"{k + 1}/{len(todo)} {seq}: {msg}", flush=True)
    if bad:
        raise SystemExit(f"replay: {bad} sequences failed")


# -- the summary ---------------------------------------------------------------------------------------------------

def load_replay(rs: list[dict]) -> dict:
    cols: dict = {}
    for s in adt.sequences():
        z = np.load(OUT / f"{s}.npz")
        if [int(x) for x in z["row"]] != [int(r["row"]) for r in rs if r["seq"] == s]:
            raise ValueError(f"{s}: the replay's rows are not the rows file's")
        for k in z.files:
            cols.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in cols.items()}


def same(a, b, tol: float) -> dict:
    """How two evidence columns differ: rows where exactly one is NaN, and the largest absolute difference."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    nan = np.isnan(a) != np.isnan(b)
    d = np.abs(np.where(np.isnan(a) | np.isnan(b), 0.0, a - b))
    return {"nan_mismatch": int(nan.sum()), "max_abs": float(d.max()) if d.size else 0.0,
            "ok": bool(not nan.any() and (d.max() if d.size else 0.0) <= tol)}


def changed_calls(mine: np.ndarray, theirs: np.ndarray, label: np.ndarray, w: np.ndarray) -> dict:
    """Rows whose call differs, counted and as the w1-weighted share of each label; the two shares' sum bounds how
    far J can have moved."""
    d = np.asarray(mine, bool) != np.asarray(theirs, bool)
    sh = {n: float(w[d & (label == v)].sum() / w[label == v].sum()) for n, v in SC.LABELS.items()}
    return {"rows": int(d.sum()), "removed": int((d & (label == 0)).sum()), "covered": int((d & (label == 1)).sum()),
            "weighted_share": sh, "bound_on_J": float(sum(sh.values()))}


def cmd_summary(a) -> None:
    rs = adt.rows()
    sc = adt.scoring(rs)
    R = load_replay(rs)
    U = len(sc.unit_names)
    Wb = SC.boot_weights(U, SC.B, 0)
    res = {"rows": len(rs), "what": "replay parity: the program's lookup, rule, calibration and scoring on imported "
           "stores, vectors, places, masks and maps (docs/memory-of-views.md, section 6)"}
    # P2: the lookup's choice
    j2, w = SV.selection(SV.J2_HOME), SV.selection(SV.W_HOME)
    want = np.array([-1 if s.get("D3_win") is None else int(s["D3_win"]["entry"]) for s in j2])
    res["P2_window"] = {"rows_with_a_view": int((want >= 0).sum()), "same_entry": int((R["window/entry"] == want).sum()),
                        "pass": bool((R["window/entry"] == want).all())}
    want = np.array([-1 if s.get("W_sel") is None else int(s["W_sel"]["entry"]) for s in w])
    path = {"elsewhere": "seen elsewhere", "pair": "view", "no query": "no photo", "no place": "no place",
            "no candidate": "no candidate"}
    wstat = np.array([adt_status(path[s["status"]]) for s in w])
    welse = np.array([-1 if not (s.get("W_sel") or {}).get("else") else int(s["W_sel"]["else"]["entry"]) for s in w])
    res["P2_place"] = {"rows_with_a_view": int((want >= 0).sum()), "same_entry": int((R["place/entry"] == want).sum()),
                       "same_path": int((R["place/status"] == wstat).sum()),
                       "same_elsewhere_entry": int((R["place/else_entry"] == welse).sum()),
                       "paths": {k: int((wstat == adt_status(v)).sum()) for k, v in path.items()},
                       "pass": bool((R["place/entry"] == want).all() and (R["place/status"] == wstat).all()
                                    and (R["place/else_entry"] == welse).all())}
    # P3: the evidence, against the studies' feature tables
    # The replay reads W's saved maps. For W's own views the study's table was made from those maps. For J2's views
    # the table made from those maps is W's remake of J2's choice on W's stack (its arms PD3w, G0D3w, RD3w), so
    # that is what the evidence must equal; J2's own table is compared beside it (J2's maps are deleted: its pair
    # and rendered depth are W's bit for bit, its Depth Anything maps came from another run of the same model).
    T = {"window": SV.tables(SV.J2_HOME, rs), "place": SV.tables(SV.W_HOME, rs)}
    res["P3"], res["P3_against_J2s_own_tables"] = {}, {}
    for (lk, s), arm in ARM.items():
        for h in (0, 1):
            tab, name = (T["place"], arm + "w") if lk == "window" else (T[lk], arm)
            u = same(R[f"{lk}/{s}/{h}/u_ab"], tab[h][f"{name}/u_ab"], 1e-9)
            f = bool((R[f"{lk}/{s}/{h}/has_foot"] == tab[h][f"{name}/has_foot"]).all())
            res["P3"][f"{name}/half{h}"] = u | {"has_foot_same": f, "ok": bool(u["ok"] and f)}
            if lk == "window":
                u = same(R[f"{lk}/{s}/{h}/u_ab"], T[lk][h][f"{arm}/u_ab"], 1e-9)
                f = bool((R[f"{lk}/{s}/{h}/has_foot"] == T[lk][h][f"{arm}/has_foot"]).all())
                res["P3_against_J2s_own_tables"][f"{arm}/half{h}"] = u | {"has_foot_same": f}
    res["P3_pass"] = all(v["ok"] for v in res["P3"].values())
    # P1 on the program's own evidence, and P5: its calls against the studies' at their operating points
    seen = R["place/status"] == adt_status("seen elsewhere")
    res["readings"], res["P5_calls"] = {}, {}
    records = {"window": json.loads((adt.RECORDS / "study_j2_reading.json").read_text()),
               "place": json.loads((adt.RECORDS / "study_w_reading.json").read_text())}
    for (lk, s), arm in ARM.items():
        mine = SC.grid_arm({h: R[f"{lk}/{s}/{h}/u_ab"] for h in (0, 1)}, {h: R[f"{lk}/{s}/{h}/has_foot"] for h in (0, 1)},
                           sc.unit, sc.label, sc.fold, sc.w1, U)
        theirs = SC.grid_arm({h: T[lk][h][f"{arm}/u_ab"] for h in (0, 1)}, {h: T[lk][h][f"{arm}/has_foot"] for h in (0, 1)},
                             sc.unit, sc.label, sc.fold, sc.w1, U)
        rec = records[lk]["w1"]["J"][arm]
        res["readings"][arm] = {"configuration": f"{lk}+{s}", "J_w1": mine.J(), "ci": mine.ci(Wb), "record_J_w1": rec["J"],
                                "difference": mine.J() - rec["J"], "called": mine.called(),
                                "points": {h: SC.operating_point(mine, h) for h in (0, 1)}}
        calls = SC.J_calls(mine.calls(), sc.unit, sc.label, sc.w1, U, Wb)
        res["readings"][arm]["program_calls_J_w1"] = calls["J"]
        res["P5_calls"][arm] = changed_calls(mine.calls(), theirs.calls(), sc.label, sc.w1)
    # the routed comparators (W's Ppipe and G0pipe): every seen-elsewhere row called gone, the operating points
    # fitted on those routed calls
    for s, arm in (("pair", "Ppipe"), ("oneview", "G0pipe")):
        u = {h: np.where(seen[:, None], 1.0, R[f"place/{s}/{h}/u_ab"]) for h in (0, 1)}
        hf = {h: np.where(seen, 1.0, R[f"place/{s}/{h}/has_foot"]) for h in (0, 1)}
        mine = SC.grid_arm(u, hf, sc.unit, sc.label, sc.fold, sc.w1, U)
        rec = records["place"]["w1"]["J"][arm]
        res["readings"][arm] = {"configuration": f"place+routed+{s}", "J_w1": mine.J(), "ci": mine.ci(Wb),
                                "record_J_w1": rec["J"], "difference": mine.J() - rec["J"], "called": mine.called(),
                                "points": {h: SC.operating_point(mine, h) for h in (0, 1)},
                                "program_calls_J_w1": SC.J_calls(mine.calls(), sc.unit, sc.label, sc.w1, U)["J"]}
    res["P1_pass"] = all(abs(v["difference"]) <= 1e-9 for v in res["readings"].values())
    res["numbers"] = numbers(rs, sc, R, res["readings"])
    res["P5_pass"] = all(v["rows"] == 0 for v in res["P5_calls"].values())
    res["seen_elsewhere_rows"] = int(seen.sum())
    out = Path(a.out)
    out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in ("P2_window", "P2_place", "P3_pass", "P3_against_J2s_own_tables", "P1_pass",
                                          "P5_pass")}, indent=1))
    for arm, v in res["readings"].items():
        print(f"{arm:6s} {v['configuration']:16s} J {v['J_w1']:.4f}  record {v['record_J_w1']:.4f}  calls differing "
              f"{res['P5_calls'][arm]['rows']}")


def numbers(rs: list[dict], sc, R: dict, readings: dict) -> dict:
    """What S0 reports for each lookup on every row (docs/memory-of-views.md, section 9): how often the lookup
    returns the thing (the returned box on the thing by ADT's instance map: scoring truth, read here only), counted
    and w1-weighted by label, and what each answer rests on."""
    out = {}
    thing = {lk: np.zeros(len(rs), bool) for lk in LOOKUPS}
    n = 0
    for seq in adt.sequences():
        U = adt.Unit(seq)
        box = np.load(SV.J_HOME / "store" / seq / "store.npz")["box"]
        for r in (r for r in rs if r["seq"] == seq):
            for lk in LOOKUPS:
                e = int(R[f"{lk}/entry"][n])
                if e >= 0:
                    thing[lk][n] = U.is_thing(int(R[f"{lk}/frame"][n]), box[e], int(r["uid"]))
            n += 1
    w = sc.w1
    for lk in LOOKUPS:
        st, hm = R[f"{lk}/status"], R[f"{lk}/has_mask"]
        view = R[f"{lk}/entry"] >= 0
        foot = R[f"{lk}/pair/0/has_foot"] > 0
        basis = {"a view retrieved": int(view.sum()), "comparison read (pair)": int((view & hm & foot).sum()),
                 "fallback: no mask for the region": int((view & ~hm).sum()),
                 "fallback: no footprint or lift (pair)": int((view & hm & ~foot).sum())}
        basis |= {f"fallback: {k}": int((st == STATUS.index(k)).sum()) for k in STATUS[2:]}
        if lk == "place":
            basis["rows the seen-elsewhere rule would route (comparator only)"] = int((st == STATUS.index("seen elsewhere")).sum())
        share = {"rows": int(thing[lk].sum()), "of": len(rs), "share": float(thing[lk].mean())}
        share |= {f"w1_share_{k}": float(w[thing[lk] & (sc.label == v)].sum() / w[sc.label == v].sum())
                  for k, v in SC.LABELS.items()}
        share |= {f"rows_{k}": int((thing[lk] & (sc.label == v)).sum()) for k, v in SC.LABELS.items()}
        out[lk] = {"lookup_returns_the_thing": share, "basis": basis}
    return out


def adt_status(name: str) -> int:
    return STATUS.index(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("replay")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", default="")
    p = sub.add_parser("summary")
    p.add_argument("--out", default=str(adt.RECORDS / "views_parity_replay.json"))
    a = ap.parse_args()
    {"replay": cmd_replay, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
