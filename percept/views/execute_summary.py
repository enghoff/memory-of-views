"""What the execution shows (docs/memory-of-views.md, sections 6, 8 and 9): `execute.py`'s outputs held to the replay
row for row, the costs it measured, and the numbers S0 reports.

    python -m percept.views.execute_summary [--exec runs/views/exec] [--out experiments/views_parity_execution.json]

The acceptance rule is on calls: for each configuration the executed program's calls, at the operating points the
studies' evidence fits (the replay's), are compared with the studies' calls; the w1-weighted shares of removed and of
covered rows whose call differs are summed, and that sum bounds how far J can have moved. P4's agreements (cosines,
depth differences, the lifted place) are diagnostics. P6 compares the answers on stores this program wrote with those
on the imported stores, on the same six sequences, by the rule fixed in the design.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from percept.views import adt, adt_saved as SV, score as SC
from percept.views import parity as PR
from percept.views.execute import _iou, p6_sequences

EXEC = adt.ROOT / "runs" / "views" / "exec"
SRC = ("pair", "oneview")
CONFIGS = {f"{lk}+{s}": (lk, s, False) for lk in PR.LOOKUPS for s in SRC} | {
    f"place+routed+{s}": ("place", s, True) for s in SRC}
SYSTEM = "place+pair"
BOUND = 0.01                 # S0's target: the executed program within 0.01 J of the studies
P6_SAME_VIEW, P6_SAME_CALL = 0.90, 0.96


def load(folders: tuple, rs: list[dict]) -> tuple[dict, dict]:
    """The per-row columns of one or more passes' files, in the rows' order; and everything else by name."""
    cols, rest = {}, {}
    for s in sorted({r["seq"] for r in rs}):
        n = sum(r["seq"] == s for r in rs)
        for folder in folders:
            z = np.load(Path(folder) / f"{s}.npz")
            if [int(x) for x in z["row"]] != [int(r["row"]) for r in rs if r["seq"] == s]:
                raise ValueError(f"{s}: {folder} does not hold these rows")
            for k in z.files:
                per_row = k != "row" and not k.startswith(("p4/", "cost/rule", "cost/oneview", "cost/pair")) \
                    and z[k].ndim >= 1 and len(z[k]) == n and k not in ("card",)
                (cols if per_row else rest).setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in cols.items()}, rest


def routed(C: dict, lk: str, s: str, on: bool) -> tuple[dict, dict]:
    u = {h: C[f"{lk}/{s}/{h}/u_ab"] for h in (0, 1)}
    hf = {h: C[f"{lk}/{s}/{h}/has_foot"] for h in (0, 1)}
    if on:
        seen = C["place/status"] == PR.adt_status("seen elsewhere")
        u = {h: np.where(seen[:, None], 1.0, u[h]) for h in (0, 1)}
        hf = {h: np.where(seen, 1.0, hf[h]) for h in (0, 1)}
    return u, hf


def calls_at(C: dict, cfg: tuple, points: dict, fold: np.ndarray) -> np.ndarray:
    """Each row's call from evidence C at fixed operating points: the point of the half that did not hold the row."""
    u, hf = routed(C, *cfg)
    out = np.zeros(len(fold), bool)
    for f in (0, 1):
        m = fold != f
        out[m] = SC.grid_candidates(u[f], hf[f])[points[f]][m]
    return out


def returns_the_thing(rs: list[dict], cols: dict) -> dict:
    """Scoring truth, read here only: whether the retrieved box is on the thing by ADT's instance map.
    `cols` names several sets of columns; returns {(name, lookup): rows}."""
    out, n = {(k, lk): np.zeros(len(rs), bool) for k in cols for lk in PR.LOOKUPS}, 0
    for seq in sorted({r["seq"] for r in rs}):
        U = adt.Unit(seq)
        for r in (r for r in rs if r["seq"] == seq):
            for (k, lk), o in out.items():
                C = cols[k]
                if C[f"{lk}/entry"][n] >= 0:
                    o[n] = U.is_thing(int(C[f"{lk}/frame"][n]), C[f"{lk}/box"][n], int(r["uid"]))
            n += 1
    return out


def by_label(mask: np.ndarray, sc) -> dict:
    out = {"rows": int(mask.sum()), "of": len(mask), "share": float(mask.mean())}
    for k, v in SC.LABELS.items():
        out[f"w1_share_{k}"] = float(sc.w1[mask & (sc.label == v)].sum() / sc.w1[sc.label == v].sum())
    return out


def basis(C: dict, lk: str) -> dict:
    st, hm, view = C[f"{lk}/status"], C[f"{lk}/has_mask"], C[f"{lk}/entry"] >= 0
    foot = C[f"{lk}/pair/0/has_foot"] > 0
    out = {"a view retrieved": int(view.sum()), "comparison read (pair)": int((view & hm & foot).sum()),
           "fallback: no mask for the region": int((view & ~hm).sum()),
           "fallback: no footprint or lift (pair)": int((view & hm & ~foot).sum())}
    return out | {f"fallback: {k}": int((st == PR.STATUS.index(k)).sum()) for k in PR.STATUS[2:]}


def stats(x, unit: str) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "median": float(np.median(x)), "mean": float(x.mean()), "p95": float(np.percentile(x, 95)),
            "max": float(x.max()), "min": float(x.min()), "unit": unit}


def compare(rs: list[dict], sc, E: dict, R: dict, points: dict, Wb, U: int) -> dict:
    """The executed columns E against the reference columns R on the same rows."""
    res = {"lookup": {}, "evidence": {}, "calls": {}}
    for lk in PR.LOOKUPS:
        res["lookup"][lk] = {"rows_with_a_view": int((R[f"{lk}/entry"] >= 0).sum()),
                             "same_entry": int((E[f"{lk}/entry"] == R[f"{lk}/entry"]).sum()),
                             "different_entry": int((E[f"{lk}/entry"] != R[f"{lk}/entry"]).sum()),
                             "same_path": int((E[f"{lk}/status"] == R[f"{lk}/status"]).sum()), "of": len(rs)}
        for s in SRC:
            for h in (0, 1):
                a, b = E[f"{lk}/{s}/{h}/u_ab"], R[f"{lk}/{s}/{h}/u_ab"]
                d = np.abs(np.where(np.isnan(a) | np.isnan(b), 0.0, a - b)).max(1)
                res["evidence"][f"{lk}+{s}/half{h}"] = PR.same(a, b, 1e-9) | {
                    "rows_differing_by_more_than_0.01": int((d > 0.01).sum()),
                    "has_foot_differs": int((E[f"{lk}/{s}/{h}/has_foot"] != R[f"{lk}/{s}/{h}/has_foot"]).sum())}
    for name, cfg in CONFIGS.items():
        mine, theirs = calls_at(E, cfg, points[name], sc.fold), calls_at(R, cfg, points[name], sc.fold)
        ch = PR.changed_calls(mine, theirs, sc.label, sc.w1)
        res["calls"][name] = ch | {"agree_share": float((mine == theirs).mean()),
                                   "executed": SC.J_calls(mine, sc.unit, sc.label, sc.w1, U, Wb),
                                   "reference": SC.J_calls(theirs, sc.unit, sc.label, sc.w1, U, Wb),
                                   "executed_unweighted": SC.J_calls(mine, sc.unit, sc.label, np.ones(len(mine)), U, Wb),
                                   "within_bound": bool(ch["bound_on_J"] <= BOUND),
                                   "rows_differing": [
                                       {"seq": rs[i]["seq"], "row": int(rs[i]["row"]), "label": int(sc.label[i]),
                                        "same_entry": bool(E[f"{cfg[0]}/entry"][i] == R[f"{cfg[0]}/entry"][i]),
                                        "has_mask": bool(E[f"{cfg[0]}/has_mask"][i])}
                                       for i in np.flatnonzero(mine != theirs)]}
    return res


def cmd(a) -> None:
    rs = adt.rows()
    sc = adt.scoring(rs)
    U = len(sc.unit_names)
    Wb = SC.boot_weights(U, SC.B, 0)
    ex = Path(a.exec)
    R = PR.load_replay(rs)
    # the studies' operating points: fitted on the replay's evidence (equal to the studies'), each configuration
    points = {}
    for name, cfg in CONFIGS.items():
        arm = SC.grid_arm(*routed(R, *cfg), sc.unit, sc.label, sc.fold, sc.w1, U)
        points[name] = {f: arm.points[f]["q"] for f in (0, 1)}
    E, rest = load((ex / "first", ex / "second"), rs)
    res = {"rows": len(rs), "what": "execution: the program's own models run from frames on imported stores (the photo's "
           "vector, both lookups, the place lifted with its own one-view depth, the pair, one view's depth), held to "
           "the replay, which equals the studies (docs/memory-of-views.md, section 6)",
           "operating_points": "the studies': fitted on the replay's evidence, w1, each half read by the other's",
           "bound_required": BOUND}
    res |= compare(rs, sc, E, R, points, Wb, U)
    res["pass"] = all(v["within_bound"] for v in res["calls"].values())
    # the cross-fitted protocol on the executed evidence itself (points refitted): fitted analysis
    res["refitted"] = {}
    for name, cfg in CONFIGS.items():
        arm = SC.grid_arm(*routed(E, *cfg), sc.unit, sc.label, sc.fold, sc.w1, U)
        res["refitted"][name] = {"J_w1": arm.J(), "ci": arm.ci(Wb), "called": arm.called(),
                                 "points": {h: SC.operating_point(arm, h) for h in (0, 1)}}
    # P4 diagnostics
    z = np.load(ex / "photos.npz")
    saved = SV.photo_vectors()
    cos = [float(np.dot(v.astype(np.float32), saved[k].astype(np.float32)) /
                 (np.linalg.norm(v.astype(np.float32)) * np.linalg.norm(saved[k].astype(np.float32))))
           for k, v in zip(z["keys"], z["box"]) if str(k) in saved]
    wp = {s: SV.w_places(s) for s in adt.sequences()}
    Xw = np.array([np.full(3, np.nan) if (p := wp[r["seq"]].get(int(r["row"]))) is None else p for r in rs], float)
    want = np.isfinite(Xw).all(1)
    got = np.isfinite(E["place/X"]).all(1)
    res["P4"] = {"photo_vectors_cosine_with_saved": stats(cos, "cosine, 1 = identical") | {"photos": len(z["keys"])},
                 "stored_vectors_made_again_cosine": stats(np.concatenate(rest["p4/d3_cos"]), "cosine, 1 = identical"),
                 "oneview_depth_against_study_w": stats(np.concatenate(rest["p4/oneview_max_rel"]),
                                                        "largest relative depth difference in a map"),
                 "pair_depth_against_study_w": stats(np.concatenate(rest["p4/pair_max_rel"]),
                                                     "largest relative depth difference in a map"),
                 "place_against_study_w": stats(np.linalg.norm(E["place/X"] - Xw, axis=1)[got & want], "metres") | {
                     "lifted_here_not_there": int((got & ~want).sum()), "lifted_there_not_here": int((~got & want).sum())}}
    # costs
    cards = [json.loads(str(c)) for c in rest["card"]]
    peak, alloc = {}, {}
    for c in cards:
        k = "second pass (the pair)" if "pair" in c else "first pass (D3 and one view's depth loaded together)"
        peak[k] = max(peak.get(k, 0.0), c.get("peak_reserved_gb", 0.0))
        alloc[k] = max(alloc.get(k, 0.0), c.get("peak_allocated_gb", 0.0))
    # (iii) the lookup's time against the store's length: the rows of each sequence share its store
    n_seq = [sum(r["seq"] == q for r in rs) for q in sorted({r["seq"] for r in rs})]
    entries = np.repeat(np.array([int(x) for x in rest["store_entries"]]), n_seq)
    edges = [(0, 4000), (4000, 6000), (6000, 8000), (8000, 10 ** 9)]
    by_len = {f"{a} to {b} entries" if b < 10 ** 9 else f"{a} entries or more": {
        "rows": int(((entries >= a) & (entries < b)).sum())} | {
        lk: float(np.median(E[f"cost/{lk}/lookup_s"][(entries >= a) & (entries < b)])) for lk in PR.LOOKUPS}
        for a, b in edges}
    res["costs"] = {"card": cards[0].get("card"), "what": "seconds of one run of each part, the card otherwise idle",
                    "photo_vector": stats(z["seconds"], "s a photo"),
                    "lookup_window": stats(E["cost/window/lookup_s"], "s a query"),
                    "lookup_place": stats(E["cost/place/lookup_s"], "s a query (without the sighting's depth)"),
                    "store_entries_a_sequence": stats(rest["store_entries"], "entries"),
                    "oneview_depth": stats(np.concatenate(rest["cost/oneview_s"]), "s a view"),
                    "pair": stats(np.concatenate(rest["cost/pair_s"]), "s a pair of views"),
                    "rule": stats(np.concatenate(rest["cost/rule_s"]), "s a comparison read"),
                    "peak_card_memory_reserved_gb": peak, "peak_card_memory_allocated_gb": alloc,
                    "lookup_median_seconds_by_store_length": by_len,
                    "note": "the two passes ran one after the other in two environments: no run held every model on "
                            "the card at once, and no answer was timed whole"}
    wr = sorted((ex / "p6" / "write").glob("*.json")) if (ex / "p6" / "write").exists() else []
    if wr:
        W = [json.loads(p.read_text()) for p in wr]
        tot = lambda k: float(np.average([w["seconds_a_kept_frame"][k]["mean"] for w in W],            # noqa: E731
                                         weights=[w["kept_frames"] for w in W]))
        kf, vs = sum(w["kept_frames"] for w in W), sum(w["video_seconds"] for w in W)
        per = {k: tot(k) for k in ("proposer", "descriptor", "store")}
        res["costs"]["write"] = {
            "sequences": len(W), "kept_frames": kf, "seconds_a_kept_frame": per | {"total": sum(per.values())},
            "card_seconds_a_second_of_video": sum(per.values()) * kf / vs, "regions_a_kept_frame": float(
                np.average([w["regions_a_frame"] for w in W], weights=[w["kept_frames"] for w in W])),
            "store_bytes_a_second_of_video": {k: sum(w["bytes"][k] for w in W) / vs for k in W[0]["bytes"]},
            "peak_card_memory_reserved_gb": max(w.get("peak_reserved_gb", 0.0) for w in W), "card": W[0].get("card"),
            "peak_card_memory_allocated_gb": max(w.get("peak_allocated_gb", 0.0) for w in W),
            "study_j_regions_made_again": {"iou_0.9": float(np.average(
                [w["made_again_iou_0.9"] for w in W], weights=[w["study_j_regions_on_these_frames"] for w in W])),
                "iou_0.5": float(np.average([w["made_again_iou_0.5"] for w in W],
                                            weights=[w["study_j_regions_on_these_frames"] for w in W]))}}
    # the numbers S0 reports, from the executed program
    res["numbers"] = {}
    thing = returns_the_thing(rs, {"E": E})
    for lk in PR.LOOKUPS:
        res["numbers"][lk] = {"lookup_returns_the_thing": by_label(thing[("E", lk)], sc), "basis": basis(E, lk)}
    res["numbers"]["place"]["basis"]["rows the seen-elsewhere rule would route (comparator only)"] = int(
        (E["place/status"] == PR.adt_status("seen elsewhere")).sum())
    res["numbers"]["system_path"] = {"configuration": SYSTEM} | res["calls"][SYSTEM]["executed"] | {
        "comparator_one_view": res["calls"]["place+oneview"]["executed"],
        "rows_decided_by_a_fixed_call": by_label(~((E["place/entry"] >= 0) & E["place/has_mask"]
                                                   & (E["place/pair/0/has_foot"] > 0)), sc)}
    # P6: the self-written stores
    p6 = ex / "p6"
    seqs = p6_sequences()
    if all((p6 / d / f"{s}.npz").exists() for s in seqs for d in ("first", "second")):
        keep = np.array([r["seq"] in seqs for r in rs])
        rs6 = [r for r in rs if r["seq"] in seqs]
        E6, _ = load((p6 / "first", p6 / "second"), rs6)
        Ei = {k: v[keep] for k, v in E.items()}
        import dataclasses
        sc6 = dataclasses.replace(sc, **{k: getattr(sc, k)[keep] for k in ("label", "unit", "fold", "w1", "gap_s", "area_px")},
                                  ident=[i for i, m in zip(sc.ident, keep) if m])
        out = {"sequences": seqs, "rows": len(rs6), "seed": "execute.P6_SEED", "rule": {
            "same_view": f"the same kept frame with box overlap 0.9 or more on at least {P6_SAME_VIEW:.0%} of rows with a view",
            "same_call": f"calls agree on at least {P6_SAME_CALL:.0%} of rows"}, "lookups": {}, "calls": {}}
        thing6 = returns_the_thing(rs6, {"written": E6, "imported": Ei})
        for lk in PR.LOOKUPS:
            view = Ei[f"{lk}/entry"] >= 0
            both = view & (E6[f"{lk}/entry"] >= 0)
            iou = np.array([_iou(Ei[f"{lk}/box"][i:i + 1], E6[f"{lk}/box"][i:i + 1])[0, 0] if both[i] else 0.0
                            for i in range(len(rs6))])
            ok = both & (Ei[f"{lk}/frame"] == E6[f"{lk}/frame"]) & (iou >= 0.9)
            out["lookups"][lk] = {"rows_with_a_view_imported": int(view.sum()), "rows_with_a_view_written": int(
                (E6[f"{lk}/entry"] >= 0).sum()), "same_view": int(ok.sum()), "same_view_share": float(ok.sum() / max(view.sum(), 1)),
                "same_kept_frame": int((both & (Ei[f"{lk}/frame"] == E6[f"{lk}/frame"])).sum()),
                "returns_the_thing_written": int(thing6[("written", lk)].sum()),
                "returns_the_thing_imported": int(thing6[("imported", lk)].sum()),
                "no_mask_written": int(((E6[f"{lk}/entry"] >= 0) & ~E6[f"{lk}/has_mask"]).sum()),
                "no_mask_imported": int((view & ~Ei[f"{lk}/has_mask"]).sum()),
                "rows_removed": int((sc6.label == SC.REMOVED).sum()), "rows_covered": int((sc6.label == SC.COVERED).sum())}
        for name, cfg in CONFIGS.items():
            mine, theirs = calls_at(E6, cfg, points[name], sc6.fold), calls_at(Ei, cfg, points[name], sc6.fold)
            d = mine != theirs
            out["calls"][name] = {"agree_share": float((~d).mean()), "differ": int(d.sum()),
                                  "differ_removed": int((d & (sc6.label == 0)).sum()),
                                  "differ_covered": int((d & (sc6.label == 1)).sum()),
                                  "gone_written": int(mine.sum()), "gone_imported": int(theirs.sum()),
                                  "weighted_share_differing": PR.changed_calls(mine, theirs, sc6.label, sc6.w1)[
                                      "weighted_share"],            # w1 within these rows, by label
                                  "rows_differing": [
                                      {"seq": rs6[i]["seq"], "row": int(rs6[i]["row"]), "label": int(sc6.label[i]),
                                       "same_kept_frame": bool(E6[f"{cfg[0]}/frame"][i] == Ei[f"{cfg[0]}/frame"][i]),
                                       "imported_had_mask": bool(Ei[f"{cfg[0]}/has_mask"][i])}
                                      for i in np.flatnonzero(d)],
                                  "written": SC.J_calls(mine, sc6.unit, sc6.label, sc6.w1, U),
                                  "imported": SC.J_calls(theirs, sc6.unit, sc6.label, sc6.w1, U)}
        out["pass"] = bool(out["lookups"]["place"]["same_view_share"] >= P6_SAME_VIEW
                           and out["calls"][SYSTEM]["agree_share"] >= P6_SAME_CALL)
        out["pass_every_configuration"] = bool(
            all(v["same_view_share"] >= P6_SAME_VIEW for v in out["lookups"].values())
            and all(v["agree_share"] >= P6_SAME_CALL for v in out["calls"].values()))
        res["P6"] = out
    Path(a.out).write_text(json.dumps(res, indent=1, default=float))
    print("pass", res["pass"], "| lookups", json.dumps(res["lookup"]))
    for name, v in res["calls"].items():
        print(f"{name:22s} calls differing {v['rows']:4d}  bound on J {v['bound_on_J']:.4f}  J executed "
              f"{v['executed']['J']:.4f}  reference {v['reference']['J']:.4f}  refitted {res['refitted'][name]['J_w1']:.4f}")
    print(json.dumps({k: res[k] for k in ("P4", "costs", "numbers") if k in res}, indent=None, default=float)[:6000])
    if "P6" in res:
        print("P6", json.dumps(res["P6"], default=float)[:3000])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--exec", default=str(EXEC))
    ap.add_argument("--out", default=str(adt.RECORDS / "views_parity_execution.json"))
    cmd(ap.parse_args())


if __name__ == "__main__":
    main()
