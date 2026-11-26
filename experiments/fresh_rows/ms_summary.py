"""Summarise MultiScan's geometric candidate rows (geo/*.json) by split -> DIR/ms_summary.json and a printout."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
split = {r["scanId"]: (r["split"] or "none") for r in csv.DictReader(open(D / "scans_split.csv"))}
out = {}
allev = []
aligned = {"pairs": 0, "unused": []}               # pairs whose structure failed the alignment check (ms_rows)
for p in sorted((D / "geo").glob("*.json")):
    r = json.load(open(p))
    for pr in r["pairs"]:
        if "events" in pr:
            aligned["pairs"] += 1
        if not pr.get("align", {}).get("ok", True):
            aligned["unused"].append([pr["A"], pr["B"], pr["align"]])
            continue
        for e in pr.get("events", []):
            e = dict(e, room=r["room"], A=pr["A"], B=pr["B"], split=split.get(pr["B"], "none"))
            allev.append(e)


def summ(ev):
    s = {}
    s["things"] = len(ev)
    s["state"] = dict(Counter(e["state"] for e in ev))
    s["sighted_at_L"] = sum(e["L"] is not None for e in ev)
    for k in ("removed", "covered", "occupied", "not_free", "visible"):
        has = [e for e in ev if e.get("frames", {}).get(k)]
        strict = [e for e in has if e.get("strict", {}).get(k, 0) > 0]
        s[k] = {"events": len(has), "rooms": len({e["room"] for e in has}),
                "frames": sum(len(e["frames"][k]) for e in has),
                "events_strict": len(strict), "rooms_strict": len({e["room"] for e in strict}),
                "events_2plus_frames": sum(len(e["frames"][k]) >= 2 for e in has)}
    rem = [e for e in ev if e.get("frames", {}).get("removed")]
    cov = [e for e in ev if e.get("frames", {}).get("covered")]
    s["removed_by_why"] = dict(Counter(e.get("why", "moved") for e in rem))
    s["removed_by_mob"] = dict(Counter(e["mob"] for e in rem))
    s["covered_by_mob"] = dict(Counter(e["mob"] for e in cov))
    s["removed_thin_under_5cm"] = sum(e["thin"] < 0.05 for e in rem)
    s["covered_thin_under_5cm"] = sum(e["thin"] < 0.05 for e in cov)
    s["removed_top_classes"] = Counter(e["label"].rsplit(".", 1)[0] for e in rem).most_common(12)
    s["covered_top_classes"] = Counter(e["label"].rsplit(".", 1)[0] for e in cov).most_common(12)
    s["L_px_median"] = {"removed": float(np.median([e["L_px"] for e in rem])) if rem else None,
                        "covered": float(np.median([e["L_px"] for e in cov])) if cov else None}
    rr = defaultdict(lambda: [0, 0])
    for e in rem:
        rr[e["room"]][0] += 1
    for e in cov:
        rr[e["room"]][1] += 1
    s["rooms_with_both"] = sum(1 for v in rr.values() if v[0] and v[1])
    s["rooms_10plus_each"] = sum(1 for v in rr.values() if v[0] >= 10 and v[1] >= 10)
    # unseen changes, whatever their visibility: gone, or moved over 0.10 m (training material)
    ch = [e for e in ev if e["state"] == "gone" or (e.get("shift") or 0) > 0.10]
    s["unseen_changes"] = {"events": len(ch), "rooms": len({e["room"] for e in ch}),
                           "removed_label": sum(e.get("why") == "absent" for e in ch),
                           "moved_over_0.30m": sum((e.get("shift") or 0) > 0.30 for e in ch),
                           "sighted_at_L": sum(e["L"] is not None for e in ch)}
    return s


for sp in ("train", "val", "test", "all"):
    ev = allev if sp == "all" else [e for e in allev if e["split"] == sp]
    out[sp] = summ(ev)
SPLIT = Path(__file__).with_name("split.json")
if SPLIT.exists():
    grp = json.load(open(SPLIT))
    for g in ("development", "confirmation", "training"):
        rooms = set(grp[g])
        out[g] = summ([e for e in allev if e["room"] in rooms])
        out[g]["n_rooms"] = len(rooms)
        out[g]["n_pairs"] = len({(e["A"], e["B"]) for e in allev if e["room"] in rooms})
out["alignment"] = {"pairs": aligned["pairs"], "unused": len(aligned["unused"]), "unused_pairs": aligned["unused"],
                    "walls_floors_median_m": [[x["walls"], x["floors"]] for x in
                                              (pr.get("align") for g in sorted((D / "geo").glob("*.json"))
                                               for pr in json.load(open(g))["pairs"]) if x]}
print("alignment:", {k: v for k, v in out["alignment"].items() if k != "walls_floors_median_m"})
CENSUS = D / "ms_census.json"
if CENSUS.exists() and SPLIT.exists():
    # out-of-sight changes as training material (the design's table, Codex's design review point 11): a movable thing
    # gone, or moved more than 0.10 m, between consecutive scans, by group
    cen = json.load(open(CENSUS))
    grp = json.load(open(SPLIT))
    where = {r: g for g in ("development", "confirmation", "training") for r in grp[g]}
    bad = {(a, b) for a, b, _ in aligned["unused"]}
    ch = [r for r in cen["rows"] if r["mob"] == "movable" and (r["kind"] == "absent" or (r.get("shift") or 0) > 0.10)
          and (r["A"], r["B"]) not in bad]
    tab = {}
    for g in ("confirmation", "training", "development", "beyond_confirmation"):
        rr = [r for r in ch if (where.get(r["room"]) != "confirmation" if g == "beyond_confirmation"
                                else where.get(r["room"]) == g)]
        tab[g] = {"rooms_with_changes": len({r["room"] for r in rr}), "changes": len(rr),
                  "distinct_things": len({(r["room"], r["label"]) for r in rr}),
                  "gone_or_moved_over_0.30m": sum(r["kind"] == "absent" or r["shift"] > 0.30 for r in rr)}
    out["training_material"] = tab
    # alignment on anchors chosen without looking at their shift (Codex's design review point 10): every thing
    # MultiScan marks fixed, present in both scans, its box centre's shift after alignment
    fx = [r for r in cen["rows"] if r["mob"] == "fixed" and r["kind"] != "absent"]
    per_pair = defaultdict(list)
    for r in fx:
        per_pair[(r["A"], r["B"])].append(r["shift"])
    med = np.array([np.median(v) for v in per_pair.values()])
    allx = np.array([r["shift"] for r in fx])
    out["fixed_anchors"] = {"things": len(allx), "pairs": len(med),
                            "shift_m_percentiles_10_50_90_99": np.percentile(allx, [10, 50, 90, 99]).round(3).tolist(),
                            "share_over_0.10m": round(float((allx > 0.10).mean()), 3),
                            "pair_median_m_percentiles_10_50_90_max": np.percentile(med, [10, 50, 90, 100]).round(3).tolist(),
                            "pairs_median_over_0.05m": int((med > 0.05).sum())}
    dup = 0
    for p in (D / "meta").glob("*.annotations.json"):
        labs = [o["label"] for o in json.load(open(p))["objects"]]
        dup += len(labs) != len(set(labs))
    out["scans_with_duplicate_labels"] = dup
    print("training material:", out["training_material"])
    print("fixed anchors:", out["fixed_anchors"], "scans with duplicate labels:", dup)
json.dump(out, open(D / "ms_summary.json", "w"), indent=1)
for sp, s in out.items():
    if not isinstance(s, dict) or "state" not in s:
        continue
    print(f"== {sp}: things {s['things']}, states {s['state']}, sighted at L {s['sighted_at_L']}")
    for k in ("removed", "covered", "occupied", "not_free", "visible"):
        print("  ", k, s[k])
    for k in ("removed_by_why", "removed_by_mob", "covered_by_mob", "removed_thin_under_5cm", "covered_thin_under_5cm",
              "L_px_median", "rooms_with_both", "rooms_10plus_each", "unseen_changes"):
        print("  ", k, s[k])
    print("   removed classes", s["removed_top_classes"])
    print("   covered classes", s["covered_top_classes"])
