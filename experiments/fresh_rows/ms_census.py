"""MultiScan's changes between consecutive scans of a room, from annotations and alignments only.

    python -I ms_census.py DIR      (DIR holds meta/ and scans_split.csv) -> DIR/ms_census.json
"""
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
M = D / "meta"
split = {r["scanId"]: (r["split"] or "none") for r in csv.DictReader(open(D / "scans_split.csv"))}
scans = sorted(p.name.split(".")[0] for p in M.glob("*.annotations.json"))
rooms = defaultdict(list)
for s in scans:
    rooms[s[:11]].append(s)


def to_ref(s):
    a = json.load(open(M / f"{s}.align.json"))
    r = a.get("reference_scan_alignment")
    if r is None:
        return np.eye(4), s
    return np.array(r["transformation"]).reshape(4, 4, order="F"), r["target_id"]


def obb(o, T):
    b = o["obb"]
    R = np.array(b["normalizedAxes"]).reshape(3, 3, order="F")
    c = np.array(b["centroid"])
    e = np.array(b["axesLengths"]) / 2
    return T[:3, :3] @ c + T[:3, 3], T[:3, :3] @ R, e


def overlap(A, B, pad=0.02, n=6):
    """The share of A's box volume inside B's box (B widened by pad), on an n^3 grid."""
    ca, Ra, ea = A
    cb, Rb, eb = B
    g = (np.arange(n) + 0.5) / n * 2 - 1
    P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) * ea
    W = P @ Ra.T + ca
    L = (W - cb) @ Rb
    return float((np.abs(L) <= eb + pad).all(1).mean())


ARCH = {"arch"}
rows, pairs = [], []
for room, ss in sorted(rooms.items()):
    if len(ss) < 2:
        continue
    T, ann = {}, {}
    for s in ss:
        T[s], ref = to_ref(s)
        ann[s] = {o["label"]: o for o in json.load(open(M / f"{s}.annotations.json"))["objects"]}
    for A, B in zip(ss[:-1], ss[1:]):
        parts = {}
        for s in (A, B):
            parts[s] = {p["label"]: p for p in json.load(open(M / f"{s}.annotations.json"))["parts"]}
        art = 0
        for lab in set(parts[A]) & set(parts[B]):
            a = [x.get("isClosed") for x in parts[A][lab].get("articulations", [])]
            b = [x.get("isClosed") for x in parts[B][lab].get("articulations", [])]
            if a and b and a != b:
                art += 1
        static_res = []
        for lab, o in ann[A].items():
            if o["mobilityType"] in ARCH or lab.startswith("remove"):
                continue
            base = re.sub(r"\.\d+$", "", lab)
            ob = ann[B].get(lab)
            r = {"room": room, "A": A, "B": B, "split": split.get(B, "none"), "label": lab, "cls": base,
                 "mob": o["mobilityType"], "size": round(float(max(o["obb"]["axesLengths"])), 3)}
            if ob is None:
                r["kind"] = "absent"
            else:
                bA, bB = obb(o, T[A]), obb(ob, T[B])
                d = float(np.linalg.norm(bA[0] - bB[0]))
                ov = overlap(bA, bB)
                r.update(shift=round(d, 3), overlap=round(ov, 3))
                if d <= 0.05 and ov >= 0.5:
                    r["kind"] = "unchanged"
                    static_res.append(d)
                elif ov < 0.10 and d > 0.10:
                    r["kind"] = "moved_clear"
                elif d > 0.10:
                    r["kind"] = "moved_partial"
                else:
                    r["kind"] = "small_shift"
            rows.append(r)
        added = [l for l, o in ann[B].items() if l not in ann[A] and o["mobilityType"] not in ARCH and not l.startswith("remove")]
        pairs.append({"room": room, "A": A, "B": B, "split": split.get(B, "none"), "articulation_changes": art,
                      "added": len(added), "static_median_shift": round(float(np.median(static_res)), 3) if static_res else None})

json.dump({"rows": rows, "pairs": pairs}, open(D / "ms_census.json", "w"), indent=0)
print("rooms with 2+ scans:", sum(len(v) >= 2 for v in rooms.values()), "pairs:", len(pairs))
print("splits of pairs:", Counter(p["split"] for p in pairs))
print("things per kind (non-arch):", Counter(r["kind"] for r in rows))
for sp in ("train", "val", "test", "none"):
    rr = [r for r in rows if r["split"] == sp]
    c = Counter(r["kind"] for r in rr)
    rm = {k: len({r["room"] for r in rr if r["kind"] == k}) for k in c}
    print(sp, dict(c), "rooms:", rm)
mv = [r for r in rows if r["kind"] in ("moved_clear", "moved_partial")]
print("moved shift quartiles:", np.percentile([r["shift"] for r in mv], [25, 50, 75]).round(2) if mv else None)
print("moved_clear by mobility:", Counter(r["mob"] for r in rows if r["kind"] == "moved_clear"))
print("moved_clear classes:", Counter(r["cls"] for r in rows if r["kind"] == "moved_clear").most_common(15))
print("absent classes:", Counter(r["cls"] for r in rows if r["kind"] == "absent").most_common(15))
print("unchanged by mobility:", Counter(r["mob"] for r in rows if r["kind"] == "unchanged"))
sm = [p["static_median_shift"] for p in pairs if p["static_median_shift"] is not None]
print("per-pair median shift of unchanged things (alignment residual):", np.percentile(sm, [10, 50, 90]).round(3))
print("articulation changes per pair:", Counter(min(p["articulation_changes"], 5) for p in pairs))
print("added things per pair (median, total):", np.median([p["added"] for p in pairs]), sum(p["added"] for p in pairs))
