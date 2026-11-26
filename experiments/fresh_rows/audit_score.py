"""Score readers' answers against the audit key (docs/fresh-rows-pilot.md, "The label audit").

    python -I audit_score.py KEY.json ANSWERS_DIR [--qualify] [--records RECORDS.json] [--drop DROP.json]

KEY: {id: {"kind": removed|covered|visible|q_same|q_swap|q_blocked|q_empty|q_float, "room", ...}}. ANSWERS_DIR: one
.txt per reader, lines '<id> | Q1=<a> | Q2=<a> | ...'; a file whose name holds "adj" is the adjudicator's, read only
where the two readers' verdicts differ.
--qualify  scores each reader on the known-answer items, per keyed question (Codex's design review, point 5): a
           question counts as committed when its answer is not CANNOT_TELL or CANNOT_TELL is the key (a floating
           outline), and the reader qualifies with 80% or more of keyed questions committed and 90% or more of those
           right.
Otherwise the audit's bar is computed only from exactly two reader files, each answering every audit item, with an
adjudicator's answer for every item on which their verdicts differ; it refuses anything less.
The bound (decided on 21 November 2026, 17:20Z, before any reader answer existed): a class
may hold several rows of a room (every removed row of the audited rooms, up to three covered rows a room), so each
class's failed share is bounded with rooms as the clusters: Korn and Graubard's (1998) one-sided upper 95% bound, the
Clopper-Pearson bound on the effective sample size the rooms' spread of failures implies (the design effect floored
at 1), corrected for the rooms' degrees of freedom (kg_upper). The pass is decided on the pooled share of the audited
rows. Beside it: the frozen bar on the first row of each room only (rank 0: one row a room, the exact Clopper-Pearson
bound counting rooms), and the share weighted by each room's events over its rows (the share of all events).
--records  ms_frames.py's records: the sensor's own reading of the place at t beside each final verdict.
--drop     {id: reason}: items left out before anything is scored, recorded in the output -- an item with no montage
           (no sharp frame: a row the build would not admit) or a control whose keyed answer its image does not show.
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import beta
from scipy.stats import t as student_t

Q1 = {"THERE", "NOT_THERE", "CANNOT_TELL"}
Q2 = {"THING_VISIBLE", "OPEN_EMPTY", "OTHER_THING", "BLOCKED", "CANNOT_TELL"}
AUDIT = ("removed", "covered", "visible")
KEYED = {"q_same": ({"THERE"}, {"THING_VISIBLE"}), "q_swap": ({"NOT_THERE"}, {"OTHER_THING"}),
         "q_blocked": ({"THERE"}, {"BLOCKED"}), "q_empty": ({"NOT_THERE"}, {"OPEN_EMPTY"}),
         "q_float": ({"NOT_THERE", "CANNOT_TELL"}, {"CANNOT_TELL"})}
BAR = 0.30
RHO0 = 0.3          # the intra-room correlation of failures the bound allows for at least (Codex's review of the change)
PER_KIND = 0.75     # each control kind's decisive Q2 answered right at least this often (the same review, point 2)


def parse(p: Path) -> dict:
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*`?([A-Za-z0-9_-]+)`?\s*\|\s*Q1\s*=\s*([A-Z_]+)\s*\|\s*Q2\s*=\s*([A-Z_]+)", line)
        if m and m.group(2) in Q1 and m.group(3) in Q2:
            out[m.group(1)] = (m.group(2), m.group(3))
    return out


def verdict(kind: str, a) -> str:
    """verified, contradicted or unverified, by the rule fixed before any answer was read."""
    if a is None:
        return "unverified"
    q1, q2 = a
    if kind == "removed":
        if q2 in ("THING_VISIBLE", "OTHER_THING") or q1 == "THERE":
            return "contradicted"
        return "verified" if q2 == "OPEN_EMPTY" else "unverified"
    if kind in ("covered", "q_blocked"):
        if q2 in ("OPEN_EMPTY", "THING_VISIBLE", "OTHER_THING") or q1 == "NOT_THERE":
            return "contradicted"
        return "verified" if (q2 == "BLOCKED" and q1 == "THERE") else "unverified"
    if kind in ("visible", "q_same"):
        if q2 in ("OPEN_EMPTY", "OTHER_THING") or q1 == "NOT_THERE":
            return "contradicted"
        return "verified" if q2 == "THING_VISIBLE" else "unverified"
    if kind == "q_swap":
        if q2 == "THING_VISIBLE" or q1 == "THERE":
            return "contradicted"
        return "verified" if (q2 == "OTHER_THING" or q1 == "NOT_THERE") else "unverified"
    if kind == "q_empty":
        if q2 in ("THING_VISIBLE", "OTHER_THING", "BLOCKED") or q1 == "THERE":
            return "contradicted"
        return "verified" if q2 == "OPEN_EMPTY" else "unverified"
    if kind == "q_float":
        return "verified" if (q2 == "CANNOT_TELL" and q1 != "THERE") else "contradicted"
    raise ValueError(kind)


def qualify(key: dict, answers: dict) -> dict:
    """A reader's keyed questions on the known-answer items: how many committed, how many right, and whether it
    passes: 80% committed and 90% of those right over all keyed questions, and each control kind's Q2 (its decisive
    answer: THING_VISIBLE, OTHER_THING, BLOCKED, OPEN_EMPTY or CANNOT_TELL) right on PER_KIND of that kind's items, an
    unanswered or CANNOT_TELL Q2 counting as wrong where CANNOT_TELL is not the key."""
    n = com = right = 0
    kinds = defaultdict(lambda: [0, 0])
    for i, k in key.items():
        if k["kind"] not in KEYED:
            continue
        a = answers.get(i)
        for q, ok in enumerate(KEYED[k["kind"]]):
            n += 1
            ans = a[q] if a else None
            if q == 1:
                kinds[k["kind"]][0] += 1
                kinds[k["kind"]][1] += ans in ok
            if ans is None or (ans == "CANNOT_TELL" and "CANNOT_TELL" not in ok):
                continue
            com += 1
            right += ans in ok
    per_kind = {kd: {"items": m, "q2_right": r, "passes": r >= PER_KIND * m} for kd, (m, r) in sorted(kinds.items())}
    pooled = n > 0 and com >= 0.8 * n and right >= 0.9 * max(1, com)
    return {"keyed": n, "committed": com, "right": right, "per_kind": per_kind,
            "passes": pooled and all(v["passes"] for v in per_kind.values())}


def upper(k: int, n: int, a: float = 0.05) -> float:
    """One-sided upper (1 - a) Clopper-Pearson bound on a share k / n."""
    return 1.0 if k >= n else float(beta.ppf(1 - a, k + 1, n - k))


def kg_upper(rooms_, weights=None, a: float = 0.05) -> dict:
    """One-sided upper (1 - a) bound on a class's failed share with rooms as clusters (Korn and Graubard 1998).

    rooms_: [(failed rows, rows)] a room; weights: a weight a room for its rows (default 1). The share is the
    weighted ratio; its variance the ratio estimator's between-room (linearised) variance. The design effect is the
    larger of the one that variance implies (n p (1 - p) / variance; none when no row or every row failed) and a floor,
    1 + (m_w - 1) * RHO0 with m_w the size-weighted rows a room (sum m^2 / sum m): failures that share rooms with
    intra-room correlation up to RHO0 are allowed for even when none is seen (Codex's review of the change, point 1).
    The effective sample size n / deff is then multiplied by (t(n - 1) / t(C - 1))^2 for C rooms, and the bound is
    the Clopper-Pearson bound on p * n_eff failures in n_eff, the beta function taking the counts as real numbers.
    "upper" is unrounded, for deciding the bar; "upper95" is rounded, for reports."""
    w = weights or [1.0] * len(rooms_)
    C = len(rooms_)
    n = sum(m for _, m in rooms_)
    if not n:
        return {"rows": 0, "rooms": C, "share": None, "deff": None, "n_eff": 0, "upper": 1.0, "upper95": 1.0}
    Y = sum(wi * y for wi, (y, _) in zip(w, rooms_))
    M = sum(wi * m for wi, (_, m) in zip(w, rooms_))
    p = Y / M
    var = (C / (C - 1) * sum((wi * (y - p * m)) ** 2 for wi, (y, m) in zip(w, rooms_)) / M ** 2) if C > 1 else 0.0
    m_w = sum(m * m for _, m in rooms_) / n
    deff = max(1.0, 1 + (m_w - 1) * RHO0, n * var / (p * (1 - p)) if (0 < p < 1 and var > 0) else 1.0)
    n_eff = n / deff
    if C > 1 and n > 1:
        n_eff *= (student_t.ppf(1 - a, n - 1) / student_t.ppf(1 - a, C - 1)) ** 2
    k = p * n_eff
    up = 1.0 if p >= 1 else float(beta.ppf(1 - a, k + 1, n_eff - k))
    return {"rows": n, "rooms": C, "share": round(p, 4), "deff": round(deff, 3), "n_eff": round(float(n_eff), 2),
            "upper": up, "upper95": round(up, 4)}


def main():
    key = json.load(open(sys.argv[1]))
    dropped = json.load(open(sys.argv[sys.argv.index("--drop") + 1])) if "--drop" in sys.argv else {}
    key = {i: k for i, k in key.items() if i not in dropped}
    files = sorted(Path(sys.argv[2]).glob("*.txt"))
    rfiles = [f for f in files if "adj" not in f.name]
    afiles = [f for f in files if "adj" in f.name]
    readers = [parse(f) for f in rfiles]
    out = {"readers": [f.name for f in rfiles], "adjudicator": [f.name for f in afiles], "dropped": dropped}
    if "--qualify" in sys.argv:
        out["qualify"] = {f.name: qualify(key, r) for f, r in zip(rfiles, readers)}
        print(json.dumps(out, indent=1))
        json.dump(out, open(Path(sys.argv[2]) / "qualify.json", "w"), indent=1)
        return
    audit = {i: k for i, k in key.items() if k["kind"] in AUDIT}
    per_room = Counter((k["kind"], k["room"]) for k in audit.values() if k.get("rank", 0) == 0)
    if max(per_room.values(), default=0) > 1:
        raise SystemExit("a class holds two first rows of one room: the one-row-a-room bar would not count rooms")
    if len(readers) != 2:
        raise SystemExit(f"the bar needs exactly two readers' files, not {len(readers)}")
    missing = {f.name: sorted(set(audit) - set(r)) for f, r in zip(rfiles, readers)}
    if any(missing.values()):
        raise SystemExit(f"readers' files miss audit items: { {k: len(v) for k, v in missing.items()} }")
    adj = parse(afiles[0]) if len(afiles) == 1 else {}
    if len(afiles) > 1:
        raise SystemExit("one adjudicator's file only")
    res, per = defaultdict(Counter), {}
    for i, k in key.items():
        vs = [verdict(k["kind"], r.get(i)) for r in readers]
        if vs[0] == vs[1]:
            v, how = vs[0], "agreed"
        elif i in adj:
            v, how = verdict(k["kind"], adj[i]), "adjudicated"
        else:
            v, how = "disagree", "unsettled"
        per[i] = {"kind": k["kind"], "room": k["room"], "readers": vs, "final": v, "how": how}
        res[k["kind"]][v] += 1
    unsettled = [i for i, p in per.items() if p["how"] == "unsettled" and p["kind"] in AUDIT]
    if unsettled:
        raise SystemExit(f"{len(unsettled)} audit items differ between the readers with no adjudicator's answer")
    out.update(per_item=per, by_kind={k: dict(v) for k, v in res.items()})
    fails, first, wtd = {}, {}, {}
    for kind in ("removed", "covered"):
        rows = [(p_["room"], p_["final"] != "verified", key[i]) for i, p_ in per.items() if p_["kind"] == kind]
        by = defaultdict(lambda: [0, 0])
        wt = {}
        for room, bad, k in rows:
            by[room][0] += bad
            by[room][1] += 1
            wt[room] = k.get("room_events", 1) / k.get("room_rows", 1)
        rs = sorted(by)
        c = res.get(kind, Counter())
        fails[kind] = dict(kg_upper([tuple(by[r]) for r in rs]), failed=sum(b for _, b, _ in rows),
                           contradicted=c["contradicted"])
        wtd[kind] = dict(kg_upper([tuple(by[r]) for r in rs], [wt[r] for r in rs]),
                         failed=sum(b for _, b, _ in rows))
        f0 = [b for _, b, k in rows if k.get("rank", 0) == 0]
        n0, b0 = len(f0), sum(f0)
        first[kind] = {"rows_rooms": n0, "failed": b0, "share": round(b0 / n0, 3) if n0 else None,
                       "upper": upper(b0, n0) if n0 else 1.0}
        first[kind]["upper95"] = round(first[kind]["upper"], 3)
    tot = sum(v.pop("upper") for v in fails.values())          # decided unrounded (the review, point 4)
    out["bar"] = {"classes": fails, "sum_upper95": round(tot, 4), "bar": BAR, "passes": tot <= BAR,
                  "bound": "Korn-Graubard, rooms as clusters, pooled share of the audited rows"}
    t0 = sum(v.pop("upper") for v in first.values())
    out["one_row_a_room"] = {"classes": first, "sum_upper95": round(t0, 3), "passes": t0 <= BAR,
                             "bound": "Clopper-Pearson on each room's first row (the frozen bar; a sensitivity)"}
    tw = sum(v.pop("upper") for v in wtd.values())
    out["weighted"] = {"classes": wtd, "sum_upper95": round(tw, 3), "passes": tw <= BAR,
                       "bound": "Korn-Graubard, rows weighted by their room's events over its rows (a sensitivity)"}
    if "--records" in sys.argv:
        recs = {r["id"]: r for r in json.load(open(sys.argv[sys.argv.index("--records") + 1]))}
        agree = defaultdict(Counter)
        for i, p in per.items():
            if p["kind"] not in ("removed", "covered"):
                continue
            tc = recs.get(i, {}).get("t_check", {})
            if not tc.get("local_ok"):
                s = "sensor unusable"
            else:
                share = tc["behind"] if p["kind"] == "removed" else tc["nearer"]
                s = "sensor agrees" if share >= 0.75 else "sensor disagrees"
            agree[p["kind"]][f"{p['final']} / {s}"] += 1
        out["sensor"] = {k: dict(v) for k, v in agree.items()}
    print(json.dumps({k: v for k, v in out.items() if k != "per_item"}, indent=1))
    json.dump(out, open(Path(sys.argv[2]) / "score.json", "w"), indent=1)


if __name__ == "__main__":
    main()
