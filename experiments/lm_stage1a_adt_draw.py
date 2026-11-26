"""Stage 1a's ADT draw (docs/lm-stage1a.md, "Q2" and "Q3"): which unseen
stretches of ADT's development share become the K1-K3 reader items, m1's absences and Q1b's
stretches, fixed before any frame is fetched.

Every candidate is ranked by a SHA-256 hash of (dataset, session unit, event, object), where the
event is the census's stretch (its type and the time of its last sighting) and the object the
thing's ADT uid; no salt, so the ranking is reproducible from the census records alone. The
records (experiments/adt_census.py, per development sequence) say each stretch's type, outcome and
vacant-frame counts but not its frames, so this script fixes the candidates, their order, the
quotas and the selection rule; the machine (lm_stage1a_adt_extract.py `select`) re-derives the
frames from the ground truth, applies the frame-level eligibility below, and takes candidates in
hash order. Nothing here reads a frame.

Kinds, in the order they are selected (each stretch serves at most one K kind; m1 and Q1b may reuse
a K stretch):
  K2s  strict unseen moves (census moved_unseen, no motion-capture jump) whose old place is in view
       while vacant before the thing is seen again (the design's "all 30 such"): all eligible.
  K2p  partly visible moves (moved_partly_seen, no jump, old place in view while vacant): 10.
  K3m  strict unseen moves (moved_unseen, no jump): 25; moved_partly_seen ranked after them only if
       fewer than 25 strict ones are eligible anywhere.
  K3c  unchanged controls (stayed), matched one to each K3m: 25.
  K1r  removals seen being made (seen_leaving: the camera saw the thing go): 20.
  K1c  things seen back in place (stayed, back in place): 20.
  m1m  strict unseen moves with a later sighting: 20.  m1c  covered stretches (stayed, covered on
       15 or more frames, seen again): 20.  m1o  out-of-view controls (stayed, out of view for 1 s
       or more, covered on under 15, back in place): 20.
  Q1m  every moved stretch (unseen or partly seen, no jump) in the selected sequences.
  Q1s  stayed stretches in the selected sequences with at least 5 Q1b frames: 100.

The smallest set of sequences: it starts with the sequences of the eligible K2s stretches; for
each later kind with a quota, if the set holds fewer eligible candidates than the quota, the
sequence outside it holding the most eligible candidates of that kind is added (ties by the hash
of its name), until the quota is met or no candidate is left. Candidates are then taken in hash
order from inside the set.

    python experiments/lm_stage1a_adt_draw.py <census_dev_dir> <out plan.json>
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

QUOTA = {"K2s": None, "K2p": 10, "K3m": 25, "K3c": 25, "K1r": 20, "K1c": 20,
         "m1m": 20, "m1c": 20, "m1o": 20, "Q1m": None, "Q1s": 100}
ORDER = ("K2s", "K2p", "K3m", "K3c", "K1r", "K1c", "m1m", "m1c", "m1o", "Q1m", "Q1s")
K_KINDS = ("K2s", "K2p", "K3m", "K3c", "K1r", "K1c")

RULES = {
    "in_image": "the share of the box's 3x3x3 grid inside the rectified 512 x 512 pinhole frame (90 degrees "
                "across, upright; route 8's rectification) with camera depth over 0.1 m; 'in view' = at least 0.5. "
                "The image a reader or the depth model sees is the rectified one, so the fisheye is not used here.",
    "last_sighting": "a: the census's last frame on which the thing was seen (frame = round(last_seen_s x 30)); "
                     "for seen_leaving (K1r) the thing is moving at a",
    "old_place": "the thing's box at a; for K1r the box at the last frame it was seen during the rest it left "
                 "(the stretch is ineligible if it was never seen at that rest)",
    "query": "the first frame q >= a + 30 (one second) with the old place in view, by geometry alone",
    "strip": "[a] + up to six frames of (a, q) evenly spaced + [q]; the thing's twin box outlined at a, the old "
             "place's outlined at q",
    "K2": "eligible when q exists and q < b (b = the next sighting, or the sequence's end)",
    "K1r": "eligible when the old place is known, q exists, and at q the thing is 0.10 m or more from the old place",
    "K1c": "eligible when q exists and the census state at q is seen (the thing seen back at its place by the query)",
    "K3": "the one exception to the query rule: R = the run of frames from a + 1 on which neither the old place nor "
          "the thing is in view; q3 = a + 1 + len(R) // 2; eligible when q3 >= a + 30, and for a move when the thing "
          "is 0.10 m or more from its old place at q3 (it has moved by the query)",
    "K3_match": "each selected K3m in hash order takes the unused eligible K3c in the selected sequences of the same "
                "session unit (any unit if none) whose q3 - a is nearest its own, ties by hash",
    "m1": "excerpt every third frame from a (10 a second); the return r = the first excerpt frame after a on which "
          "the thing's ADT visible fraction is 0.5 or more, its grid is in view and its projected box is at least "
          "25 x 25 px at 512; eligible when r exists within 60 s of a (SAM 3's cost) -- the excerpt runs to r + 1 s",
    "Q1b_frames": "every third frame t in (a, b) with the old place in view (the thing is unseen on every frame of a "
                  "stretch by construction), the first 200 per stretch",
    "Q1s": "eligible when the stretch has at least 5 Q1b frames",
}


def key(unit: str, seq: str, ev: dict) -> str:
    event = f"{seq}|{ev['type']}@{ev['last_seen_s']:.2f}"
    return hashlib.sha256(f"ADT|{unit}|{event}|{ev['uid']}".encode()).hexdigest()


def kinds_of(ev: dict) -> list:
    t, jump = ev["type"], ev.get("jump")
    out = []
    vac = ev.get("old_place_in_view_vacant_frames", 0) > 0
    if t == "moved_unseen" and not jump:
        if vac:
            out.append("K2s")
        out.append("K3m")
        if ev["next_seen"]:
            out.append("m1m")
        out.append("Q1m")
    elif t == "moved_partly_seen" and not jump:
        if vac:
            out.append("K2p")
        out.append("K3m_partly")
        out.append("Q1m")
    elif t == "seen_leaving":
        out.append("K1r")
    elif t == "stayed":
        out += ["K3c", "Q1s"]
        if ev.get("back_in_place"):
            out.append("K1c")
        if ev.get("covered_frames", 0) >= 15 and ev["next_seen"]:
            out.append("m1c")
        if ev.get("covered_frames", 0) < 15 and ev.get("out_of_view_frames", 0) >= 30 and ev.get("back_in_place"):
            out.append("m1o")
    return out


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    split = json.loads((ROOT / "experiments" / "adt_census_split.json").read_text())["sequences"]
    cands = []
    src_hash = hashlib.sha256()
    for f in sorted(src.glob("*.json")):
        seq = f.stem
        if split[seq]["share"] != "development":
            raise SystemExit(f"{seq} is not development: refused")
        raw = f.read_bytes()
        src_hash.update(raw)
        d = json.loads(raw)
        unit = split[seq]["unit"]
        for ev in d["events"]:
            ks = kinds_of(ev)
            if not ks:
                continue
            cands.append({"h": key(unit, seq, ev), "seq": seq, "unit": unit, "uid": int(ev["uid"]),
                          "type": ev["type"], "last_seen_s": ev["last_seen_s"], "unseen_s": ev["unseen_s"],
                          "next_seen": ev["next_seen"], "kinds": ks})
    cands.sort(key=lambda c: c["h"])
    by_kind = {}
    for c in cands:
        for k in c["kinds"]:
            by_kind[k] = by_kind.get(k, 0) + 1
    plan = {
        "status": "the draw of stage 1a's ADT material (docs/lm-stage1a.md), fixed before any frame is fetched",
        "made_by": "experiments/lm_stage1a_adt_draw.py",
        "census_records_sha256": src_hash.hexdigest(),
        "sequences_in_records": len(list(src.glob("*.json"))),
        "hash": "sha256('ADT|<session unit>|<sequence>|<census type>@<last_seen_s, 2 decimals>|<uid>'), ascending",
        "order": list(ORDER), "quota": QUOTA, "k_kinds": list(K_KINDS),
        "sequence_rule": "start with the sequences of the eligible K2s stretches; for each later kind with a quota, "
                         "while the set holds fewer eligible candidates than the quota, add the sequence outside it "
                         "holding the most eligible candidates of the kind (ties by sha256 of its name); then take "
                         "candidates in hash order from inside the set",
        "rules": RULES,
        "candidates_by_kind": by_kind,
        "candidates": cands,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan))
    print(json.dumps({k: v for k, v in plan.items() if k not in ("candidates", "rules")}, indent=1))


if __name__ == "__main__":
    main()
