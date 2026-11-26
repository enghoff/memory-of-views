"""Split Aria Digital Twin's sequences into a development share and a held-out share ("reading"), by session,
before any of their ground truth is fetched or counted.

Part of the ADT census (docs/survey/real-label-audit.md, "The ADT count").
The rule was written on 18 November 2026 from the sequence names alone (the links file's keys),
before any ground truth was fetched:

  1. A unit is every sequence of one scene (Apartment, or Lite, the office) that shares a sequence
     number (seqNNN), across activities and wearers. Concurrent wearers' recordings share their
     number; recordings of different activities under one number may come from one capture
     session, so they are kept together too (the conservative reading of "session").
  2. Once the ground truth is in hand, any `concurrent_sequence` named in a sequence's metadata.json
     that lies in another unit merges the two; the merged unit takes the share of whichever of them
     sorts first by key. (`merge_concurrent` applies it; the census reports whether it changed anything.)
  3. The unit holding sequence 100 of the apartment (the source of the published 10-second sample,
     which the audit inspected) is development.
  4. Every other unit is ordered by the SHA-256 of "adt-census-2026-11-18|<scene>|<seq>" and assigned
     alternately to reading, development, reading, ... within its scene, so each scene's shares are
     within one unit of half each, the held-out share taking the odd one.

The development share is counted and inspected in detail; of the held-out share only one total per
kind of event is taken (the audit's recommendation), to know whether it holds enough.

Usage: python experiments/adt_census_split.py <ADT_download_urls.json> <out.json>
The output names sequences only, never an address from the links file.
"""
import hashlib
import json
import re
import sys
from collections import defaultdict

SEED = "adt-census-2026-11-18"
NAME = re.compile(r"(?P<scene>[A-Za-z]+)_release_(?P<activity>.+)_seq(?P<seq>\d+)(?:_10s_sample)?_(?P<device>\w+)$")
SAMPLE_UNIT = ("Apartment", "100")


def unit_of(name: str) -> tuple[str, str]:
    m = NAME.match(name)
    if not m:
        raise ValueError(f"unexpected sequence name {name}")
    return m["scene"], str(int(m["seq"]))


def split(names) -> dict:
    units = defaultdict(list)
    for n in sorted(names):
        units[unit_of(n)].append(n)
    share = {}
    by_scene = defaultdict(list)
    for u in units:
        if u == SAMPLE_UNIT:
            share[u] = "development"
        else:
            by_scene[u[0]].append(u)
    for scene, us in by_scene.items():
        us.sort(key=lambda u: hashlib.sha256(f"{SEED}|{u[0]}|{u[1]}".encode()).hexdigest())
        for k, u in enumerate(us):
            share[u] = "reading" if k % 2 == 0 else "development"
    seqs = {n: {"unit": f"{u[0]}/seq{u[1]}", "share": share[u]} for u, ns in units.items() for n in ns}
    return {"rule": __doc__.split("\n\n")[1].strip(), "seed": SEED, "sequences": dict(sorted(seqs.items()))}


def merge_concurrent(split_doc: dict, concurrent: dict) -> list[str]:
    """Apply rule 2: `concurrent` maps a sequence to the concurrent sequence its metadata names.
    Returns the sequences whose share changed (none expected)."""
    seqs = split_doc["sequences"]
    changed = []
    for a, b in concurrent.items():
        if not b or b not in seqs or a not in seqs or seqs[a]["unit"] == seqs[b]["unit"]:
            continue
        first, other = sorted([seqs[a]["unit"], seqs[b]["unit"]])
        keep = next(v["share"] for v in seqs.values() if v["unit"] == first)
        for n, v in seqs.items():
            if v["unit"] == other:
                if v["share"] != keep:
                    changed.append(n)
                v["unit"], v["share"] = first, keep
    return changed


def main():
    links = json.load(open(sys.argv[1], encoding="utf-8"))
    doc = split(links["sequences"].keys())
    seqs = doc["sequences"]
    counts = defaultdict(lambda: defaultdict(int))
    for n, v in seqs.items():
        m = NAME.match(n)
        counts[f"{m['scene']}/{m['activity']}"][v["share"]] += 1
    units = defaultdict(set)
    for v in seqs.values():
        units[v["share"]].add(v["unit"])
    doc["summary"] = {"units": {k: len(v) for k, v in units.items()},
                      "sequences": {s: sum(1 for v in seqs.values() if v["share"] == s) for s in ("development", "reading")},
                      "by_activity": {k: dict(v) for k, v in sorted(counts.items())}}
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print(json.dumps(doc["summary"], indent=1))


if __name__ == "__main__":
    main()
