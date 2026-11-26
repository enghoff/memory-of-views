"""Aria Digital Twin's (ADT's) download listing turned into the flat list of files the extraction scripts read.

Meta's download page issues a JSON listing of every sequence's files, by group:

    {"sequences": {SEQ: {GROUP: {"filename": ..., "sha1sum": ..., "file_size_bytes": ..., "download_url": ...}}}}

The scripts that fetch ADT (`adt_census_run.py`, `support_real_extract.py`, `study_j_extract.py`) read instead one
record a file, `[{"seq", "group", "filename", "sha1", "size", "url"}]`. This writes that list for one share of the
census split (`adt_census_split.py`'s output) and one set of groups:

  - `census`: `main_groundtruth` and `mps_slam_calibration`, what the census (`adt_census_run.py`) reads;
  - `extract`: those and `depth`, `segmentation` and `main_vrs`, what both frame extractions read (route 8's,
    `support_real_extract.py`, and study J's, `study_j_extract.py`).

    python experiments/adt_listing.py LISTING.json SPLIT.json OUT.json [--groups census|extract]
                                      [--sequences SEQ,SEQ] [--with-rows study_j_rows.json]
                                      [--share development|reading] [--frozen COMMIT]

`--sequences` keeps the named sequences only (each must be in the share); `--with-rows` keeps the sequences with at
least one deciding row in a rows record (`adt_rows.py rows` writes it), which is what study J's extraction fetches.
The share is `development` unless a frozen commit is given: the held-out share (`reading`) is listed only with
`--frozen COMMIT`, a commit of this repository whose extraction and rows code equals the working tree's, so that it
is read once, at a fixed design.

The list carries the download addresses Meta signed for you: keep it private. Both frame extractions delete the list
they were given when they finish, so write one for each run. Nothing is printed but counts.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"census": ("main_groundtruth", "mps_slam_calibration"),
          "extract": ("main_groundtruth", "mps_slam_calibration", "depth", "segmentation", "main_vrs")}
SHARES = ("development", "reading")
# the code a held-out reading runs: at the frozen commit each must equal the working tree's (line endings aside)
FROZEN = ("experiments/adt_listing.py", "experiments/adt_census.py", "experiments/adt_census_split.py",
          "experiments/support_real_extract.py", "experiments/support_real.py", "experiments/study_j_extract.py",
          "experiments/study_j_join.py", "experiments/study_j_chain.py", "experiments/cue_balance.py",
          "experiments/adt_rows.py")


def frozen_ok(commit: str, root: Path = ROOT) -> None:
    """Refuse unless every file of FROZEN at `commit` equals the working tree's."""
    bad = []
    for p in FROZEN:
        r = subprocess.run(["git", "show", f"{commit}:{p}"], cwd=root, capture_output=True)
        here = root / p
        if r.returncode or not here.exists() or r.stdout.replace(b"\r\n", b"\n") != here.read_bytes().replace(b"\r\n", b"\n"):
            bad.append(p)
    if bad:
        raise SystemExit(f"the code differs from the frozen commit {commit} (or the commit is unknown): "
                         f"{', '.join(bad)}: refused")


def items(listing: dict, split: dict, groups: str = "extract", share: str = "development", sequences=None,
          with_rows: dict | None = None, frozen: str | None = None) -> list[dict]:
    """The flat list for one share: one record a file of `groups`, sequences sorted, groups in GROUPS's order.
    `listing` and `split` are the files' `sequences` mappings; `with_rows` a rows record."""
    if groups not in GROUPS:
        raise SystemExit(f"groups is one of {', '.join(GROUPS)}: {groups!r}")
    if share not in SHARES:
        raise SystemExit(f"share is one of {', '.join(SHARES)}: {share!r}")
    if share == "reading":
        if not frozen:
            raise SystemExit("the held-out share (reading) is listed only with --frozen COMMIT: refused")
        frozen_ok(frozen)
    stray = sorted(set(listing) - set(split))
    if stray:
        raise SystemExit(f"{len(stray)} of the listing's sequences are not in the split ({stray[0]} ...): write the "
                         "split from this listing (adt_census_split.py)")
    seqs = sorted(s for s, v in split.items() if v["share"] == share)
    if sequences:
        other = sorted(set(sequences) - set(seqs))
        if other:
            raise SystemExit(f"not {share} sequences of the split: {', '.join(other)}: refused")
        seqs = sorted(set(sequences))
    if with_rows is not None:
        seqs = [s for s in seqs if with_rows["sequences"].get(s, {}).get("rows")]
    missing = [s for s in seqs if s not in listing]
    if missing:
        raise SystemExit(f"{len(missing)} {share} sequences are not in the listing ({missing[0]} ...)")
    out = []
    for s in seqs:
        for g in GROUPS[groups]:
            e = listing[s].get(g)
            if e is None:
                raise SystemExit(f"{s} has no {g} in the listing")
            out.append({"seq": s, "group": g, "filename": e["filename"], "sha1": e["sha1sum"],
                        "size": int(e["file_size_bytes"]), "url": e["download_url"]})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("listing", help="Meta's download listing for ADT (JSON)")
    ap.add_argument("split", help="the census split, adt_census_split.py's output")
    ap.add_argument("out", help="the flat list to write")
    ap.add_argument("--groups", choices=sorted(GROUPS), default="extract")
    ap.add_argument("--sequences", default="", help="comma-separated: these sequences of the share only")
    ap.add_argument("--with-rows", default=None, help="a rows record: its sequences with a deciding row only")
    ap.add_argument("--share", choices=SHARES, default="development")
    ap.add_argument("--frozen", default=None, help="the held-out share: the commit its design was frozen at")
    a = ap.parse_args(argv)
    listing = json.loads(Path(a.listing).read_text(encoding="utf-8"))["sequences"]
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))["sequences"]
    rows = json.loads(Path(a.with_rows).read_text()) if a.with_rows else None
    got = items(listing, split, a.groups, a.share, [s for s in a.sequences.split(",") if s], rows, a.frozen)
    Path(a.out).write_text(json.dumps(got))
    print(json.dumps({"share": a.share, "groups": a.groups, "sequences": len({i["seq"] for i in got}),
                      "files": len(got), "gb": round(sum(i["size"] for i in got) / 1e9, 1)}))


if __name__ == "__main__":
    main()
