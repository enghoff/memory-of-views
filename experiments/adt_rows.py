"""The rows the memory of views reads, rebuilt from your own copy of Aria Digital Twin (ADT): the public form of the
rows chain (`study_j_chain.py`), on the development share or a subset of its sequences. The whole route, from Meta's
download listing to the stores, is in docs/rebuilding-rows.md; this script is its two record-building stages.

    python experiments/adt_rows.py rows   ROUTE8_UNITS RECORDS --split SPLIT.json [--sequences SEQ,SEQ]
    python experiments/adt_rows.py photos J_UNITS RECORDS --split SPLIT.json
    python experiments/adt_rows.py check  RECORDS REFERENCE

**rows**, after route 8's extraction (`support_real_extract.py`, whose unit folders, `units.json` and `frames.npz`
one a sequence, are ROUTE8_UNITS): writes into RECORDS

  1. `revisit_geometry_rows.json`, the eligible rows: a thing resting on a support, its mask at the sighting L at
     least 25 pixels, and at least half of its old box inside the frame at the question t (`study_j_chain.eligible`);
  2. `study_j_rows.json`, the removed and covered rows among them, with their thing, session unit, event and box
     (`study_j_chain.rows_record`): what study J's extraction (`study_j_extract.py`) and the package read;
  3. `cue_balance_weights.json`, the overlap weights on the two construction cues (seconds from L to t, the mask's
     area at L), fitted on these rows (`study_j_chain.weights_record`);
  4. the census split beside them, as `adt_census_split.json`, so that RECORDS is a whole source for the package
     (`PERCEPT_ADT_RECORDS`).

**photos**, after study J's extraction (its unit folders, `kept.npz`, `frames.npz` and `j.json` one a sequence, are
J_UNITS): gathers each sequence's `j.json` as `RECORDS/j_records/<sequence>.j.json`, for the sequences with a
deciding row, then writes `study_j_photos.json`, one photo per thing and session unit, drawn from a kept frame of
another session unit (`study_j_chain.photos_record`).

**A subset.** `--sequences` builds the records of some development sequences only, to try the route on a few before
fetching the share (each must be a development sequence of the split). The rows of each sequence are the same as
in the whole share's records; the weights are fitted on the subset's rows alone and the photos drawn among its
sequences alone, so both differ from the whole share's, and each record's status line says it is a subset. Without
`--sequences` the whole development share is built, and every one of its sequences must have route 8's units.

**check** compares two records folders by content, each record's `status` line aside (it names where the records
were built), and exits non-zero if any differs: for a rebuild against an earlier one, or against a colleague's.

ADT's licence does not allow its rows, labels, frames or anything derived from it to be distributed: the records
this writes stay with your copy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import study_j_chain as C  # noqa: E402

SPLIT_NAME = "adt_census_split.json"
GATHERED = "j_records"                    # RECORDS' folder of the gathered j.json files
KINDS = ("manifest", "rows", "weights", "photos")


def _load(p) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def development(split: dict, sequences=None) -> tuple[dict, str]:
    """({sequence: session unit} of the development share or of the named development sequences, the share's label
    for the records' status lines): `development`, or a subset's own label."""
    dev = {s: v["unit"] for s, v in split.items() if v["share"] == "development"}
    if not sequences:
        return dev, "development"
    other = sorted(set(sequences) - set(dev))
    if other:
        raise SystemExit(f"not development sequences of the split: {', '.join(other)}: refused")
    if set(sequences) == set(dev):
        return dev, "development"
    return ({s: dev[s] for s in sorted(set(sequences))},
            f"development subset ({len(set(sequences))} of {len(dev)} sequences)")


def build_rows(units_root, out, split_path, sequences=None) -> dict:
    """Stage 1 to 3 and the split: the records written into `out`; their counts."""
    units_root, out = Path(units_root), Path(out)
    seqs, label = development(_load(split_path)["sequences"], sequences)
    man = C.manifest_record(units_root, seqs, label)
    rows = C.rows_record(man, units_root, seqs, label)
    try:
        weights = C.weights_record(man, units_root, label)
    except np.linalg.LinAlgError:
        raise SystemExit("the cue-balance weights' fit does not converge on these rows (too few, or the two cues "
                         "separate removed from covered exactly): add sequences to the subset") from None
    C.write(out, "manifest", man)
    C.write(out, "rows", rows)
    C.write(out, "weights", weights)
    (out / SPLIT_NAME).write_bytes(Path(split_path).read_bytes())
    deciding = sum(len(v["rows"]) for v in rows["sequences"].values())
    return {"share": label, "sequences": len(man["sequences"]), "eligible": man["rows"], "deciding": deciding}


def build_photos(j_units, out, split_path, rows_path=None) -> dict:
    """Stage 4: each deciding sequence's j.json gathered under its name, then the photos record; its counts."""
    j_units, out = Path(j_units), Path(out)
    rows = _load(rows_path or out / C.NAMES["rows"])
    dev, _ = development(_load(split_path)["sequences"])
    for s, v in rows["sequences"].items():
        if dev.get(s) != v["unit"]:
            raise SystemExit(f"{s}: the rows record's session unit or share is not the split's: refused")
    seqs = {s: v["unit"] for s, v in rows["sequences"].items()}
    label = development(_load(split_path)["sequences"], sorted(seqs))[1]
    want = sorted(s for s, v in rows["sequences"].items() if v["rows"])
    gathered = out / GATHERED
    gathered.mkdir(parents=True, exist_ok=True)
    for p in gathered.glob("*.j.json"):                 # an earlier run's copies of sequences no longer asked about
        if p.name[: -len(".j.json")] not in want:
            p.unlink()
    for s in want:
        src, dst = j_units / s / "j.json", gathered / f"{s}.j.json"
        if src.exists():
            dst.write_bytes(src.read_bytes())
        else:                                           # never let an earlier run's copy stand in for it
            dst.unlink(missing_ok=True)
    rec = C.photos_record(gathered, rows, seqs, label)
    C.write(out, "photos", rec)
    return {"share": label} | {k: rec[k] for k in ("sequences_read", "pairs", "without_photo")}


def check(a, b) -> dict:
    """Each record of folder `a` against folder `b`'s by content, the top-level `status` line aside."""
    out = {}
    for kind, name in [(k, C.NAMES[k]) for k in KINDS] + [("split", SPLIT_NAME)]:
        pa, pb = Path(a) / name, Path(b) / name
        if not (pa.exists() and pb.exists()):
            out[kind] = {"present": False}
            continue
        ba, bb = (p.read_bytes().replace(b"\r\n", b"\n") for p in (pa, pb))
        ja, jb = json.loads(ba), json.loads(bb)
        for j in (ja, jb):
            j.pop("status", None)
        r = {"identical": ja == jb, "bytes_identical": ba == bb, "sha256": hashlib.sha256(ba).hexdigest(),
             "sha256_reference": hashlib.sha256(bb).hexdigest()}
        if not r["identical"]:
            r["keys_differing"] = sorted(k for k in set(ja) | set(jb) if ja.get(k) != jb.get(k))
            sa, sb = ja.get("sequences"), jb.get("sequences")
            if isinstance(sa, dict) and isinstance(sb, dict):
                r["sequences_differing"] = sorted(s for s in set(sa) | set(sb) if sa.get(s) != sb.get(s))
        out[kind] = r
    out["all_identical"] = all(v.get("identical") for v in out.values())
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rows", help="the eligible rows, the deciding rows and the cue-balance weights")
    p.add_argument("units", help="route 8's unit folders (support_real_extract.py's out/units)")
    p.add_argument("out", help="the records folder")
    p.add_argument("--split", required=True, help="the census split (adt_census_split.py's output)")
    p.add_argument("--sequences", default="", help="comma-separated development sequences: a subset")
    p = sub.add_parser("photos", help="gather study J's j.json files and choose the photos")
    p.add_argument("units", help="study J's unit folders (study_j_extract.py's out/units)")
    p.add_argument("out", help="the records folder")
    p.add_argument("--split", required=True)
    p.add_argument("--rows", default=None, help="the rows record (default: the records folder's)")
    p = sub.add_parser("check", help="two records folders compared by content")
    p.add_argument("out")
    p.add_argument("reference")
    a = ap.parse_args(argv)
    if a.cmd == "rows":
        got = build_rows(a.units, a.out, a.split, [s for s in a.sequences.split(",") if s] or None)
    elif a.cmd == "photos":
        got = build_photos(a.units, a.out, a.split, a.rows)
    else:
        got = check(a.out, a.reference)
    print(json.dumps(got, indent=1))
    if a.cmd == "check" and not got["all_identical"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
