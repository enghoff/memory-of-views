"""The fresh-rows split of MultiScan's rescanned rooms (docs/fresh-rows-pilot.md, "A frozen fresh set").

    python -I split.py DIR       (DIR holds scans_split.csv and geo/) -> experiments/fresh_rows/split.json

development: the authors' validation rooms (the label audit reads their frames);
confirmation: the authors' test rooms and the train rooms whose salted hash falls below CONFIRM_TRAIN_SHARE;
training: the other train rooms (free for development and for training a learned reader).
The salt is fixed here, before any confirmation frame exists; the rooms are MultiScan's public scene ids.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

SALT = "fresh-rows-split-2026-11-21"
CONFIRM_TRAIN_SHARE = 0.5


def u(room: str) -> float:
    return int(hashlib.sha256(f"{SALT}|{room}".encode()).hexdigest()[:12], 16) / 16 ** 12


def main():
    D = Path(sys.argv[1])
    sp = {}
    for r in csv.DictReader(open(D / "scans_split.csv")):
        if r["split"]:
            sp[r["scanId"][:11]] = r["split"]
    rescanned = sorted(p.stem for p in (D / "geo").glob("*.json"))
    out = {"salt": SALT, "confirm_train_share": CONFIRM_TRAIN_SHARE, "development": [], "confirmation": [], "training": []}
    for room in rescanned:
        s = sp.get(room)
        if s == "val":
            out["development"].append(room)
        elif s == "test" or (s == "train" and u(room) < CONFIRM_TRAIN_SHARE):
            out["confirmation"].append(room)
        else:
            out["training"].append(room)
    Path(__file__).with_name("split.json").write_text(json.dumps(out, indent=1))
    print({k: len(v) for k, v in out.items() if isinstance(v, list)})


if __name__ == "__main__":
    main()
