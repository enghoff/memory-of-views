"""The memory of views' command line (docs/memory-of-views.md).

    python -m percept.views calibrate [--configuration earlier|realtime|every-frame] [--out FILE]
    python -m percept.views write   SEQ STORES [--configuration realtime] [--writer sam3|sam21] [--boxes 50] [--sam CKPT]
    python -m percept.views answer  SEQ [--configuration realtime] [--models live|saved] [--stores DIR] [--rows 3,5]
                                        [--cals F] [--watch-cals F] [--sam CKPT] --out FILE
    python -m percept.views score   FILE [FILE ...] [--subset]              # the instrument on answer records

From your own rows to scored answers, with no record of the project's (docs/rebuilding-rows.md, steps 8 to 10):

    python -m percept.views evidence SEQ STORES --out FILE [--configuration realtime] [--depth-scale X] [--rows 3,5]
    python -m percept.views calibrate --configuration realtime --evidence FILE [FILE ...] [--out-dir DIR] [--force]
    python -m percept.views call    --evidence FILE [FILE ...] --out FILE [--configuration realtime]
                                        [--cals F] [--watch-cals F]

`evidence` runs the answer path on a card with no fitted point: every row's comparison (the free share at each of
the rule's 9 margins) and, where there is a sighting, the watch at each of its 7 thresholds. It collects calibration
evidence and its run time is not the answer's latency. `calibrate --evidence` fits both records from the evidence of
every row of the records folder; `call` calls the rows from their evidence under the records, card-free.

Also:

    python -m percept.views parity  [--configuration realtime] [--out FILE]  # evidence.py: card-free, the reading's calls
    python -m percept.views parity  replay|summary|executed ...             # parity.py and execute_summary.py
    python -m percept.views execute photos|first|second|write ...           # execute.py: the passes run on a card
    python -m percept.views cost                                            # the costs the execution measured
    python -m percept.views watch calibrate|answer ...                      # watch.py: the watch and the rule G(k)

Sequences are Aria Digital Twin's development sequences in study J's extraction; the help each answer uses is
declared in its manifest. `--configuration` (config.py) selects how the program runs: `realtime`, the default, is the
measured real-time system (the two-view model's own positions, the walk capped at 4 kept frames, the watch replaying
every second kept frame, a replay limit of 342 kept frames, G(2), SAM 3's writer at 50 boxes; live models on a
card); `every-frame` replays every kept frame with the walk capped at 8; `earlier` is the dataset's positions, which
`answer --models saved` runs with no card. Each setting can be overridden (`--walk-cap`, `--stride`,
`--replay-limit`, `--k`, `--positions`, `--writer`, `--boxes`, `--tracker`). The calibrations are the
configuration's records in the records folder unless `--cals` and `--watch-cals` name others; none is shipped.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "watch":
        from percept.views import watch
        sys.argv = ["percept.views.watch"] + sys.argv[2:]
        return watch.main()
    if len(sys.argv) > 1 and sys.argv[1] == "parity" and (len(sys.argv) == 2 or sys.argv[2].startswith("-")):
        from percept.views import evidence
        return evidence.main(sys.argv[2:])
    if len(sys.argv) > 1 and sys.argv[1] in ("parity", "execute"):
        from percept.views import execute, execute_summary, parity
        which, rest = sys.argv[1], sys.argv[2:]
        if which == "parity" and rest[:1] == ["executed"]:
            sys.argv = ["percept.views.execute_summary"] + rest[1:]
            return execute_summary.main()
        sys.argv = [f"percept.views.{which}"] + rest
        return (parity if which == "parity" else execute).main()
    from percept.views import config as CF, run
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("calibrate")
    p.add_argument("--configuration", default="earlier", choices=sorted(CF.CONFIGURATIONS),
                   help="earlier (the default here): the dataset-positions record from the replay's evidence; "
                        "realtime or every-frame: their records from the saved development evidence (evidence.py)")
    p.add_argument("--out", default=None, help=f"default: the configuration's record ({run.CALIBRATION.name} for earlier)")
    p.add_argument("--evidence", nargs="+", default=None,
                   help="evidence records (`evidence`'s files) of every row of the records folder: both records "
                        "fitted from them alone (realtime or every-frame)")
    p.add_argument("--out-dir", dest="out_dir", default=None, help="with --evidence: where the records go (default: "
                                                                   "the records folder)")
    p.add_argument("--force", action="store_true", help="with --evidence: replace records that hold another fit")
    p = sub.add_parser("call", help="each row called from its evidence under the calibration records (card-free)")
    p.add_argument("--evidence", nargs="+", required=True)
    p.add_argument("--configuration", default=CF.DEFAULT, choices=sorted(CF.CONFIGURATIONS))
    p.add_argument("--cals", default=None)
    p.add_argument("--watch-cals", dest="watch_cals", default=None)
    p.add_argument("--out", required=True)
    p = sub.add_parser("write")
    p.add_argument("seq")
    p.add_argument("stores")
    p.add_argument("--configuration", default=CF.DEFAULT, choices=sorted(CF.CONFIGURATIONS),
                   help=f"the writer and its boxes come from it (default {CF.DEFAULT}: SAM 3, 50 boxes)")
    p.add_argument("--sam", default=None, help="the writer's checkpoint (default: its pinned file in $PERCEPT_WEIGHTS or weights/)")
    p.add_argument("--writer", default=None, choices=("sam3", "sam21"), help="override the configuration's writer")
    p.add_argument("--boxes", type=int, default=None, help="sam3: boxes kept a kept frame (override)")
    p.add_argument("--device", default="cuda")
    p = sub.add_parser("answer")
    p.add_argument("seq")
    CF.add_args(p, calibrations=True)
    p.add_argument("--config", default="place+pair", choices=sorted(run.CONFIGS),
                   help="the lookup and the two-view model (own positions run place+pair)")
    p.add_argument("--models", default=None, choices=("saved", "live"),
                   help="default: live where the configuration has own positions, saved otherwise")
    p.add_argument("--stores", default=None)
    p.add_argument("--rows", default="")
    p.add_argument("--sam", default=None, help="the watch's SAM 2.1 checkpoint (default: its pinned file)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p = sub.add_parser("evidence", help="each row's evidence, no calibration read (docs/rebuilding-rows.md, step 8)")
    p.add_argument("seq")
    p.add_argument("stores")
    CF.add_args(p)
    p.add_argument("--depth-scale", dest="depth_scale", type=float, default=None,
                   help="a single depth constant of your own in place of the configuration's (the two-view model's "
                        "own scale, 1.0)")
    p.add_argument("--rows", default="")
    p.add_argument("--sam", default=None, help="the watch's SAM 2.1 checkpoint (default: its pinned file)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    p = sub.add_parser("score")
    p.add_argument("files", nargs="+")
    p.add_argument("--subset", action="store_true")
    p = sub.add_parser("cost")
    p.add_argument("--record", default=str(run.adt.RECORDS / "views_parity_execution.json"))
    a = ap.parse_args()
    if a.cmd == "calibrate" and a.evidence:
        from percept.views import evidence
        got = evidence.calibrate_from_evidence(CF.get(a.configuration), a.evidence, a.out_dir, a.force)
        print(json.dumps(got, indent=1))
    elif a.cmd == "calibrate":
        if a.configuration == "earlier":
            out = a.out or str(run.CALIBRATION)
            Path(out).write_text(json.dumps(run.fit_calibrations(), indent=1))
            print(f"wrote {out}")
        else:
            from percept.views import evidence
            print(json.dumps(evidence.write_calibrations(a.configuration, a.out), indent=1))
    elif a.cmd == "write":
        c = CF.override(CF.get(a.configuration), writer=a.writer, boxes=a.boxes)
        print(json.dumps(run.write_adt(a.seq, Path(a.stores), a.sam, a.device, writer=c.writer, boxes=c.boxes), indent=1))
    elif a.cmd == "answer":
        c = CF.with_calibration_files(CF.from_args(a), a.cals, a.watch_cals)     # files given: recorded as overrides
        rows = [int(x) for x in a.rows.split(",") if x] or None
        models = a.models or ("live" if c.positions == "own" else "saved")
        cals, wcals = None, None                                                  # read by answer_adt, as needed
        sam = a.sam
        if c.k is not None and sam is None and c.tracker != "saved":
            from percept.views import weights as WG
            sam = str(WG.checkpoint(WG.SAM21))
        got = run.answer_adt(a.seq, a.config, rows, cals, models, a.stores, a.device, sam_ckpt=sam,
                             watch_cals=wcals, configuration=c)
        Path(a.out).write_text("".join(json.dumps(x) + "\n" for x in got))
        print(f"{len(got)} answers: {sum(x['gone'] for x in got)} gone; wrote {a.out}")
    elif a.cmd == "evidence":
        c = CF.override(CF.from_args(a), depth_scale=a.depth_scale)
        rows = [int(x) for x in a.rows.split(",") if x] or None
        sam = a.sam
        if sam is None and c.tracker != "saved":
            from percept.views import weights as WG
            sam = str(WG.checkpoint(WG.SAM21))
        got = run.answer_adt(a.seq, "place+pair", rows, None, "live", a.stores, a.device, sam_ckpt=sam,
                             configuration=c, evidence=True)
        Path(a.out).write_text("".join(json.dumps(x, default=_plain) + "\n" for x in got))
        print(f"{len(got)} rows' evidence ({sum(x['watch'] is not None for x in got)} with the watch's); wrote {a.out}")
    elif a.cmd == "call":
        from percept.views import evidence
        got = evidence.call_from_evidence(CF.get(a.configuration), a.evidence, a.cals, a.watch_cals)
        Path(a.out).write_text("".join(json.dumps(x, default=_plain) + "\n" for x in got))
        print(f"{len(got)} rows called from their evidence: {sum(x['gone'] for x in got)} gone; wrote {a.out}")
    elif a.cmd == "score":
        ans = [json.loads(line) for f in a.files for line in Path(f).read_text().splitlines() if line.strip()]
        print(json.dumps(run.score_adt(ans, a.subset), indent=1))
    elif a.cmd == "cost":
        print(json.dumps(json.loads(Path(a.record).read_text())["costs"], indent=1))


def _plain(x):
    """numpy's numbers and arrays as JSON's."""
    import numpy as np
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"{type(x).__name__} is not JSON")


if __name__ == "__main__":
    main()
