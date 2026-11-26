"""The configurations the memory of views runs in, by name (docs/memory-of-views.md). A configuration fixes
how the program runs -- where its positions come from, how far the walk looks, how the watch replays and when a
question goes to it, and how the store is written -- and names the calibration records it is answered under. It
carries no fitted value: the operating points and the watch's thresholds are fitted on the development rows and kept
in the records folder (`adt.records_dir()`), not in the package.

    realtime      the default: the two-view model's own positions, the walk capped at 4 kept frames, the watch
                  replaying every second kept frame after the sighting, a replay limit of 342 kept frames beyond which
                  the comparison answers, the rule G(2), SAM 3's writer at 50 boxes, the last sighting a declared input.
                  J 0.688 on the development rows (0.628 to 0.751), within the 2.0 s answer bar on an RTX 5090.
    every-frame   the same with the watch replaying every kept frame and the walk capped at 8: J 0.763 (0.709 to
                  0.819), but over the answer bar (2.47 s at the 95th percentile on an RTX 5090).
    earlier       the dataset's positions (help c), every kept frame, no replay limit: what the commands ran before.

Each setting can be overridden on the command line (`add_args`); an overridden configuration is still answered under
its named calibrations, which were fitted for the settings as named.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT = "realtime"


@dataclass(frozen=True)
class Configuration:
    name: str
    positions: str                    # "own": the two-view model's own relative poses; "dataset": the dataset's (help c)
    walk_cap: int | None              # own positions: the walk's cap, in kept frames tested (near-first, 40 s window)
    walk_margin_m: float              # own positions: the walk's margin around the lifted place, metres
    watch_stride: int                 # the watch replays every stride-th kept frame after the sighting
    replay_limit: int | None          # kept frames between the sighting and the question beyond which the comparison answers
    k: int | None                     # the rule G(k): fewer than k kept frames between -> the comparison; None: no watch
    writer: str                       # the store's writer ("sam3" or "sam21")
    boxes: int                        # sam3: boxes kept a kept frame
    tracker: str                      # the watch's tracker: on a card "cached" (features kept from the write) or "sam21";
                                      # "saved": saved tracks, no card
    sighting: str                     # the last sighting: "declared", an input the caller gives (help b)
    depth_scale: float | None         # the comparison's depth scale where it is not fitted: own positions read the
                                      # two-view model's own (1.0); None: per-half constants held in the record
    cals: str                         # the comparison's calibration record, by name in the records folder
    watch_cals: str | None            # the watch's calibration record, by name in the records folder
    measured: str                     # what this configuration gave on the development rows, and where it is recorded
    overridden: tuple = ()            # the settings changed from the named configuration on the command line


CONFIGURATIONS = {
    "realtime": Configuration(
        "realtime", positions="own", walk_cap=4, walk_margin_m=0.15, watch_stride=2, replay_limit=342, k=2,
        writer="sam3", boxes=50, tracker="cached", sighting="declared", depth_scale=1.0,
        cals="views_calibration_realtime.json", watch_cals="views_watch6p_s2_calibration.json",
        measured="J 0.68789 (w1, cross-fitted; 0.628 to 0.751) on the 3,754 development rows: "
                 "experiments/s4_stride_reading.json, G(2) with B at 4 and 6P at stride 2"),
    "every-frame": Configuration(
        "every-frame", positions="own", walk_cap=8, walk_margin_m=0.15, watch_stride=1, replay_limit=342, k=2,
        writer="sam3", boxes=50, tracker="cached", sighting="declared", depth_scale=1.0,
        cals="views_calibration_every-frame.json", watch_cals="views_watch6p_calibration.json",
        measured="J 0.76298 (w1, cross-fitted; 0.709 to 0.819) on the 3,754 development rows: "
                 "experiments/arm6p_reading.json, G(2) with B and 6P"),
    "earlier": Configuration(
        "earlier", positions="dataset", walk_cap=None, walk_margin_m=0.15, watch_stride=1, replay_limit=None, k=None,
        writer="sam21", boxes=50, tracker="saved", sighting="declared", depth_scale=None,
        cals="views_calibration.json", watch_cals="views_watch_calibration.json",
        measured="the comparison alone, place+pair, J 0.578 (experiments/views_calibration.json); "
                 "with `watch answer`, G(k) on study T's tracks"),
}

# the command-line options and the field each sets (None given: the configuration's own)
_OPTIONS = (("--positions", "positions", str, ("own", "dataset")),
            ("--walk-cap", "walk_cap", int, None),
            ("--stride", "watch_stride", int, None),
            ("--replay-limit", "replay_limit", int, None),
            ("--k", "k", int, None),
            ("--writer", "writer", str, ("sam3", "sam21")),
            ("--boxes", "boxes", int, None),
            ("--tracker", "tracker", str, ("cached", "sam21", "saved")))


def get(name: str | None = None) -> Configuration:
    """The configuration of that name (`realtime` by default); an unknown name is refused."""
    name = DEFAULT if name is None else name
    if name not in CONFIGURATIONS:
        raise KeyError(f"no configuration {name!r}: one of {', '.join(CONFIGURATIONS)}")
    return CONFIGURATIONS[name]


def override(c: Configuration, **changes) -> Configuration:
    """`c` with the settings given changed, each recorded in `overridden` where it differs from the named one."""
    changes = {k: v for k, v in changes.items() if v is not None}
    if "replay_limit" in changes and changes["replay_limit"] <= 0:
        changes["replay_limit"] = None                               # 0 on the command line: no limit
    if "k" in changes and changes["k"] <= 0:
        changes["k"] = None
    out = dataclasses.replace(c, **changes)
    base = get(c.name)
    diff = tuple(sorted({f.name for f in dataclasses.fields(Configuration)
                         if f.name not in ("name", "overridden") and getattr(out, f.name) != getattr(base, f.name)}))
    return dataclasses.replace(out, overridden=diff)


def add_args(ap: argparse.ArgumentParser, calibrations: bool = False) -> None:
    """The options that select a configuration and override each setting; with `calibrations`, `--cals` and
    `--watch-cals` too."""
    ap.add_argument("--configuration", default=DEFAULT, choices=sorted(CONFIGURATIONS),
                    help=f"the configuration (default {DEFAULT}); see percept/views/config.py")
    for opt, field, typ, choices in _OPTIONS:
        ap.add_argument(opt, dest=f"cfg_{field}", type=typ, default=None, choices=choices,
                        help=f"override the configuration's {field.replace('_', ' ')}"
                             + (" (0: none)" if field in ("replay_limit", "k") else ""))
    if calibrations:
        ap.add_argument("--cals", default=None, help="the comparison's calibration record (default: the "
                                                     "configuration's, in the records folder)")
        ap.add_argument("--watch-cals", dest="watch_cals", default=None,
                        help="the watch's calibration record (default: the configuration's, in the records folder)")


def from_args(a: argparse.Namespace) -> Configuration:
    return override(get(a.configuration), **{f: getattr(a, f"cfg_{f}") for _, f, _, _ in _OPTIONS})


def calibrate_command(c: Configuration) -> str:
    return f"python -m percept.views calibrate --configuration {c.name}"


def with_calibration_files(c: Configuration, cals: str | Path | None = None,
                           watch_cals: str | Path | None = None) -> Configuration:
    """`c` answered under the calibration files given (each resolved to a full path), recorded as overrides."""
    return override(c, cals=None if cals is None else str(Path(cals).resolve()),
                    watch_cals=None if watch_cals is None else str(Path(watch_cals).resolve()))


def load_record(c: Configuration, which: str, given: str | Path | None = None,
                records: str | Path | None = None) -> dict | None:
    """One calibration record of `c` (`which` is "cals", the comparison's, or "watch_cals", the watch's): the file
    given, else the configuration's own (a name in the records folder, or a full path where it was overridden). A
    missing one is refused, saying how it is made: the points are fitted on labelled development rows, so a copy of
    the package carries none."""
    name = getattr(c, which)
    if given is None and name is None:
        return None
    if records is None:
        from percept.views import adt
        records = adt.records_dir()
    path = Path(given) if given is not None else Path(records) / name
    if not path.exists():
        flag = "--cals" if which == "cals" else "--watch-cals"
        raise SystemExit(
            f"the {c.name} configuration's calibration {path.name} is not in {path.parent}. Its points are fitted on "
            f"labelled development rows and no copy of the package carries them: fit them with "
            f"`{calibrate_command(c)}` (from the development rows' evidence), or give the file with {flag}")
    return json.loads(path.read_text())


def load_calibrations(c: Configuration, cals: str | Path | None = None, watch_cals: str | Path | None = None,
                      records: str | Path | None = None, watch: bool = True) -> tuple[dict, dict | None]:
    """The comparison's and (with `watch`) the watch's calibration records for `c` (`load_record`)."""
    return (load_record(c, "cals", cals, records),
            load_record(c, "watch_cals", watch_cals, records) if watch or watch_cals is not None else None)
