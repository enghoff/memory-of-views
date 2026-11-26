"""Aria Digital Twin's (ADT's) development rows as the memory of views reads them (docs/memory-of-views.md,
sections 2 and 4): the frames, the queries and their photos, and **each piece of privileged help made explicitly
from the dataset's truth**. Nothing else in `percept.views` knows the dataset; a part receives arrays and a `Help`.

The rows are study J's 3,754 deciding rows (1,031 removed, 2,723 covered, 26 session units; docs/study-j-join.md):
a thing, the sighting L the question refers to, and a later test frame t at which the thing is out of view. The
frames are study J's extraction of each sequence (`tmp/study_g3/junits/<sequence>/`: every twelfth frame of the
30-a-second stream, 2.5 kept frames a second, as rectified 512-pixel pinhole pictures with ADT's pose; the rows'
own frames L and t; ADT's instance maps and rendered depth). ADT's held-out share is never read here.

What is the task's own input, what is help, and what is scoring only:
  - **the task**: the kept frames before t (the video), the photo of the thing (one per thing and session unit,
    taken from another unit) and the current frame t;
  - **help** (`help_for`): (a) the search window, the thing's stay at its place from ADT's truth; (b) the supplied
    sighting, frame L and ADT's outline of the thing there; (c) ADT's camera poses;
  - **scoring only**, never passed to the system: the label, the session unit and its fitting half, the cue-balance
    weight, ADT's instance map (whether a returned region is the thing).
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from percept.views.inputs import Camera, Frame, Help, Photo, Poses, Query, Sighting

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Source:
    """Where the rows are read from (docs/s6-rows.md): `records`, the folder holding the row
    records (study_j_rows.json, study_j_photos.json, cue_balance_weights.json, adt_census_split.json), and `units`,
    the extraction's unit folders, one a sequence. Development's are the project's experiments/ and
    tmp/study_g3/junits; another share's are the folders the extraction
    chain wrote for it (the held-out share's, read once; or a rehearsal on held-back development units)."""
    records: Path
    units: Path
    name: str = "development"


_USING: list = []                                 # the sources `using` has set, innermost last


def development() -> Source:
    """The project's own development folders, whatever the current source: for readers of development's saved
    outputs (the per-half depth constants, `adt_saved.scales`), which stay development's on any share."""
    return Source(ROOT / "experiments", ROOT / "tmp" / "study_g3" / "junits", "development")


def source() -> Source:
    """The source every reader here uses: the innermost `using`, else $PERCEPT_ADT_RECORDS and $PERCEPT_ADT_UNITS
    where either is set (named "environment"), else development."""
    if _USING:
        return _USING[-1]
    rec, units = os.environ.get("PERCEPT_ADT_RECORDS"), os.environ.get("PERCEPT_ADT_UNITS")
    return Source(Path(rec or ROOT / "experiments"), Path(units or ROOT / "tmp" / "study_g3" / "junits"),
                  "environment" if rec or units else "development")


class using:
    """`with adt.using(src): ...` reads `src` inside the block (None leaves the source as it is)."""

    def __init__(self, src: Source | None):
        self.src = src

    def __enter__(self):
        if self.src is not None:
            _USING.append(self.src)
        return self.src

    def __exit__(self, *exc):
        if self.src is not None:
            _USING.remove(self.src)


def add_source_args(ap, records: str = "--records", units: str = "--units") -> None:
    """A stage's command line: `--records DIR --units DIR [--source-name NAME]`, both folders or neither (neither:
    the default source, development unless the environment names another). A stage whose own options already use
    one of the names passes others."""
    ap.add_argument(records, dest="source_records", default=None, help="the folder of the rows, photos and weights "
                    "records (default: development's, or $PERCEPT_ADT_RECORDS)")
    ap.add_argument(units, dest="source_units", default=None, help="the extraction's unit folders (default: "
                    "development's, or $PERCEPT_ADT_UNITS)")
    ap.add_argument("--source-name", dest="source_name", default="other",
                    help="what the two folders hold (reading, rehearsal, ...)")


def source_from_args(a) -> Source | None:
    rec, units = getattr(a, "source_records", None), getattr(a, "source_units", None)
    if (rec is None) != (units is None):
        raise SystemExit("--records and --units go together")
    return None if rec is None else Source(Path(rec), Path(units), a.source_name)


def records_dir() -> Path:
    """The folder holding the row records (the rows, the photos, the cue-balance weights, the census split): the
    source's (`source`): $PERCEPT_ADT_RECORDS, else the project's experiments/, unless a stage was given another.
    They are derived from ADT, so a copy of this package carries none: a reader rebuilds them from their own
    licensed copy (docs/rebuilding-rows.md)."""
    return source().records


def units_dir() -> Path:
    """The extraction's unit folders, one a sequence, of the source: $PERCEPT_ADT_UNITS, else the project's
    tmp/study_g3/junits, unless a stage was given another."""
    return source().units


def _record(name: str) -> dict:
    path = records_dir() / name
    if not path.exists():
        raise FileNotFoundError(f"{name} is not in {path.parent}: set PERCEPT_ADT_RECORDS to the folder holding the "
                                "rows rebuilt from your own copy of ADT (docs/rebuilding-rows.md)")
    return json.loads(path.read_text())


RECORDS = records_dir()                           # as resolved at import, for callers that name a record beside them
UNITS = units_dir()
SIZE = 512                                        # the rectified frame's side in pixels
FPS = 30.0                                        # ADT's RGB stream
STEP = 12                                         # the store's kept-frame grid: 2.5 kept frames a second
PHOTO_PAD = 1.0                                   # the photo's declared window: its box widened by its own size
LABEL = {"removed": 0, "covered": 1}
SOURCES = {"search_window": "ADT truth: the thing's stay at its place, cut before the test frame (study J's oracle window)",
           "sighting": "ADT truth: the sighting L the question refers to and ADT's mask of the thing there",
           "poses": "ADT's camera trajectory",
           "sighting_time": "ADT truth: the frame number of the sighting L the question refers to, alone (step S2's arm T)"}


def unit_folds() -> dict:
    """The fixed halves of the development session units (study G's rule: units sorted, hashed, alternate ranks),
    and every other unit the source's rows ask about in fold 0: S6 reads a held-out set as one fold
    (docs/s6-confirmation.md, section 5), and every stage run on another share takes S6's single depth constants
    (`--scales`), so the fold of such a unit selects nothing. On development, and on a rehearsal (whose units are
    development's), this is the development halves alone, as before."""
    split = _record("adt_census_split.json")["sequences"]
    units = sorted({v["unit"] for v in split.values() if v["share"] == "development"})
    h = np.array([int(hashlib.sha1(u.encode()).hexdigest()[:8], 16) for u in units])
    fold = np.zeros(len(units), int)
    fold[np.argsort(h)[1::2]] = 1
    out = {u: int(f) for u, f in zip(units, fold)}
    return out | {u: 0 for u in sorted({r["unit"] for r in rows()} - set(out))}


def rows() -> list[dict]:
    """Every deciding row in the studies' order (sequences sorted, rows in manifest order): seq, unit, row, uid, L,
    t, label, event and the thing's box in the world."""
    rec = _record("study_j_rows.json")
    return [{"seq": s, "unit": v["unit"], **r} for s, v in sorted(rec["sequences"].items()) for r in v["rows"]]


def sequences() -> list[str]:
    return sorted({r["seq"] for r in rows()})


def photos() -> dict:
    """{(uid, unit): photo record} -- the photo of a thing for the rows of one session unit: its sequence (another
    unit's), kept frame and the thing's visible box there."""
    rec = _record("study_j_photos.json")["photos"]
    return {(int(p["uid"]), p["unit"]): p for p in rec if p.get("seq") is not None}


@dataclass
class Scoring:
    """What the instrument needs about the rows, in the rows' order; never passed to the system."""
    label: np.ndarray            # 0 removed, 1 covered
    unit: np.ndarray             # index into unit_names
    unit_names: list
    fold: np.ndarray             # the unit's fixed half
    w1: np.ndarray               # study V's committed overlap weights on the two construction cues
    gap_s: np.ndarray            # the cue: seconds from L to t
    area_px: np.ndarray          # the cue: the thing's mask area at L, pixels
    ident: list                  # (seq, row, L, t)


def scoring(rs: list[dict] | None = None) -> Scoring:
    rs = rows() if rs is None else rs
    folds = unit_folds()
    names = sorted({r["unit"] for r in rs})
    rec = _record("cue_balance_weights.json")
    ix = {tuple(k): i for i, k in enumerate(rec["key"])}
    pick = []
    for r in rs:
        i = ix[(r["seq"], int(r["row"]), int(r["L"]), int(r["t"]))]
        if rec["label"][i] != r["label"]:
            raise ValueError(f"row {r['seq']} {r['row']}: its label is not the weights record's")
        pick.append(i)
    col = lambda k: np.array([rec[k][i] for i in pick], float)   # noqa: E731
    return Scoring(np.array([LABEL[r["label"]] for r in rs]), np.array([names.index(r["unit"]) for r in rs]), names,
                   np.array([folds[r["unit"]] for r in rs]), col("w"), col("gap_s"), col("area_px"),
                   [(r["seq"], int(r["row"]), int(r["L"]), int(r["t"])) for r in rs])


# -- one sequence's frames and truth -------------------------------------------------------------------------------

def _jpeg_rgb(buf) -> np.ndarray:
    import cv2
    return cv2.cvtColor(cv2.imdecode(np.asarray(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class Unit:
    """One sequence's extraction. The video is `kept` (frame numbers) with `rgb`, and `jpeg` for a kept frame's
    stored bytes; everything else here is truth, reached only through `help_for` or by the scoring."""

    def __init__(self, seq: str, root: Path | None = None, truth: bool = True):
        self.dir = Path(root or units_dir()) / seq
        self.j = json.loads((self.dir / "j.json").read_text())
        self.seq, self.unit = self.j["record"]["sequence"], self.j["record"]["session_unit"]
        self.camera = Camera(np.array(self.j["record"]["K"], float), (SIZE, SIZE),
                             "ADT's RGB camera rectified to a 512-pixel pinhole, focal 256 (study J's extraction)")
        z = np.load(self.dir / "kept.npz")
        self.kept = [int(f) for f in z["idx"]]
        self._kpos = {f: n for n, f in enumerate(self.kept)}
        self._kc2w, self._krgb, self._koff = z["c2w"], z["rgb"], z["rgb_off"]
        self._inst = z["inst"] if truth else None
        self._upos = {int(u): j for j, u in enumerate(z["uids"])}
        self._dpos = {int(f): n for n, f in enumerate(z["depth_idx"])}
        self._dmm = z["depth_mm"] if truth else None
        f = np.load(self.dir / "frames.npz")
        self._fpos = {int(x): n for n, x in enumerate(f["idx"])}
        self._fc2w, self._frgb, self._foff = f["c2w"], f["rgb"], f["rgb_off"]
        self._fdmm = f["depth_mm"] if truth else None
        self._fmask = {(int(a), int(b)): m for (a, b), m in zip(f["mask_key"], f["mask_bits"])}
        self.windows = {int(w["row"]): w for w in self.j["rows"]}

    # the video
    def jpeg(self, f: int) -> bytes:
        if f in self._kpos:
            n = self._kpos[f]
            return self._krgb[self._koff[n]:self._koff[n + 1]].tobytes()
        n = self._fpos[f]
        return self._frgb[self._foff[n]:self._foff[n + 1]].tobytes()

    def rgb(self, f: int) -> np.ndarray:
        return _jpeg_rgb(np.frombuffer(self.jpeg(f), np.uint8))

    def frame(self, f: int) -> Frame:
        return Frame(int(f), self.rgb(f), int(f) / FPS)

    # truth
    def c2w(self, f: int) -> np.ndarray:
        return self._kc2w[self._kpos[f]] if f in self._kpos else self._fc2w[self._fpos[f]]

    def poses(self, frames) -> Poses:
        return Poses({int(f): np.asarray(self.c2w(int(f)), float) for f in frames}, SOURCES["poses"])

    def rendered(self, f: int) -> np.ndarray | None:
        """ADT's rendered depth in metres (0 where there is none); None where the extraction kept none."""
        if f in self._fpos:
            return self._fdmm[self._fpos[f]].astype(np.float32) / 1000.0
        if f in self._dpos:
            return self._dmm[self._dpos[f]].astype(np.float32) / 1000.0
        return None

    def adt_mask(self, f: int, uid: int) -> np.ndarray | None:
        """ADT's mask of the thing: the row frame's own at L, else the kept frame's instance map."""
        if (f, int(uid)) in self._fmask:
            return np.unpackbits(np.asarray(self._fmask[(f, int(uid))], np.uint8))[:SIZE * SIZE].reshape(SIZE, SIZE).astype(bool)
        if f in self._kpos and self._inst is not None:
            j = self._upos.get(int(uid))
            return np.zeros((SIZE, SIZE), bool) if j is None else self._inst[self._kpos[f]] == j
        return None

    def is_thing(self, f: int, box, uid: int, iou: float = 0.5, min_px: int = 25) -> bool:
        """Scoring only: whether a region's box on kept frame f is the thing (its box overlaps the thing's visible
        box at `iou` or more and the thing shows at least `min_px` pixels), by ADT's instance map."""
        j = self._upos.get(int(uid))
        if j is None:
            return False
        v, u = np.nonzero(self._inst[self._kpos[f]] == j)
        if len(v) < min_px:
            return False
        tb = (float(u.min()), float(v.min()), float(u.max()) + 1.0, float(v.max()) + 1.0)
        return box_iou(box, tb) >= iou - 1e-12


def box_iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


# -- queries and help ----------------------------------------------------------------------------------------------

def photo_window(box, width: int, height: int, pad: float = PHOTO_PAD) -> tuple[int, int, int, int]:
    """The photo's declared window: its box widened by `pad` times its width and height on each side, rasterised
    outwards and clipped to the frame. No pixel outside it is read."""
    import math
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1, y1, x2, y2 = box[0] - pad * bw, box[1] - pad * bh, box[2] + pad * bw, box[3] + pad * bh
    x1, y1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
    x2, y2 = min(width, int(math.ceil(x2))), min(height, int(math.ceil(y2)))
    return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)


def photo_of(row: dict, ph: dict, units: dict | None = None) -> Photo | None:
    """The row's photo, read from its own sequence's kept frame; None when the thing has none for this unit."""
    p = ph.get((int(row["uid"]), row["unit"]))
    if p is None:
        return None
    U = (units or {}).get(p["seq"]) or Unit(p["seq"], truth=False)
    box = tuple(float(x) for x in p["box"])
    return Photo(U.rgb(int(p["frame"])), box, photo_window(box, SIZE, SIZE),
                 f"{p['seq']} frame {int(p['frame'])}: the thing in another session unit, at least 80% visible")


def query_id(row: dict) -> str:
    return f"{row['seq']}|{int(row['row'])}"


def query_of(U: Unit, row: dict, photo: Photo | None) -> Query:
    return Query(query_id(row), photo, U.frame(int(row["t"])), U.camera)


def help_for(U: Unit, row: dict, window: bool = False, sighting: bool = False, poses: bool = False,
             sighting_time: bool = False, pose_L: bool = True) -> Help:
    """The help a run declares for one row, each piece asked for by name and made from ADT's truth. The poses, when
    given, cover every kept frame before t, L and t: what a lookup or a comparison may read. With `pose_L=False` (step
    S2's arms) L's pose is left out unless L is itself a kept frame, since its presence alone says when the rest
    ended; `sighting_time` passes L's frame number alone (S2's arm T)."""
    t, L, uid = int(row["t"]), int(row["L"]), int(row["uid"])
    h = Help()
    if window:
        w = U.windows[int(row["row"])]["window"]
        h = h.with_(search_window=None if w is None else (int(w[0]), int(w[1])), source=SOURCES["search_window"])
    if sighting:
        mk = U.adt_mask(L, uid)
        h = h.with_(sighting=None if mk is None else Sighting(U.frame(L), mk), source=SOURCES["sighting"])
    if poses:
        fr = [f for f in U.kept if f < t] + ([L] if pose_L else []) + [t]
        h = h.with_(poses=U.poses(fr), source=SOURCES["poses"])
    if sighting_time:
        h = h.with_(sighting_time=L, source=SOURCES["sighting_time"])
    return h
