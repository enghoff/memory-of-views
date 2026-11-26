"""The studies' saved outputs on Aria Digital Twin's development rows, read for parity (docs/memory-of-views.md,
section 6): study J's stores, store coverage's and study W's D3 vectors, J2's and W's selections and regenerated
masks, W's pair and depth maps, and the feature tables the recorded readings were read from. Nothing here is used
when the program runs on video; it exists so that each part of the program can be held to the study's output of
that part, and so that a store a study wrote can be imported and declared as such.

Where they are (outside git): `runs/study_j/pod/home` (J: stores, features), `runs/study_j2/home` (J2: selections,
masks, features), `runs/study_w/home` (W: places, extra vectors, selections, masks, features), and under
`tmp` (its `views` folder) copies from the project's archive of store coverage's vectors (`dvec_s224`) and W's maps (`w_pairs`,
`w_da2`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from percept.views import adt

ROOT = adt.ROOT
J_HOME = ROOT / "runs" / "study_j" / "pod" / "home"
J2_HOME = ROOT / "runs" / "study_j2" / "home"
W_HOME = ROOT / "runs" / "study_w" / "home"
PRIV = {"Ppriv_g2": (ROOT / "runs" / "revisit_geometry_g2" / "adt", "G1M"),
        "G0priv": (ROOT / "runs" / "revisit_geometry" / "gpu-3", "G0")}
DVEC = ROOT / "tmp" / "views" / "dvec_s224"            # store coverage's D3 vectors
W_PAIRS = ROOT / "tmp" / "views" / "w_pairs"           # W's pair maps
W_DA2 = ROOT / "tmp" / "views" / "w_da2"               # W's Depth Anything maps
SIZE = adt.SIZE
COLS = ("u_ab", "has_foot")


# -- feature tables ------------------------------------------------------------------------------------------------

def tables(home: Path, rs: list[dict] | None = None) -> dict:
    """{half: {column: array}} of a study home's feature tables (`feat-<half>/<sequence>/features.npz`), every
    column, refused unless their rows are the rows file's in its order."""
    rs = adt.rows() if rs is None else rs
    want = [(r["seq"], int(r["row"]), int(r["L"]), int(r["t"])) for r in rs]
    out = {}
    for h in (0, 1):
        cols, ident = {}, []
        for s in sorted({w[0] for w in want}):
            with np.load(Path(home) / f"feat-{h}" / s / "features.npz") as z:
                for k in z.files:
                    if k not in ("meta", "perfect", "scales"):
                        cols.setdefault(k, []).append(z[k])
                ident += [(m["seq"], int(m["row"]), int(m["L"]), int(m["t"])) for m in json.loads(str(z["meta"]))]
        if ident != want:
            raise ValueError(f"{home}, half {h}: the features' rows are not the rows file's")
        out[h] = {k: np.concatenate(v) for k, v in cols.items()}
    return out


def priv_tables(rs: list[dict] | None = None) -> dict:
    """The privileged-view arms (ADT's view L and mask: G2's pair and study G's one-view depth), imported row for
    row from those studies' feature tables. A reference the program does not compute."""
    rs = adt.rows() if rs is None else rs
    want = [(r["seq"], int(r["row"]), int(r["L"]), int(r["t"])) for r in rs]
    out = {0: {}, 1: {}}
    for name, (d, arm) in PRIV.items():
        for h in (0, 1):
            cols, ident = {c: [] for c in COLS}, []
            for p in sorted((Path(d) / f"feat-{h}").glob("*/features.npz")):
                with np.load(p) as z:
                    for c in COLS:
                        cols[c].append(z[f"{arm}/{c}"])
                    ident += [(m["seq"], int(m["row"]), int(m["L"]), int(m["t"])) for m in json.loads(str(z["meta"]))]
            ix = {k: n for n, k in enumerate(ident)}
            pick = np.array([ix[k] for k in want])
            for c in COLS:
                out[h][f"{name}/{c}"] = np.concatenate(cols[c])[pick]
    return out


def scales(home: Path = J_HOME) -> dict:
    """{half: {"G1M": the pair's depth scale, "G0": one view's}} -- the studies' per-half depth constants, as the
    feature tables record them (G2's and study G's fits against rendered depth on that half's units). They are
    development's constants on any share: the sequences read are development's whatever the current source."""
    out = {}
    other = adt.source().name not in ("development", "environment")      # a stage given another share's rows
    with adt.using(adt.development() if other else None):
        seqs = adt.sequences()[:3]
    for h in (0, 1):
        got = set()
        for s in seqs:
            with np.load(Path(home) / f"feat-{h}" / s / "features.npz") as z:
                d = json.loads(str(z["scales"]))
                got.add((float(d["G1M"]), float(d["G0"])))
        if len(got) != 1:
            raise ValueError(f"half {h}: the scales differ between sequences")
        g1m, g0 = got.pop()
        out[h] = {"G1M": g1m, "G0": g0}
    return out


def single_scales(path) -> dict:
    """S6's single depth constants (docs/s6-confirmation.md, section 2: each fitted once on all development rows),
    from a file {"pair": the pair's constant, "oneview": one view's}, in `scales`' form with both halves equal, so
    that a stage reading either half reads the same constant. A held-out share's rows have no fitting half."""
    import math
    d = json.loads(Path(path).read_text())
    try:
        pair, one = float(d["pair"]), float(d["oneview"])
    except (KeyError, TypeError) as e:
        raise ValueError(f"{path}: needs {{\"pair\": x, \"oneview\": y}}") from e
    if not (math.isfinite(pair) and math.isfinite(one) and pair > 0 and one > 0):
        raise ValueError(f"{path}: the constants must be finite and positive")
    return {h: {"G1M": pair, "G0": one} for h in (0, 1)}


def half_scales(scales: dict, folds: dict | None, unit: str) -> dict:
    """A row's constants: with `folds`, the other half's (development's cross-fitting, as before; a unit with no
    half is refused); with `folds` None, the single constants (`single_scales`), no fold read."""
    if folds is None:
        if scales[0] != scales[1]:
            raise ValueError("per-half constants read without folds")
        return scales[0]
    return scales[1 - folds[unit]]


def stage_scales(path=None) -> tuple[dict, dict | None]:
    """(scales, folds) for a stage: development's per-half constants and folds by default; the single constants and
    no folds when `path` (the stage's --scales) is given."""
    if path:
        return single_scales(path), None
    return scales(), adt.unit_folds()


# -- selections and masks ------------------------------------------------------------------------------------------

def selection(home: Path) -> list[dict]:
    """A study home's selection rows (`store/<sequence>/sel.json`), in the rows' order."""
    out = []
    for s in adt.sequences():
        out += json.loads((Path(home) / "store" / s / "sel.json").read_text())["rows"]
    return out


class Masks:
    """One sequence's regenerated masks (`store/<sequence>/masks.npz`): for a store entry, the mask a study's arms
    lift, or None where no regenerated mask matched the stored box."""

    def __init__(self, home: Path, seq: str):
        z = np.load(Path(home) / "store" / seq / "masks.npz")
        self.pos = {int(e): i for i, e in enumerate(z["entry"])}
        self.rbits, self.matched = z["rbits"], z["matched"]

    def has(self, entry: int) -> bool:
        return int(entry) in self.pos

    def mask(self, entry: int) -> np.ndarray | None:
        i = self.pos.get(int(entry))
        if i is None or not self.matched[i]:
            return None
        return np.unpackbits(self.rbits[i])[:SIZE * SIZE].reshape(SIZE, SIZE).astype(bool)

    def area(self, entry: int, box) -> int:
        """The lifted mask's area in pixels; the stored box's area where no mask matched (the studies' area cue)."""
        m = self.mask(entry)
        if m is None:
            return max(1, int(round((box[2] - box[0]) * (box[3] - box[1]))))
        return int(m.sum())


def view_cues(sel: list[dict], key: str, homes: tuple, rs: list[dict] | None = None) -> tuple:
    """(gap_s, area_px, no_view) for the view each row's selection `key` chose: seconds from the chosen kept frame
    to t, the area of the mask its arms lift (from the first of `homes` that segmented the entry), and whether
    there is no view."""
    rs = adt.rows() if rs is None else rs
    gap, area, nov = np.zeros(len(rs)), np.zeros(len(rs)), np.zeros(len(rs), bool)
    cache: dict = {}
    for n, (r, s) in enumerate(zip(rs, sel)):
        g = s.get(key)
        if g is None:
            nov[n] = True
            continue
        if r["seq"] not in cache:
            cache = {r["seq"]: [Masks(h, r["seq"]) for h in homes]}
        m = next(m for m in cache[r["seq"]] if m.has(g["entry"]))
        gap[n] = (int(r["t"]) - int(g["fstar"])) / adt.FPS
        area[n] = m.area(g["entry"], g["box"])
    return gap, area, nov


# -- stores, vectors, places and maps ------------------------------------------------------------------------------

def photo_vectors() -> dict:
    """{"<uid>|<unit>": D3 vector} -- store coverage's vectors of study J's photos."""
    z = np.load(DVEC / "photos_f15.npz")
    return {str(k): v for k, v in zip(z["keys"], z["box"])}


def photo_key(row: dict) -> str:
    return f"{int(row['uid'])}|{row['unit']}"


def import_store(U: "adt.Unit"):
    """Study J's store of one sequence as the program's `Store`: every entry's kept frame, box and predicted-IoU
    score as route 2's writer wrote them on a rented RTX 3090; store coverage's D3 vector for the entries some
    row's window reaches and study W's for the other entries before some row's test frame (an entry after every
    test frame has none, and no lookup may read it); the kept frames' JPEGs from the extraction. No masks: J kept
    none (`import_masks`)."""
    from percept.views.store import Store
    z = np.load(J_HOME / "store" / U.seq / "store.npz")
    n = len(z["frame"])
    vec, has = np.zeros((n, 768), np.float16), np.zeros(n, bool)
    for path in (DVEC / U.seq / "f15.npz", W_HOME / "dvec" / U.seq / "f15x.npz"):
        d = np.load(path)
        e = d["entry"].astype(np.int64)
        if has[e].any():
            raise ValueError(f"{U.seq}: an entry has two D3 vectors")
        vec[e], has[e] = d["box"].astype(np.float16), True
    meta = {"origin": "imported: study J's store (route 2's writer, SAM 2.1 hiera-L automatic masks, on a rented RTX 3090)",
            "vectors": "imported: store coverage's and study W's D3 vectors (DINOv2 ViT-B/14, crop 1.5, side 224)",
            "mask_source": "none", "kept_step": adt.STEP, "fps": adt.FPS, "proposer": "SAM 2.1 hiera-L (route 2's writer)"}
    return Store.imported(z["frame"], z["box"], z["iou"], vec, has, {f: U.jpeg(f) for f in U.kept}, (SIZE, SIZE), meta)


def import_masks(store, home: Path, seq: str) -> None:
    """The regenerated masks a study made for the entries it read (segmenting the kept frame again and matching the
    stored box), put into an imported store; an entry the study could not match is listed as unmatched."""
    from percept.views.store import pack_mask
    m = Masks(home, seq)
    store.masks, store.unmatched = {}, set()
    for e in m.pos:
        mk = m.mask(e)
        if mk is None:
            store.unmatched.add(int(e))
        else:
            store.masks[int(e)] = pack_mask(mk)
    store.meta["mask_source"] = f"regenerated: {Path(home).parent.name}'s (J2's rule: the kept frame segmented again, the entry matched by its box)"


def w_places(seq: str) -> dict:
    """{row: study W's remembered place (lifted from ADT's mask at L with Depth Anything V2 and the reading half's
    scale), or None where no place was lifted}."""
    rec = json.loads((W_HOME / "place" / seq / "place.json").read_text())["rows"]
    return {int(r["row"]): (None if r["Xhat"] is None else np.asarray(r["Xhat"], float)) for r in rec}


class Maps:
    """Study W's saved depth maps of one sequence: the pair's two maps by (remembered frame, test frame), Depth
    Anything's by frame. Half precision, unscaled, as saved."""

    def __init__(self, seq: str):
        self._p = np.load(W_PAIRS / seq / "pairs.npz")
        self._ppos = {(int(a), int(t)): n for n, (a, t) in enumerate(zip(self._p["a"], self._p["t"]))}
        self._d = np.load(W_DA2 / seq / "da2.npz")
        self._dpos = {int(f): n for n, f in enumerate(self._d["idx"])}
        self._dA, self._dT, self._met = None, None, None

    def pair(self, a: int, t: int):
        if self._dA is None:
            self._dA, self._dT = self._p["dA"], self._p["dT"]
        k = self._ppos[(int(a), int(t))]
        return self._dA[k], self._dT[k]

    def single(self, f: int):
        if self._met is None:
            self._met = self._d["met"]
        return self._met[self._dpos[int(f)]]
