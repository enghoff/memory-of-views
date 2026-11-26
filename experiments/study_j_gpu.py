"""Study J, the join (docs/study-j-join.md, sections 3, 4 and 7): the stages on the rented card, over the extraction's
units (experiments/study_j_extract.py: kept.npz, frames.npz, j.json per sequence) and the committed photo manifest
(experiments/study_j_photos.json).

    python study_j_gpu.py prep     <units>                                   # route 8's units.json beside each frames.npz
    python study_j_gpu.py queries  <units> <photos.json> <out> --sam S         # route 2's env: A1's query vectors
    python study_j_gpu.py store    <units> <out> --sam S [--only seqs]         # route 2's env: stores, lookups, C, classes
    python study_j_gpu.py da2      <units> <out> [--only seqs]                 # route 2's env + transformers 4.46.3
    python study_j_gpu.py pairs    <units> <out> [--only seqs]                 # G2's env: MapAnything Apache, fp32
    python study_j_gpu.py features <units> <out> --scales scales.json [--only seqs] [--workers N]   # G2's env, CPU

**The store** is route 2's writer unchanged (`store_seen_models.Models.write`: SAM 2.1 hiera-L's automatic masks,
32 x 32 prompts, at most 200 entries, DINO ViT-B/8 pooled in each), on each kept frame resized from 512 to route 2's
working size of 1,024 pixels (bicubic), boxes kept in 512-pixel coordinates. `JModels.write_masks` returns the same
entries and, one for one with them, the segmenter's masks; a mask is mapped to 512 by its 2 x 2 blocks (a pixel is in
it when at least two of its four are, `down2`) and kept only for entries on kept frames inside some row's window,
until the sequence's lookups are done; then only the selected entries' masks are kept. A mask emptied by the resize is
counted. **The query** is route 2's A1 photo of the thing from another session unit (`store_seen.query_canvas` with
its pad on the photo's kept frame at the working size, `Models.query_vec`). **The lookups** are
`study_j_join.windowed_lookup` (the window, and the sensitivity window ending at L) and `literal_lookup`; **C** is
the write path on the test frame alone, its best cosine with the query. **Retrieval classes** (section 3) and the
curve of *the thing* against tau come from ADT's instance map at f*.

**The pairs** are MapAnything's Apache checkpoint on (f*, t), on (f*_L, t) where it differs, and on (L_k, t), with
ADT's poses and the true intrinsics (study G2's `MapAnythingModel`, fp32, `main` pass), plus (L, t) on 50 seeded
rows for check 2. **Depth Anything V2** metric-indoor (`pinned_depth`, route 8's processing) on f*, f*_L and t.
**Features** are study G's `look` per arm, made twice with each half's constants (G2's G1M scale for the pair, study
G's G0 scale for one view's depth, rendered depth unscaled), on the deciding rows in study G's order.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import store_seen as S  # noqa: E402
import store_seen_models as SM  # noqa: E402
import study_j_join as J  # noqa: E402

SIZE = J.SIZE
WORK = SM.LONG                                   # route 2's working size: 1,024 pixels
CHECK2_N, CHECK2_SEED = 50, 2
ARMS = ("Pstore", "G0store", "Rstore", "Rgrid", "Pgrid", "PstoreL", "G0storeL", "Ppriv", "Rpriv", "Rperfect")


# -- frames, masks, units ----------------------------------------------------------------------------------------

def jpeg_rgb(buf) -> np.ndarray:
    import cv2
    return cv2.cvtColor(cv2.imdecode(np.asarray(buf, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def up2(img: np.ndarray, size: int = WORK) -> np.ndarray:
    """A 512 frame at route 2's working size (bicubic, as its decoder's scaler)."""
    import cv2
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)


def down2(mask: np.ndarray) -> np.ndarray:
    """A working-size mask (2n x 2n) at n: a pixel is in it when at least two of its four are."""
    h, w = mask.shape
    return mask.reshape(h // 2, 2, w // 2, 2).sum((1, 3)) >= 2


def unpack(b) -> np.ndarray:
    return np.unpackbits(np.asarray(b, np.uint8))[:SIZE * SIZE].reshape(SIZE, SIZE).astype(bool)


class Unit:
    """One sequence's extraction: kept frames (RGB, pose, instance map, rendered depth on window frames, each row
    thing's centre and census sighting) and the rows' own frames in route 8's format."""

    def __init__(self, d: Path, full: bool = True):
        self.dir = Path(d)
        self.j = json.loads((self.dir / "j.json").read_text())
        self.seq = self.j["record"]["sequence"]
        self.unit = self.j["record"]["session_unit"]
        self.K = np.array(self.j["record"]["K"], float)
        z = np.load(self.dir / "kept.npz")
        self.kidx = [int(f) for f in z["idx"]]
        self.kpos = {f: n for n, f in enumerate(self.kidx)}
        self.kc2w, self.krgb, self.koff = z["c2w"], z["rgb"], z["rgb_off"]
        self.inst = z["inst"] if full else None          # the instance maps and depth only where a stage reads them
        self.upos = {int(u): j for j, u in enumerate(z["uids"])}
        self.dpos = {int(f): n for n, f in enumerate(z["depth_idx"])}
        self.dmm = z["depth_mm"] if full else None
        self.tpos = {int(u): j for j, u in enumerate(z["things"])}
        self.centre, self.seen = z["centre"], z["seen"]
        f = np.load(self.dir / "frames.npz")
        self.fpos = {int(x): n for n, x in enumerate(f["idx"])}
        self.fc2w, self.frgb, self.foff = f["c2w"], f["rgb"], f["rgb_off"]
        self.fdmm = f["depth_mm"] if full else None
        self.fmask = {(int(a), int(b)): m for (a, b), m in zip(f["mask_key"], f["mask_bits"])}

    def rgb(self, f: int) -> np.ndarray:
        if f in self.kpos:
            n = self.kpos[f]
            return jpeg_rgb(self.krgb[self.koff[n]:self.koff[n + 1]])
        n = self.fpos[f]
        return jpeg_rgb(self.frgb[self.foff[n]:self.foff[n + 1]])

    def c2w(self, f: int) -> np.ndarray:
        return self.kc2w[self.kpos[f]] if f in self.kpos else self.fc2w[self.fpos[f]]

    def gt(self, f: int) -> np.ndarray | None:
        """Rendered depth in metres (route 8's `Seq.gt`): 0 where there is none."""
        if f in self.fpos:
            return self.fdmm[self.fpos[f]].astype(np.float32) / 1000.0
        if f in self.dpos:
            return self.dmm[self.dpos[f]].astype(np.float32) / 1000.0
        return None

    def index(self, uid: int) -> int | None:
        return self.upos.get(int(uid))

    def adt_mask(self, f: int, uid: int) -> np.ndarray | None:
        """ADT's mask of the thing: route 8's at a row frame's L, else the kept frame's instance map."""
        if (f, int(uid)) in self.fmask:
            return unpack(self.fmask[(f, int(uid))])
        if f in self.kpos and self.inst is not None:
            j = self.index(uid)
            return np.zeros((SIZE, SIZE), bool) if j is None else self.inst[self.kpos[f]] == j
        return None

    def centre_at(self, uid: int, f: int) -> np.ndarray:
        return self.centre[self.tpos[int(uid)], self.kpos[f]].astype(float)

    def seen_kept(self, uid: int) -> np.ndarray:
        """The census's sighting of the thing as a frame-indexed array (False off the kept grid)."""
        out = np.zeros(self.kidx[-1] + 1 if self.kidx else 0, bool)
        out[self.kidx] = self.seen[self.tpos[int(uid)]]
        return out


def units_in(root: Path, only: str = "") -> list[Path]:
    want = {s for s in only.split(",") if s}
    return [p.parent for p in sorted(Path(root).glob("*/DONE")) if not want or p.parent.name in want]


def rows_of(seq: str) -> list[dict]:
    return J.load_rows()["sequences"][seq]["rows"]


# -- the writer with its masks -------------------------------------------------------------------------------------

class JModels(SM.Models):
    """Route 2's models; `write_masks` is `Models.write` returning, one for one with its entries, the segmenter's
    own masks at the working size."""

    def write_masks(self, img: np.ndarray, orig: tuple[int, int]) -> dict:
        t = self.torch
        h, w = img.shape[:2]
        with t.inference_mode(), t.autocast(device_type="cuda", dtype=t.bfloat16):
            ms = self.amg.generate(img)
        if not ms:
            return {"box": np.zeros((0, 4), np.float32), "vec": np.zeros((0, 768), np.float16),
                    "area": np.zeros(0, np.float16), "iou": np.zeros(0, np.float16), "masks": np.zeros((0, h, w), bool)}
        ms = sorted(ms, key=lambda m: -m["predicted_iou"])[:S.MAX_ENTRIES]        # Models.write's order and cap
        masks = np.stack([m["segmentation"] for m in ms])
        vec = self.pool(masks, self.features(img))
        boxes = [SM.scale_box([b[0], b[1], b[0] + b[2], b[1] + b[3]], (w, h), orig) for b in (m["bbox"] for m in ms)]
        return {"box": np.asarray(boxes, np.float32), "vec": vec.astype(np.float16),
                "area": np.asarray([m["area"] / (h * w) for m in ms], np.float16),
                "iou": np.asarray([m["predicted_iou"] for m in ms], np.float16), "masks": masks}


def query_key(uid, unit) -> str:
    return f"{int(uid)}|{unit}"


def cmd_queries(a) -> None:
    """A1's vector for every (thing, unit) of the photo manifest: the photo's kept frame at the working size, the
    thing's visible box widened by route 2's pad on a mean canvas, the box-prompted mask's pooled features."""
    photos = sorted(json.loads(Path(a.photos).read_text())["photos"], key=lambda p: (str(p.get("seq")), p.get("frame") or 0))
    m = JModels(Path(a.sam), "cuda", J.PROMPT_GRID)
    units: dict = {}
    keys, vecs, secs = [], [], []
    for p in photos:
        if p.get("seq") is None:
            continue
        if p["seq"] not in units:
            units = {p["seq"]: Unit(Path(a.units) / p["seq"], full=False)}
        img = up2(units[p["seq"]].rgb(int(p["frame"])))
        wbox = SM.scale_box(p["box"], (SIZE, SIZE), (WORK, WORK))
        t0 = time.perf_counter()
        canvas, cbox = S.query_canvas(img, tuple(wbox), S.PAD)
        vecs.append(m.query_vec(canvas, cbox).astype(np.float32))
        m.torch.cuda.synchronize()
        secs.append(time.perf_counter() - t0)
        keys.append(query_key(p["uid"], p["unit"]))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.out) / "queries.npz", keys=np.array(keys), vecs=np.stack(vecs) if vecs else np.zeros((0, 768)))
    (Path(a.out) / "queries.json").write_text(json.dumps({"n": len(keys), "sec_median": float(np.median(secs)) if secs else None}))
    print(f"queries: {len(keys)}", flush=True)


def load_queries(out: Path) -> dict:
    z = np.load(Path(out) / "queries.npz")
    return {str(k): v for k, v in zip(z["keys"], z["vecs"])}


def classify(got, U: Unit, uid: int) -> str:
    if got is None:
        return "nothing"
    j = U.index(uid)
    inst = U.inst[U.kpos[got["fstar"]]]
    return J.retrieval_class(got["box"], inst, -1 if j is None else j)


def mask_vs(mask: np.ndarray, ref: np.ndarray) -> dict:
    inter = float((mask & ref).sum())
    return {"iou": inter / max(float((mask | ref).sum()), 1.0), "precision": inter / max(float(mask.sum()), 1.0),
            "recall": inter / max(float(ref.sum()), 1.0)}


def store_seq(m: JModels, U: Unit, qv: dict, out: Path) -> dict:
    """One sequence: the store over every kept frame, the lookups and C for every row, the classes."""
    rows = rows_of(U.seq)
    wins = U.j["rows"]
    if [w["row"] for w in wins] != [r["row"] for r in rows]:
        raise SystemExit(f"{U.seq}: the extraction's rows are not the rows file's")
    reach = {int(f) for w in wins if w["window"] is not None for f in J.window_kept(tuple(w["window"]))}
    fr, bx, vc, ar, io, masks = [], [], [], [], [], {}
    emptied, secs, n0 = 0, [], 0
    torch = m.torch
    torch.cuda.reset_peak_memory_stats()
    for f in U.kidx:
        img = up2(U.rgb(f))
        t0 = time.perf_counter()
        e = m.write_masks(img, (SIZE, SIZE))
        torch.cuda.synchronize()
        secs.append(time.perf_counter() - t0)
        k = len(e["box"])
        if f in reach and k:
            m512 = e["masks"].reshape(k, SIZE, 2, SIZE, 2).sum((2, 4)) >= 2          # `down2`, all entries at once
            emptied += int((~m512.any((1, 2))).sum())
            bits = np.packbits(m512.reshape(k, -1), axis=1)
            for i in range(k):
                masks[n0 + i] = bits[i]
        fr.append(np.full(k, f, np.int32)), bx.append(e["box"]), vc.append(e["vec"]), ar.append(e["area"]), io.append(e["iou"])
        n0 += k
    cat = lambda xs, shape, dt: np.concatenate(xs) if xs else np.zeros(shape, dt)   # noqa: E731
    st = S.Store(cat(fr, 0, np.int32), cat(bx, (0, 4), np.float32), cat(vc, (0, 768), np.float16),
                 cat(ar, 0, np.float16), cat(io, 0, np.float16), J.STEP)
    reach_bytes = sum(len(b) for b in masks.values())
    # C: the write path on each test frame alone
    tvec, c_secs = {}, []
    for t in sorted({int(r["t"]) for r in rows}):
        t0 = time.perf_counter()
        tvec[t] = m.write(up2(U.rgb(t)), (SIZE, SIZE))["vec"].astype(np.float32)
        torch.cuda.synchronize()
        c_secs.append(time.perf_counter() - t0)
    sel, chosen, l_secs = [], set(), []
    for w, r in zip(wins, rows):
        q = qv.get(query_key(r["uid"], U.unit))
        rec = {"row": r["row"], "query": q is not None, "window": w["window"], "window_L": w["window_L"],
               "L_k": w["L_k"]}
        t0 = time.perf_counter()
        for key, win in (("win", w["window"]), ("win_L", w["window_L"])):
            got = None if (q is None or win is None) else J.windowed_lookup(st, q, tuple(win), int(r["t"]))
            rec[key] = got
            rec[f"class_{key}"] = "no query" if q is None else classify(got, U, r["uid"])
            if got is not None:
                chosen.add(got["entry"])
        l_secs.append(time.perf_counter() - t0)
        lit = None if q is None else J.literal_lookup(st, q, int(r["t"]))
        rec["lit"] = lit
        if q is None:
            rec["class_lit"] = "no query"
        elif lit is None:
            rec["class_lit"] = "nothing"
        else:
            j = U.index(r["uid"])
            moved = float(np.linalg.norm(U.centre_at(r["uid"], lit["fstar"]) - np.asarray(w["centre_L"])))
            rec["moved_m"] = moved if np.isfinite(moved) else None
            try:
                rec["class_lit"] = J.literal_class(lit, U.inst[U.kpos[lit["fstar"]]],
                                                   None if w["window"] is None else tuple(w["window"]),
                                                   -1 if j is None else j, moved)
            except ValueError:
                rec["class_lit"] = "thing, place unknown"
        tv = tvec[int(r["t"])]
        rec["C"] = float(np.max(tv @ S.unit(q).reshape(-1))) if (q is not None and len(tv)) else None
        # the curve of the thing against tau (section 5), and the store mask against ADT's on the thing rows
        if q is not None and w["window"] is not None:
            rec["tau_curve"] = {str(tau): classify(J.windowed_lookup(st, q, tuple(w["window"]), int(r["t"]), tau), U,
                                                   r["uid"]) for tau in S.TAU_GRID}
        sel.append(rec)
    keep = {e: masks[e] for e in sorted(chosen)}
    if set(chosen) - set(masks):
        raise SystemExit(f"{U.seq}: a selected entry has no mask kept (outside the reachable frames)")
    for rec in sel:
        for key in ("win", "win_L"):
            g = rec[key]
            if g is None:
                continue
            mk = unpack(keep[g["entry"]])
            g["area512"] = int(mk.sum())
            if rec[f"class_{key}"] == "thing":
                rec[f"mask_{key}"] = mask_vs(mk, U.adt_mask(g["fstar"], next(r["uid"] for r in rows if r["row"] == rec["row"])))
    out.mkdir(parents=True, exist_ok=True)
    st.save(out / "store.npz")
    np.savez_compressed(out / "selmasks.npz", entry=np.array(sorted(keep), np.int64),
                        bits=np.stack([keep[e] for e in sorted(keep)]) if keep else np.zeros((0, SIZE * SIZE // 8), np.uint8))
    rec = {"sequence": U.seq, "kept": len(U.kidx), "entries": len(st), "reach_frames": len(reach & set(U.kidx)),
           "reach_masks": len(masks), "reach_mask_bytes": reach_bytes, "selected": len(keep),
           "selected_bytes": sum(len(b) for b in keep.values()), "emptied": emptied, "store_bytes": st.nbytes(),
           "sec_per_kept": float(np.mean(secs)) if secs else None, "sec_per_kept_median": float(np.median(secs)) if secs else None,
           "sec_C": float(np.mean(c_secs)) if c_secs else None, "sec_lookups": float(np.mean(l_secs)) if l_secs else None,
           "peak_card_gb": torch.cuda.max_memory_allocated() / 1e9,
           "read_outside": int(sum((g or {}).get("read_outside", 0) for x in sel for g in (x["win"], x["win_L"], x["lit"])))}
    (out / "sel.json").write_text(json.dumps({"record": rec, "rows": sel}, default=float))
    (out / "DONE").write_text(json.dumps(rec))
    return rec


def cmd_store(a) -> None:
    m = JModels(Path(a.sam), "cuda", J.PROMPT_GRID)
    qv = load_queries(Path(a.out))
    for d in units_in(a.units, a.only):
        o = Path(a.out) / "store" / d.name
        if (o / "DONE").exists():
            continue
        rec = store_seq(m, Unit(d), qv, o)
        print(f"store {d.name}: {rec['kept']} kept, {rec['sec_per_kept']:.2f} s a kept frame, {rec['entries']} entries",
              flush=True)


# -- Depth Anything V2 and the pairs -----------------------------------------------------------------------------

def sel_of(out: Path, seq: str) -> list[dict]:
    return json.loads((Path(out) / "store" / seq / "sel.json").read_text())["rows"]


def check2_rows() -> set:
    """Check 2's 50 rows, seeded, among all deciding rows: (seq, row)."""
    rl = J.row_list(J.load_rows())
    pick = np.random.default_rng(CHECK2_SEED).choice(len(rl), CHECK2_N, replace=False)
    return {(rl[i]["seq"], rl[i]["row"]) for i in sorted(pick)}


def frames_needed(seq: str, sel: list[dict]) -> tuple[list, list]:
    """(pairs, single frames): (f*, t), (f*_L, t), (L_k, t) and check 2's (L, t); f*, f*_L and t for one view."""
    c2 = check2_rows()
    pairs, single = set(), set()
    for r, s in zip(rows_of(seq), sel):
        t = int(r["t"])
        single.add(t)
        for key in ("win", "win_L"):
            if s.get(key):
                pairs.add((int(s[key]["fstar"]), t))
                single.add(int(s[key]["fstar"]))
        if s.get("L_k") is not None:
            pairs.add((int(s["L_k"]), t))
        if (seq, r["row"]) in c2:
            pairs.add((int(r["L"]), t))
            single.add(int(r["L"]))
    return sorted(pairs), sorted(single)


def cmd_da2(a) -> None:
    import pinned_depth as PD
    model = PD.Model(PD.MET, "cuda")
    c2 = {}
    for d in units_in(a.units, a.only):
        o = Path(a.out) / "da2" / d.name
        if (o / "DONE").exists():
            continue
        U = Unit(d, full=False)
        _, single = frames_needed(U.seq, sel_of(a.out, U.seq))
        t0 = time.time()
        met = np.zeros((len(single), SIZE, SIZE), np.float16)
        for i in range(0, len(single), 16):
            met[i:i + 16] = model.run([U.rgb(f) for f in single[i:i + 16]]).astype(np.float16)
        o.mkdir(parents=True, exist_ok=True)
        np.savez(o / "da2.npz", idx=np.array(single, np.int64), met=met, ident=np.array(json.dumps(model.ident)))
        for r in rows_of(U.seq):
            if (U.seq, r["row"]) in check2_rows() and int(r["t"]) in single:
                c2[f"{U.seq}:{int(r['t'])}"] = met[single.index(int(r["t"]))]
        rec = {"frames": len(single), "sec_per_frame": (time.time() - t0) / max(len(single), 1)}
        (o / "DONE").write_text(json.dumps(rec))
        print(f"da2 {d.name}: {rec}", flush=True)
    if c2:
        prev = Path(a.out) / "check2_da2.npz"
        old = dict(np.load(prev)) if prev.exists() else {}
        np.savez_compressed(prev, **old, **c2)


def cmd_pairs(a) -> None:
    import revisit_geometry_g2_gpu as MG
    model = MG.MapAnythingModel("apache", "cuda", "fp32")
    for d in units_in(a.units, a.only):
        o = Path(a.out) / "pairs" / d.name
        if (o / "DONE").exists():
            continue
        U = Unit(d, full=False)
        pairs, _ = frames_needed(U.seq, sel_of(a.out, U.seq))
        t0 = time.time()
        dA = np.zeros((len(pairs), SIZE, SIZE), np.float16)
        dT = np.zeros_like(dA)
        bad = np.zeros((len(pairs), 2))
        for n, (f, t) in enumerate(pairs):
            res = model.run([U.rgb(f), U.rgb(t)], U.K, [U.c2w(f), U.c2w(t)])
            dA[n], dT[n], bad[n] = res["depth"][0], res["depth"][1], res["invalid"]
        o.mkdir(parents=True, exist_ok=True)
        np.savez(o / "pairs.npz", a=np.array([p[0] for p in pairs], np.int64), t=np.array([p[1] for p in pairs], np.int64),
                 dA=dA, dT=dT, bad=bad, ident=np.array(json.dumps(model.ident)))
        rec = {"pairs": len(pairs), "sec_per_pair": (time.time() - t0) / max(len(pairs), 1)}
        (o / "DONE").write_text(json.dumps(rec))
        print(f"pairs {d.name}: {rec}", flush=True)


# -- the features --------------------------------------------------------------------------------------------

def features_seq(U: Unit, out: Path, scales: dict, half: int) -> dict:
    """Every arm's `look` on every deciding row of one sequence, with half `half`'s constants."""
    import revisit_geometry as RG
    import support_real as SR
    rows, sel = rows_of(U.seq), sel_of(out, U.seq)
    zp = np.load(out / "pairs" / U.seq / "pairs.npz")
    pos = {(int(f), int(t)): n for n, (f, t) in enumerate(zip(zp["a"], zp["t"]))}
    zd = np.load(out / "da2" / U.seq / "da2.npz")
    dpos = {int(f): n for n, f in enumerate(zd["idx"])}
    zm = np.load(out / "store" / U.seq / "selmasks.npz")
    smask = {int(e): b for e, b in zip(zm["entry"], zm["bits"])}
    sP, sG = np.float32(scales[str(half)]["G1M"]), np.float32(scales[str(half)]["G0"])
    c2 = check2_rows()
    res: dict = {f"{arm}/{c}": [None] * len(rows) for arm in ARMS for c in RG.COLS}
    perfect = {"rows": 0, "same_fstar": 0, "same_R": 0}
    meta = []
    for k, (r, s, w) in enumerate(zip(rows, sel, U.j["rows"])):
        uid, L, t = int(r["uid"]), int(r["L"]), int(r["t"])
        centre = SR.grid_world(*(np.array(x) for x in r["box"])).mean(0)
        cT = U.c2w(t)
        meta.append({"seq": U.seq, "session_unit": U.unit, "event": r["event"], "label": r["label"], "uid": uid,
                     "L": L, "t": t, "row": r["row"]})

        def put(arm, d):
            for c in RG.COLS:
                res[f"{arm}/{c}"][k] = d[c]

        def pair(f):
            n = pos.get((int(f), t))
            return (None, None) if n is None else (zp["dA"][n].astype(np.float32) * sP, zp["dT"][n].astype(np.float32) * sP)

        def met(f):
            return zd["met"][dpos[int(f)]].astype(np.float32) * sG

        for suf, key in (("", "win"), ("L", "win_L")):
            g = s.get(key)
            if g is None:                       # no query or no entry in the window: the fixed call, "not gone"
                put(f"Pstore{suf}", RG.EMPTY), put(f"G0store{suf}", RG.EMPTY)
                if suf == "":
                    put("Rstore", RG.EMPTY)
                continue
            f, mk = int(g["fstar"]), unpack(smask[int(g["entry"])])
            DA, DT = pair(f)
            put(f"Pstore{suf}", RG.look(mk, DA, U.K, U.c2w(f), DT, U.K, cT, centre))
            put(f"G0store{suf}", RG.look(mk, met(f), U.K, U.c2w(f), met(t), U.K, cT, centre))
            if suf == "":
                put("Rstore", RG.look(mk, U.gt(f), U.K, U.c2w(f), U.gt(t), U.K, cT, centre))
        lk = s.get("L_k")
        if lk is None:
            put("Rgrid", RG.EMPTY), put("Pgrid", RG.EMPTY), put("Rperfect", RG.EMPTY)
        else:
            mk = U.adt_mask(int(lk), uid)
            rg = RG.look(mk, U.gt(int(lk)), U.K, U.c2w(int(lk)), U.gt(t), U.K, cT, centre)
            put("Rgrid", rg)
            DA, DT = pair(lk)
            put("Pgrid", RG.look(mk, DA, U.K, U.c2w(int(lk)), DT, U.K, cT, centre))
            # check 1's perfect store: one entry a seen window frame, the thing's visible box, the query's vector
            q = np.eye(4, dtype=np.float32)[0]
            insts = {f: U.inst[U.kpos[f]] for f in J.window_kept(tuple(w["window"])) if f in U.kpos}
            j = U.index(uid)
            ps = J.perfect_store(tuple(w["window"]), U.seen_kept(uid), insts, -1 if j is None else j, q)
            got = J.windowed_lookup(ps, q, tuple(w["window"]), t)
            if got is None:
                put("Rperfect", RG.EMPTY)
            else:
                rp = RG.look(U.adt_mask(int(got["fstar"]), uid), U.gt(int(got["fstar"])), U.K, U.c2w(int(got["fstar"])),
                             U.gt(t), U.K, cT, centre)
                put("Rperfect", rp)
                perfect["rows"] += 1
                perfect["same_fstar"] += int(got["fstar"] == lk)
                perfect["same_R"] += int(bool(rp["has_foot"]) == bool(rg["has_foot"]) and
                                         np.array_equal(np.asarray(rp["u_ab"]), np.asarray(rg["u_ab"]), equal_nan=True))
        if (U.seq, r["row"]) in c2:             # check 2: the pair on (L, t) with ADT's mask, through J's code
            mk = U.adt_mask(L, uid)
            DA, DT = pair(L)
            put("Ppriv", RG.look(mk, DA, U.K, U.c2w(L), DT, U.K, cT, centre))
            put("Rpriv", RG.look(mk, U.gt(L), U.K, U.c2w(L), U.gt(t), U.K, cT, centre))
        else:
            put("Ppriv", RG.EMPTY), put("Rpriv", RG.EMPTY)
    out_cols = RG.assemble(res, len(rows))
    out_cols["meta"] = np.array(json.dumps(meta))
    out_cols["perfect"] = np.array(json.dumps(perfect))
    out_cols["scales"] = np.array(json.dumps({"G1M": float(sP), "G0": float(sG), "half": half}))
    return out_cols


def _features_one(args):
    d, out, scales = args
    try:
        U = Unit(Path(d))
        t0 = time.time()
        for half in (0, 1):
            cols = features_seq(U, Path(out), scales, half)
            o = Path(out) / f"feat-{half}" / U.seq
            o.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(o / "features.npz", **cols)
            (o / "DONE").write_text("done")
        return U.seq, f"{len(U.j['rows'])} rows {time.time() - t0:.0f} s"
    except BaseException:  # noqa: BLE001 -- reported per sequence; the command then fails
        import traceback
        return Path(d).name, "ERROR " + traceback.format_exc(limit=6)


def cmd_features(a) -> None:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed
    scales = json.loads(Path(a.scales).read_text())
    jobs = [(str(d), a.out, scales) for d in units_in(a.units, a.only)
            if not (Path(a.out) / "feat-1" / d.name / "DONE").exists()]
    bad = 0
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as pp:
        for k, f in enumerate(as_completed([pp.submit(_features_one, j) for j in jobs])):
            seq, msg = f.result()
            bad += msg.startswith("ERROR")
            print(f"{k + 1}/{len(jobs)} {seq}: {msg}", flush=True)
    if bad:
        raise SystemExit(f"features: {bad} sequences failed")


def cmd_prep(a) -> None:
    """Route 8's units.json beside each unit's frames.npz (the record's camera and the rows' L, t, thing and box),
    so that study G2's code reads the rows' own frames unchanged (its fp32 check)."""
    for d in units_in(a.units):
        U = json.loads((d / "j.json").read_text())["record"]
        rows = [{"seq": U["sequence"], "session_unit": U["session_unit"], "event": r["event"], "kind": "-",
                 "label": r["label"], "uid": r["uid"], "L": r["L"], "t": r["t"], "box_aabb": r["box"][0],
                 "box_R": r["box"][1], "box_t": r["box"][2], "support": {"on": "row of study G's manifest"}}
                for r in rows_of(U["sequence"])]
        (d / "units.json").write_text(json.dumps({"record": {k: U[k] for k in ("sequence", "session_unit", "K", "up", "size")},
                                                  "rows": rows}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prep", "queries", "store", "da2", "pairs", "features"):
        p = sub.add_parser(name)
        p.add_argument("units")
        if name == "queries":
            p.add_argument("photos")
        if name != "prep":
            p.add_argument("out")
            p.add_argument("--only", default="")
        if name in ("queries", "store"):
            p.add_argument("--sam", required=True)
        if name == "features":
            p.add_argument("--scales", required=True)
            p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"prep": cmd_prep, "queries": cmd_queries, "store": cmd_store, "da2": cmd_da2, "pairs": cmd_pairs,
     "features": cmd_features}[a.cmd](a)


if __name__ == "__main__":
    main()
