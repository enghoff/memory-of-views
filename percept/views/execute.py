"""Execution of the memory of views: its own models run from frames on a card (docs/memory-of-views.md,
section 6), where `parity.py`'s replay read the studies' saved vectors, places and maps.

    python -m percept.views.execute photos OUT                      # D3 on every query photo
    python -m percept.views.execute first  OUT [--stores DIR]       # both lookups; the place lifted; one view's depth
    python -m percept.views.execute second OUT [--stores DIR]       # the pair on every view `first` retrieved
    python -m percept.views.execute write  STORES OUT               # P6: six sequences' stores written from frames
           [--only SEQ,...] [--writer sam3|sam21 --boxes 50]        # ... or the sequences named, by either writer
    python -m percept.views.execute p6seqs                          # the six sequences, by seed

Two environments, as the studies used: route 2's (SAM 2.1, DINOv2, Depth Anything V2) for `photos`,
`first` and `write`; MapAnything's for `second`. So the answer path runs in two passes that share nothing but the
view the lookup retrieved: `first` runs the photo's vector (read from `photos`), each lookup, the place lifted from
the supplied sighting with the program's own one-view depth, and the one-view comparison; `second` runs the pair on
each retrieved view and the current view. Both write one small file a sequence with the replay's column names, so
`execute_summary.py` holds each to the replay row for row. Without `--stores` the store is study J's, imported
(regenerated masks); with it, the store this program wrote (`write`), with the writer's own masks: check P6.

Every stage resumes by sequence and records the seconds of each model run it made and the card's peak memory.
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np

from percept.views import adt, adt_saved as SV
from percept.views.inputs import Calibration, Query
from percept.views.parity import LOOKUPS, MASK_HOME, STATUS
from percept.views.rule import NAB, from_reconstruction
from percept.views.store import Store
from percept.views.system import Found, MemoryOfViews, PlaceLookup, WindowLookup, _jpeg_rgb

P6_SEED = 20261122          # fixed before P6 ran: six units, then one sequence of each
P6_UNITS = 6
D3_SAMPLE = 2               # kept frames a sequence whose stored vectors are made again (P4)
MAP_SAMPLE = 20             # maps a sequence compared with study W's saved ones (P4)


def p6_sequences() -> list[str]:
    by_unit: dict = {}
    for r in adt.rows():
        by_unit.setdefault(r["unit"], set()).add(r["seq"])
    rng = np.random.default_rng(P6_SEED)
    units = sorted(rng.choice(sorted(by_unit), P6_UNITS, replace=False).tolist())
    return [str(rng.choice(sorted(by_unit[u]))) for u in units]


def _save(path: Path, cols: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **cols)
    tmp.replace(path)


def _card() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {"card": "cpu"}
    return {"card": torch.cuda.get_device_name(0), "peak_allocated_gb": torch.cuda.max_memory_allocated() / 2 ** 30,
            "peak_reserved_gb": torch.cuda.max_memory_reserved() / 2 ** 30, "torch": torch.__version__}


def _todo(a, folder: Path) -> list[str]:
    only = [s for s in (a.only or "").split(",") if s]
    return [s for s in (only or adt.sequences()) if not (folder / f"{s}.npz").exists()]


def _rows(seq: str, limit: int) -> list[dict]:
    rs = [r for r in adt.rows() if r["seq"] == seq]
    return rs[:limit] if limit else rs


def _store(U, stores) -> Store:
    return SV.import_store(U) if stores is None else Store.load(Path(stores) / f"{U.seq}.npz")


def photo_vectors(out: Path) -> dict:
    z = np.load(Path(out) / "photos.npz")
    return {str(k): v for k, v in zip(z["keys"], z["box"])}


# -- the photos' vectors -------------------------------------------------------------------------------------------

def cmd_photos(a) -> None:
    from percept.views.descriptor import D3
    out = Path(a.out)
    if (out / "photos.npz").exists():
        return
    d3 = D3(a.device)
    ph = adt.photos()
    only = {s for s in (a.only or "").split(",") if s}          # with --only, the photos those sequences' rows use
    need = {(int(r["uid"]), r["unit"]) for r in adt.rows() if r["seq"] in only}
    by_seq: dict = {}
    for (uid, unit), p in ph.items():
        if not only or (int(uid), unit) in need:
            by_seq.setdefault(p["seq"], []).append((uid, unit))
    keys, vecs, secs = [], [], []
    for n, seq in enumerate(sorted(by_seq)):
        U = adt.Unit(seq, truth=False)
        for uid, unit in sorted(by_seq[seq]):
            photo = adt.photo_of({"uid": uid, "unit": unit}, ph, {seq: U})
            t0 = time.perf_counter()
            v = d3.describe(photo.rgb, np.asarray([photo.box], float), window=photo.window)[0]
            secs.append(time.perf_counter() - t0)
            keys.append(f"{int(uid)}|{unit}")
            vecs.append(v)
        print(f"photos {n + 1}/{len(by_seq)} {seq}", flush=True)
    _save(out / "photos.npz", {"keys": np.array(keys), "box": np.stack(vecs), "seconds": np.array(secs),
                               "ident": np.array(json.dumps(d3.ident | _card()))})


# -- first pass: lookups, the lifted place, one view's depth -------------------------------------------------------

def first_sequence(seq: str, qv: dict, d3, evd, stores, limit: int = 0, scales_file=None) -> dict:
    U = adt.Unit(seq)
    rs = _rows(seq, limit)
    scales, folds = SV.stage_scales(scales_file)    # development's halves, or S6's single constants (--scales)
    store = _store(U, stores)
    evd.forget()
    n = len(rs)
    out = {"row": np.array([int(r["row"]) for r in rs]), "store_entries": np.array(len(store)),
           "store_frames": np.array(len(store.jpeg))}
    X = np.full((n, 3), np.nan)
    rule_s = []
    for lk in LOOKUPS:
        if stores is None:
            SV.import_masks(store, MASK_HOME[lk], seq)
        lookup = WindowLookup() if lk == "window" else PlaceLookup(depth_of=evd.depth_of, routing=True)
        M = MemoryOfViews(d3, lookup, evd)
        entry, frame, status = np.full(n, -1, np.int64), np.full(n, -1, np.int64), np.zeros(n, np.int64)
        else_entry, has_mask = np.full(n, -1, np.int64), np.zeros(n, bool)
        box, sim, look_s = np.full((n, 4), np.nan), np.full(n, np.nan), np.zeros(n)
        ev = {h: (np.full((n, NAB), np.nan), np.zeros(n)) for h in (0, 1)}
        for i, r in enumerate(rs):
            q = Query(adt.query_id(r), None, U.frame(int(r["t"])), U.camera)
            hp = adt.help_for(U, r, window=lk == "window", sighting=lk == "place", poses=True)
            cal = Calibration("execution", 1.0, 0, 1.0, lift_scale=SV.half_scales(scales, folds, r["unit"])["G0"])
            t0, d0 = time.perf_counter(), sum(evd.seconds)
            found = M.retrieve(store, q, hp, cal, qvec=qv.get(SV.photo_key(r)))
            look_s[i] = time.perf_counter() - t0 - (sum(evd.seconds) - d0)      # the lookup without the lift's depth
            status[i] = STATUS.index(found.status)
            if lk == "place" and found.place is not None:
                X[i] = found.place
            if found.view is None:
                continue
            entry[i], frame[i], box[i], sim[i] = found.view["entry"], found.view["frame"], found.view["box"], found.view["score"]
            if found.elsewhere is not None:
                else_entry[i] = found.elsewhere["entry"]
            mask = store.mask(found.view["entry"])
            has_mask[i] = mask is not None
            if mask is None:
                continue
            rec = M.reconstruct(store, found, q, hp)
            t1 = time.perf_counter()
            for h in (0, 1):
                e = from_reconstruction(mask, rec, scales[h]["G0"])
                ev[h][0][i], ev[h][1][i] = e.u_ab, float(e.has_foot)
            rule_s.append((time.perf_counter() - t1) / 2)
        out |= {f"{lk}/entry": entry, f"{lk}/frame": frame, f"{lk}/status": status, f"{lk}/else_entry": else_entry,
                f"{lk}/has_mask": has_mask, f"{lk}/box": box, f"{lk}/sim": sim, f"cost/{lk}/lookup_s": look_s}
        for h in (0, 1):
            out[f"{lk}/oneview/{h}/u_ab"], out[f"{lk}/oneview/{h}/has_foot"] = ev[h]
    out |= {"place/X": X, "cost/oneview_s": np.array(evd.seconds), "cost/rule_s": np.array(rule_s)}
    if stores is None:                  # P4: the stored vectors made again; this run's depth beside study W's
        rng = np.random.default_rng(zlib.crc32(seq.encode()))
        fr = np.unique(store.frame[store.has_vec])
        cos = []
        for f in rng.choice(fr, size=min(D3_SAMPLE, len(fr)), replace=False):
            idx = np.flatnonzero((store.frame == f) & store.has_vec)
            v = d3.describe(_jpeg_rgb(store.jpeg[int(f)]), store.box[idx]).astype(np.float32)
            s = store.vec[idx].astype(np.float32)
            cos.append((v * s).sum(1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(s, axis=1)))
        out["p4/d3_cos"] = np.concatenate(cos) if cos else np.zeros(0)
        maps, rel = SV.Maps(seq), []
        for (f, _), d in list(evd._memo.items())[:MAP_SAMPLE]:
            if f in maps._dpos:
                w = maps.single(f).astype(np.float32)
                rel.append(float(np.max(np.abs(d.astype(np.float32) - w) / np.maximum(w, 1e-3))))
        out["p4/oneview_max_rel"] = np.array(rel)
    return out


def cmd_first(a) -> None:
    from percept.views.descriptor import D3
    from percept.views.twoview import EachViewDepth
    out = Path(a.out)
    todo = _todo(a, out / "first")
    if not todo:
        return
    qv = photo_vectors(Path(a.photos or a.out))
    d3, evd = D3(a.device), EachViewDepth(a.device, local_only=True)
    for k, seq in enumerate(todo):
        t0 = time.time()
        got = first_sequence(seq, qv, d3, evd, a.stores, a.limit, a.scales)
        got["card"] = np.array(json.dumps(_card() | {"oneview": evd.ident}))
        _save(out / "first" / f"{seq}.npz", got)
        print(f"first {k + 1}/{len(todo)} {seq}: {len(got['row'])} rows, {len(got['cost/oneview_s'])} depth runs, "
              f"{time.time() - t0:.0f} s", flush=True)


# -- second pass: the pair on each retrieved view ------------------------------------------------------------------

def second_sequence(seq: str, first: Path, pair, stores, limit: int = 0, scales_file=None) -> dict:
    U = adt.Unit(seq)
    rs = _rows(seq, limit)
    F = np.load(first / f"{seq}.npz")
    if [int(x) for x in F["row"]] != [int(r["row"]) for r in rs]:
        raise ValueError(f"{seq}: the first pass's rows are not these rows")
    scales = SV.stage_scales(scales_file)[0]       # both halves equal under --scales
    store = _store(U, stores)
    maps = SV.Maps(seq) if stores is None else None
    n = len(rs)
    out, cache, secs, rel = {"row": F["row"]}, {}, [], []
    for lk in LOOKUPS:
        if stores is None:
            SV.import_masks(store, MASK_HOME[lk], seq)
        M = MemoryOfViews(None, WindowLookup(), pair)          # the view is the first pass's: no lookup runs here
        ev = {h: (np.full((n, NAB), np.nan), np.zeros(n)) for h in (0, 1)}
        for i, r in enumerate(rs):
            e = int(F[f"{lk}/entry"][i])
            if e < 0 or not F[f"{lk}/has_mask"][i]:
                continue
            found = Found("view", store.view(e, float(F[f"{lk}/sim"][i])))
            key = (int(found.view["frame"]), int(r["t"]))
            if key not in cache:
                q = Query(adt.query_id(r), None, U.frame(int(r["t"])), U.camera)
                hp = adt.help_for(U, r, poses=True)
                t0 = time.perf_counter()
                cache[key] = M.reconstruct(store, found, q, hp)
                secs.append(time.perf_counter() - t0)
                if maps is not None and key in maps._ppos and len(rel) < MAP_SAMPLE:
                    w = maps.pair(*key)[0].astype(np.float32)
                    d = np.asarray(cache[key].depth[0], np.float32)
                    ok = np.isfinite(w) & np.isfinite(d)
                    rel.append(float(np.max(np.abs(d - w)[ok] / np.maximum(w[ok], 1e-3))) if ok.any() else np.nan)
            mask = store.mask(e)
            for h in (0, 1):
                x = from_reconstruction(mask, cache[key], scales[h]["G1M"])
                ev[h][0][i], ev[h][1][i] = x.u_ab, float(x.has_foot)
        for h in (0, 1):
            out[f"{lk}/pair/{h}/u_ab"], out[f"{lk}/pair/{h}/has_foot"] = ev[h]
    out |= {"cost/pair_s": np.array(secs), "p4/pair_max_rel": np.array(rel)}
    return out


def cmd_second(a) -> None:
    from percept.views.twoview import MapAnythingPair
    out = Path(a.out)
    todo = [s for s in _todo(a, out / "second") if (out / "first" / f"{s}.npz").exists()]
    if not todo:
        return
    pair = MapAnythingPair(a.device)
    for k, seq in enumerate(todo):
        t0 = time.time()
        got = second_sequence(seq, out / "first", pair, a.stores, a.limit, a.scales)
        got["card"] = np.array(json.dumps(_card() | {"pair": pair.ident}))
        _save(out / "second" / f"{seq}.npz", got)
        print(f"second {k + 1}/{len(todo)} {seq}: {len(got['cost/pair_s'])} pairs, {time.time() - t0:.0f} s", flush=True)


# -- P6: stores written from frames --------------------------------------------------------------------------------

def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    ar = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])     # noqa: E731
    return ix * iy / np.maximum(ar(a)[:, None] + ar(b)[None, :] - ix * iy, 1e-9)


def write_sequence(seq: str, sam, d3, stores: Path, limit: int = 0) -> dict:
    """One sequence's store from its kept frames, each part timed; and, for P4, how many of study J's stored regions
    this writer made again on the same kept frame (box overlap 0.9 or more)."""
    U = adt.Unit(seq, truth=False)
    M = MemoryOfViews(d3, None, None, proposer=sam, name="writer", kept_step=adt.STEP)
    store = M.new_store((adt.SIZE, adt.SIZE))
    store.meta["fps"] = adt.FPS
    kept = U.kept[:limit] if limit else U.kept
    secs = [M.write_frame(store, U.frame(f), U.jpeg(f)) for f in kept]
    t0 = time.perf_counter()
    store.save(stores / f"{seq}.npz")
    jstore, best = SV.J_HOME / "store" / seq / "store.npz", []
    z = np.load(jstore) if jstore.exists() else None          # absent where only the frames were shipped (a pod)
    for f in (kept if z is not None else []):
        a, b = z["box"][z["frame"] == f].astype(float), store.box[store.frame == f].astype(float)
        if len(a):
            best.append(_iou(a, b).max(1) if len(b) else np.zeros(len(a)))
    best = np.concatenate(best) if best else np.zeros(0)
    col = lambda k: np.array([s[k] for s in secs])              # noqa: E731
    return {"seq": seq, "kept_frames": len(kept), "video_seconds": len(kept) * adt.STEP / adt.FPS,
            "kept_grid_steps": sorted({int(x) for x in np.diff(kept)}),
            "regions": int(len(store)), "regions_a_frame": float(col("regions").mean()),
            "seconds_a_kept_frame": {k: {"mean": float(col(k).mean()), "median": float(np.median(col(k)))}
                                     for k in ("proposer", "descriptor", "store")},
            "save_seconds": time.perf_counter() - t0, "bytes": store.nbytes(),
            "study_j_regions_on_these_frames": int(len(best)),
            "made_again_iou_0.9": float((best >= 0.9).mean()) if len(best) else None,
            "made_again_iou_0.5": float((best >= 0.5).mean()) if len(best) else None} | _card()


def cmd_write(a) -> None:
    from percept.views.descriptor import D3
    from percept.views.proposer import Sam21Auto, make
    stores, out = Path(a.stores), Path(a.out) / "write"
    seqs = [s for s in (a.only.split(",") if a.only else p6_sequences()) if not (out / f"{s}.json").exists()]
    if not seqs:
        return
    if a.writer == "sam21":
        sam = Sam21Auto(Path(a.sam), a.device, points_per_batch=a.ppb)
    else:
        sam = make(a.writer, a.device, a.sam3, boxes=a.boxes)
    d3 = D3(a.device)
    out.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        got = write_sequence(seq, sam, d3, stores, a.limit) | {"proposer": sam.ident, "descriptor": d3.ident}
        (out / f"{seq}.json").write_text(json.dumps(got, indent=1))
        print(f"write {seq}: {got['kept_frames']} kept frames, {got['regions']} regions, "
              f"{sum(v['mean'] for v in got['seconds_a_kept_frame'].values()):.2f} s a kept frame", flush=True)


def main() -> None:
    from percept.views import weights as WG
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    adt.add_source_args(ap)                       # --records DIR --units DIR: another share's rows (default development)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("photos", "first", "second", "write"):
        p = sub.add_parser(name)
        if name == "write":
            p.add_argument("stores")
            p.add_argument("--sam", default=str(WG.checkpoint(WG.SAM21)), help="sam21: the checkpoint (its pinned file in the weights folder)")
            p.add_argument("--ppb", type=int, default=64)
            p.add_argument("--writer", default="sam3", choices=("sam3", "sam21"),
                           help="the store's writer: SAM 3's detector (default) or SAM 2.1's automatic masks")
            p.add_argument("--boxes", type=int, default=50, help="sam3: boxes kept a kept frame")
            p.add_argument("--sam3", default=str(WG.checkpoint(WG.SAM3)), help="sam3: the checkpoint (its pinned file in the weights folder)")
        p.add_argument("out")
        if name in ("first", "second"):
            p.add_argument("--stores", default=None)
            p.add_argument("--photos", default=None)
            p.add_argument("--scales", default=None, help="S6's single depth constants {\"pair\": x, \"oneview\": y} "
                           "for every row (default: development's per-half constants by the row's half)")
        p.add_argument("--only", default="")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("--device", default="cuda")
    sub.add_parser("p6seqs")
    a = ap.parse_args()
    with adt.using(adt.source_from_args(a)):
        if a.cmd == "p6seqs":
            print(",".join(p6_sequences()))
            return
        {"photos": cmd_photos, "first": cmd_first, "second": cmd_second, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    main()
