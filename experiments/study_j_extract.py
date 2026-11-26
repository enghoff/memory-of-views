"""Study J, the join (docs/study-j-join.md, sections 1, 3 and 7): the machine-side extraction over Aria Digital
Twin's (ADT's) *development* share, on one rented AWS machine (by a driver not shipped). Route 8's extraction
(experiments/support_real_extract.py) is reused for everything it already does -- the fetch, the raw recording's
RGB and the rendered depth and instance masks read by device time (`Streams`), the rectification to a 512-pixel
square pinhole of focal 256 (`rect_map`, `c2w_pin`) and the JPEG at quality 95 -- so that J's frames are route 8's
frames byte for byte where they coincide (check 7).

    python -I study_j_extract.py <code_dir> <work_dir> <urls.json> <split.json> <rows.json> <workers>

Per development sequence, fetched from Meta's addresses and deleted once read; one unit folder
<work_dir>/out/units/<seq>/ (DONE written last):

  kept.npz    the store's kept frames, route 2's rate on ADT's 30-a-second stream (`study_j_join.kept_grid`: every
              12th frame from 0): idx (n,); c2w (n, 4, 4) of the upright pinhole; rgb (concatenated JPEGs) and
              rgb_off (n + 1,); inst (n, 512, 512) uint16, the rectified instance map as an index into uids
              (index 0: no object, or no fisheye pixel); uids (m,) uint64, ADT's 64-bit instance ids (uids[0] = 0);
              dt_ns (n, 3), each stream's time from the ground-truth frame (rgb, seg, depth; -1 where not read);
              depth_idx (d,) and depth_mm (d, 512, 512) uint16, the rendered depth on every kept frame inside some
              row's window (0 where no pixel or no depth); things (j,) uint64, centre (j, n, 3) float32 and seen
              (j, n) bool: each row thing's centre on every kept frame (NaN where ADT has no pose) and whether the
              census counts it seen there
  frames.npz  route 8's format (support_real_extract.run_seq) for the frames J's rows read off the grid: every
              row's stored frame L and test frame t, with the row's thing's mask at L; study G's and G2's code read
              it unchanged
  j.json      the record (renders, time offsets, counts, seconds); per row its window (the census rest containing
              L, cut before t: `study_j_join.stay_window`), the sensitivity window ending at L, L_k (the latest
              kept frame in the window on which the census counts the thing seen) and the thing's centre at L;
              the photo candidates (each row thing on each kept frame ADT gives it at least 80% visible: its
              visibility and its visible box in the rectified instance map); and check 7's SHA-256s (every frame
              and mask of frames.npz, and every kept frame and kept-frame mask that route 8 also made)

The extraction refuses any sequence the split does not put in development, unless the driver's reading mode
(for the held-out share) sets STUDY_J_SHARE=reading with the frozen commit
in STUDY_J_FROZEN; then it refuses any sequence outside the held-out share. ADT's licence forbids distributing
derived works: everything stays private to the project.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_HERE = Path(sys.argv[1]) if __name__ in ("__main__", "__mp_main__") and len(sys.argv) > 6 else Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import adt_census as A  # noqa: E402
import study_j_join as J  # noqa: E402
import support_real_extract as X  # noqa: E402

SIZE = X.SIZE
STREAMS = ("rgb", "seg", "depth")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def sha(b) -> str:
    return hashlib.sha256(bytes(b)).hexdigest()


class Index:
    """ADT's 64-bit instance ids as uint16 indices, one table per sequence (index 0 is id 0: no object); refused
    past 65,535 distinct ids. Exact on ids above 2^32 (check 7)."""

    def __init__(self):
        self.uids = [np.uint64(0)]
        self.pos = {0: 0}

    def map(self, seg: np.ndarray, ok: np.ndarray) -> np.ndarray:
        """seg (h, w) of ADT ids (any integer dtype) -> uint16 indices, 0 outside `ok`."""
        s = np.asarray(seg).astype(np.uint64)
        vals, inv = np.unique(s, return_inverse=True)
        lut = np.zeros(len(vals), np.uint16)
        for j, v in enumerate(vals):
            v = int(v)
            if v not in self.pos:
                if len(self.uids) >= 65535:
                    raise ValueError("more than 65,535 instance ids in one sequence")
                self.pos[v] = len(self.uids)
                self.uids.append(np.uint64(v))
            lut[j] = self.pos[v]
        out = lut[inv.reshape(s.shape)]
        out[~ok] = 0
        return out

    def of(self, uid: int) -> int | None:
        return self.pos.get(int(uid))

    def table(self) -> np.ndarray:
        return np.array(self.uids, np.uint64)


def rectify_jpeg(rgb, mx, my, okmap) -> bytes:
    """Route 8's rectified JPEG (support_real_extract.run_seq, unchanged): bilinear remap, black outside the
    fisheye, RGB to BGR, quality JPEG_Q."""
    import cv2
    rr = cv2.remap(np.ascontiguousarray(rgb), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    rr[~okmap] = 0
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rr, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, X.JPEG_Q])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def rect_depth(dep, ui, vi, okmap) -> np.ndarray:
    dr = dep[vi, ui].astype(np.uint16)
    dr[~okmap] = 0
    return dr


def windows(d, st, centre, rows: list) -> list:
    """Per row: the window, the sensitivity window ending at L, L_k (`study_j_join`) and the thing's centre at L."""
    kidx = {u: k for k, u in enumerate(d["tracked"])}
    rid_of: dict = {}
    out = []
    for r in rows:
        k = kidx.get(int(r["uid"]))
        if k is None:
            raise ValueError(f"row {r['row']}: its thing {r['uid']} is not tracked in this sequence")
        if k not in rid_of:
            rid_of[k] = A.rests(centre[k])[0]
        L, t = int(r["L"]), int(r["t"])
        win = J.stay_window(rid_of[k], L, t)
        seen = st[k] == A.S["seen"]
        rec = {"row": int(r["row"]), "uid": int(r["uid"]), "L": L, "t": t, "window": win, "window_L": None,
               "L_k": None, "seen_at_L": bool(seen[L]), "centre_L": [float(x) for x in centre[k, L]]}
        if win is not None:
            wl = (win[0], min(win[1], L))
            rec["window_L"] = wl
            rec["L_k"] = J.last_seen_kept(win, seen)
        out.append(rec)
    return out


def run_seq(seq_dir: Path, seq: str, unit: str, rows: list, things: set, r8: dict, out_dir: Path) -> dict:
    t0 = time.time()
    A.KEEP_FRAMES = True
    d = A.load(seq_dir)
    st, share, centre = A.states(d)
    F = int(d["F"])
    tr = __import__("pandas").read_csv(seq_dir / "aria_trajectory.csv")
    g = np.nanmedian(tr[["gravity_x_world", "gravity_y_world", "gravity_z_world"]].to_numpy(float), 0)
    up = -g / np.linalg.norm(g)
    wins = windows(d, st, centre, rows)
    kept = J.kept_grid(F)
    kpos = {int(f): n for n, f in enumerate(kept)}
    dset = sorted({int(f) for w in wins if w["window"] is not None for f in J.window_kept(tuple(w["window"]))})
    dpos = {f: n for n, f in enumerate(dset)}
    S = X.Streams(seq_dir)
    mx, my, okmap = X.rect_map(d["P"])
    ui, vi = np.clip(np.round(mx).astype(int), 0, A.W - 1), np.clip(np.round(my).astype(int), 0, A.H - 1)
    ix = Index()
    n = len(kept)
    jpgs, offs = [], [0]
    inst = np.zeros((n, SIZE, SIZE), np.uint16)
    dt = -np.ones((n, 3), np.int64)
    dmm = np.zeros((len(dset), SIZE, SIZE), np.uint16)
    for m, f in enumerate(kept):
        f = int(f)
        rgb, dt[m, 0] = S.at("rgb", d["ts"][f])
        jpgs.append(rectify_jpeg(rgb, mx, my, okmap))
        offs.append(offs[-1] + len(jpgs[-1]))
        seg, dt[m, 1] = S.at("seg", d["ts"][f])
        inst[m] = ix.map(seg[vi, ui], okmap)
        if f in dpos:
            dep, dt[m, 2] = S.at("depth", d["ts"][f])
            dmm[dpos[f]] = rect_depth(dep, ui, vi, okmap)
    t_kept = time.time() - t0
    kidx = {u: k for k, u in enumerate(d["tracked"])}
    here = sorted(u for u in things if u in kidx)
    cands = []
    for u in here:
        k, j = kidx[u], ix.of(u)
        if j is None:
            continue
        for m, f in enumerate(kept):
            v = d["vis_skel"][int(f), k]          # ADT's visibility ratio, a share (the census's SEEN is 0.5)
            if not np.isfinite(v) or v < J.PHOTO_VIS:
                continue
            box, px = J.visible_box(inst[m], j)
            if box is not None:
                cands.append({"uid": int(u), "frame": int(f), "vis": float(v), "box": list(box), "px": px})
    # the rows' own frames, in route 8's format and by route 8's code path
    need: dict = {}
    for r in rows:
        need.setdefault(int(r["L"]), set()).add(int(r["uid"]))
        need.setdefault(int(r["t"]), set())
    idx = sorted(need)
    fj, foffs, fdep, mkeys, mbits = [], [0], np.zeros((len(idx), SIZE, SIZE), np.uint16), [], []
    for m, f in enumerate(idx):
        rgb, _ = S.at("rgb", d["ts"][f])
        fj.append(rectify_jpeg(rgb, mx, my, okmap))
        foffs.append(foffs[-1] + len(fj[-1]))
        dep, _ = S.at("depth", d["ts"][f])
        fdep[m] = rect_depth(dep, ui, vi, okmap)
        if need[f]:
            seg, _ = S.at("seg", d["ts"][f])
            sr = seg[vi, ui]
            for uid in sorted(need[f]):
                mk = (sr.astype(np.uint64) == np.uint64(uid)) & okmap
                mkeys.append([f, uid])
                mbits.append(np.packbits(mk.ravel()))
    # check 7's digests
    r8_idx = set(int(f) for f in r8.get("idx", []))
    hashes = {"frames_rgb": {str(f): sha(b) for f, b in zip(idx, fj)},
              "frames_mask": {f"{f}:{u}": sha(b) for (f, u), b in zip(mkeys, mbits)},
              "kept_rgb": {str(int(f)): sha(jpgs[kpos[int(f)]]) for f in kept if int(f) in r8_idx},
              "kept_mask": {}}
    for f, u in r8.get("masks", []):
        if int(f) in kpos:
            j = ix.of(int(u))
            m = inst[kpos[int(f)]] == j if j is not None else np.zeros((SIZE, SIZE), bool)
            hashes["kept_mask"][f"{int(f)}:{int(u)}"] = sha(np.packbits(m.ravel()))
    out_dir.mkdir(parents=True, exist_ok=True)
    cu = np.array(here, np.uint64)
    cen = np.stack([centre[kidx[u]][kept] for u in here]).astype(np.float32) if here else np.zeros((0, n, 3), np.float32)
    seen = np.stack([st[kidx[u]][kept] == A.S["seen"] for u in here]) if here else np.zeros((0, n), bool)
    np.savez_compressed(out_dir / "kept.tmp.npz", idx=kept.astype(np.int64),
                        c2w=np.stack([X.c2w_pin(d, int(f)) for f in kept]) if n else np.zeros((0, 4, 4)),
                        rgb=np.frombuffer(b"".join(jpgs), np.uint8) if jpgs else np.zeros(0, np.uint8),
                        rgb_off=np.array(offs, np.int64), inst=inst, uids=ix.table(), dt_ns=dt,
                        depth_idx=np.array(dset, np.int64), depth_mm=dmm, things=cu, centre=cen, seen=seen)
    (out_dir / "kept.tmp.npz").replace(out_dir / "kept.npz")
    np.savez_compressed(out_dir / "frames.tmp.npz", idx=np.array(idx, np.int64),
                        c2w=np.stack([X.c2w_pin(d, f) for f in idx]) if idx else np.zeros((0, 4, 4)),
                        rgb=np.frombuffer(b"".join(fj), np.uint8) if fj else np.zeros(0, np.uint8),
                        rgb_off=np.array(foffs, np.int64), depth_mm=fdep,
                        mask_key=np.array(mkeys, np.int64).reshape(-1, 2),
                        mask_bits=np.stack(mbits) if mbits else np.zeros((0, SIZE * SIZE // 8), np.uint8))
    (out_dir / "frames.tmp.npz").replace(out_dir / "frames.npz")
    rec = {"sequence": seq, "session_unit": unit, "share": extract_share(), "F": F, "kept": n, "depth_frames": len(dset),
           "row_frames": len(idx), "rows": len(rows), "uids": len(ix.uids), "renders": S.which,
           "max_dt_ns": {k: int(v) for k, v in S.max_dt.items()},
           "kept_max_dt_ns": {s: int(dt[:, j][dt[:, j] >= 0].max()) if (dt[:, j] >= 0).any() else None
                              for j, s in enumerate(STREAMS)},
           "up": up.tolist(), "K": X.K_pin().tolist(), "size": SIZE, "step": J.STEP,
           "seconds": round(time.time() - t0, 1), "seconds_kept": round(t_kept, 1),
           "bytes": {"kept_rgb": int(offs[-1]), "frames_rgb": int(foffs[-1])}}
    (out_dir / "j.json").write_text(json.dumps({"record": rec, "rows": wins, "cands": cands, "hashes": hashes}))
    return rec


# -- the machine-side driver (route 8's `one` and `main`, for J's units) ----------------------------------------

def one(seq, session_unit, items, work, rows, things, r8):
    tmp = Path(os.environ.get("ADT_TMP") or (Path(work) / "tmp")) / seq
    unit = Path(work) / "out" / "units" / seq
    try:
        if (unit / "DONE").exists():
            return seq, {"skipped": True}
        tmp.mkdir(parents=True, exist_ok=True)
        for it in items:
            zp = X.fetch(it, tmp)
            if zp is None:
                return seq, {"error": f"fetch failed: {it['group']}"}
            if zp.suffix == ".zip":
                with zipfile.ZipFile(zp) as z:
                    names = z.namelist()
                    keep = names
                    for pair in X.WANTED:
                        have = [n for n in names if Path(n).name in pair]
                        if have:
                            best = next(n for want in pair for n in have if Path(n).name == want)
                            keep = [n for n in keep if Path(n).name not in pair or n == best]
                    keep = [n for n in keep if not n.endswith("synthetic_video.vrs")]
                    for n in keep:
                        z.extract(n, tmp)
                zp.unlink()
        src = sorted(tmp.rglob("instances.json"))[0].parent
        if src != tmp:
            for p in src.iterdir():
                if not (tmp / p.name).exists():
                    shutil.move(str(p), str(tmp / p.name))
        for p in list(tmp.rglob("*.vrs")):
            if p.parent != tmp and not (tmp / p.name).exists():
                shutil.move(str(p), str(tmp / p.name))
        stage = Path(work) / "out" / "stage" / seq
        rec = run_seq(tmp, seq, session_unit, rows, things, r8, stage)
        unit.parent.mkdir(parents=True, exist_ok=True)
        shutil.rmtree(unit, ignore_errors=True)
        shutil.move(str(stage), str(unit))
        (unit / "DONE").write_text("done")
        return seq, rec
    except Exception:                   # noqa: BLE001
        return seq, {"error": traceback.format_exc(limit=5)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def extract_share() -> str:
    """The share this run extracts: development, unless the driver's reading mode set STUDY_J_SHARE."""
    return os.environ.get("STUDY_J_SHARE", "development")


def main():
    work, urls, split_path, rows_path, workers = (Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
                                                  Path(sys.argv[5]), int(sys.argv[6]))
    items = json.loads(urls.read_text())
    split = json.loads(split_path.read_text())["sequences"]
    R = json.loads(rows_path.read_text())
    things = {int(r["uid"]) for v in R["sequences"].values() for r in v["rows"]}
    sh = extract_share()
    if sh not in ("development", "reading"):
        raise SystemExit(f"unknown share {sh!r}: refused")
    if sh == "reading" and not os.environ.get("STUDY_J_FROZEN"):
        raise SystemExit("the held-out share needs the frozen commit (STUDY_J_FROZEN): refused")
    by_seq = {}
    for it in items:
        if split[it["seq"]]["share"] != sh:
            raise SystemExit(f"{it['seq']} is not {sh} material: refused")
        if it["seq"] not in R["sequences"]:
            raise SystemExit(f"{it['seq']} is not one of study J's sequences: refused")
        by_seq.setdefault(it["seq"], []).append(it)
    (work / "out" / "units").mkdir(parents=True, exist_ok=True)
    log(f"{len(by_seq)} {sh} sequences, {sum(i['size'] for v in by_seq.values() for i in v) / 1e9:.1f} GB")
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pp:
        futs = {pp.submit(one, s, split[s]["unit"], by_seq[s], str(work), R["sequences"][s]["rows"], things,
                          R["route8"].get(s, {})): s for s in sorted(by_seq)}
        for k, f in enumerate(as_completed(futs)):
            seq, r = f.result()
            (work / "out" / f"{seq}.json").write_text(json.dumps(r, default=float))
            log(f"done {k + 1}/{len(futs)} {seq}" + (f" ERROR {r['error'].strip().splitlines()[-1]}" if "error" in r else
                                                       f" {r.get('kept', '-')} kept {r.get('seconds', '-')} s"))
    urls.unlink()
    log("finished; the address list deleted")


if __name__ == "__main__":
    main()
