"""Second pass of the ADT census on the development share: is a vacated old place seen *empty*
(nothing in front of it, nothing on it), and what hides a covered thing -- read from ADT's rendered
depth and instance masks; and frames of chosen events drawn for a person to check.

Design: docs/survey/real-label-audit.md ("The ADT count"). Runs on a rented machine
with projectaria-tools 2.4.0, started with --depth by the project's machine driver (not shipped):
  python -I adt_census_depth.py <code_dir> <work_dir> <urls.json> <plan.json> <workers>
`plan.json`: {"sequences": [names], "frames": {name: [[uid, [frame, ...]], ...]}} -- development
sequences only. Per sequence the ground truth, online calibration, depth and segmentation groups are
fetched (and the raw recording where frames are asked for), checked against their SHA-1 and
deleted once read.

The footprint test is the audit's (experiments/label_audit_adt.py): the old box's 3x3x3 grid, seen
empty when at least half of it projects into the image and at least EMPTY_SHARE of those points are
free -- rendered depth no nearer than the point less EMPTY_TOL_M, and the pixel not the thing
itself. Depth and masks *with* the people's bodies are used where the sequence has them, so a hand
over the old place is not read as empty. The control is the same test on frames where the thing
still rests at that place in view: it must not say empty. At most MAX_TEST frames per event are
tested, evenly spaced. Because most of a thin or open thing's box is air, the place is also called
empty only if no pixel of the thing itself lies inside the old box's outline in the image (added
after the first development run read 23 of 50 control frames of a chair, and 22 of 60 of a spoon,
as empty; compact things read none).
"""
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import time
import traceback
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]) if __name__ in ("__main__", "__mp_main__") and len(sys.argv) > 5
                       else Path(__file__).resolve().parent))
import adt_census as A  # noqa: E402

WORK = Path(".")

EMPTY_TOL_M = 0.03
EMPTY_SHARE = 0.8
MAX_TEST = 20       # frames tested per unseen move, vacant and control each
RELOC_TEST = 8      # per removal
COVER_TEST = 5      # per covered stretch
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) research-download/1.0"}
GROUPS = ("main_groundtruth", "mps_slam_calibration", "depth", "segmentation")
WANTED = (("depth_images_with_skeleton.vrs", "depth_images.vrs"),
          ("segmentations_with_skeleton.vrs", "segmentations.vrs"))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def fetch(item, dest_dir: Path):
    dest = dest_dir / item["filename"]
    for attempt in range(5):
        try:
            h = hashlib.sha1()
            with urllib.request.urlopen(urllib.request.Request(item["url"], headers=UA), timeout=300) as r, \
                    open(dest, "wb") as f:
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    h.update(b)
                    f.write(b)
            if h.hexdigest() == item["sha1"] and dest.stat().st_size == item["size"]:
                return dest
            log(f"checksum or size mismatch on {item['filename']} (try {attempt + 1})")
        except Exception as e:          # noqa: BLE001
            log(f"fetch failed {item['filename']} (try {attempt + 1}): {type(e).__name__}")
        time.sleep(10 * (attempt + 1))
    dest.unlink(missing_ok=True)
    return None


def even(frames, n):
    frames = list(frames)
    if len(frames) <= n:
        return frames
    return [frames[int(round(i))] for i in np.linspace(0, len(frames) - 1, n)]


class Renders:
    def __init__(self, seq_dir: Path):
        from projectaria_tools.core import data_provider
        from projectaria_tools.core.stream_id import StreamId
        self.which = {}
        self.p = {}
        for kind, names, sid in (("depth", ("depth_images_with_skeleton.vrs", "depth_images.vrs"), "345-1"),
                                 ("seg", ("segmentations_with_skeleton.vrs", "segmentations.vrs"), "400-1")):
            path = next((seq_dir / n for n in names if (seq_dir / n).exists()), None)
            if path is None:
                raise FileNotFoundError(f"no {kind} recording")
            self.which[kind] = path.name
            self.p[kind] = (data_provider.create_vrs_data_provider(str(path)), StreamId(sid))

    def at(self, kind, ts_ns):
        from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
        prov, sid = self.p[kind]
        img, rec = prov.get_image_data_by_time_ns(sid, int(ts_ns), TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
        return img.to_numpy_array(), abs(int(rec.capture_timestamp_ns) - int(ts_ns))


def project_old(d, t, grid):
    """The old box grid's in-image points at frame t (pixels, camera depth), or None when under half
    of it projects into the image."""
    pc = (d["R_cw"][t] @ np.asarray(grid).T).T + d["t_cw"][t]
    ok = A.in_image(pc, d["P"])
    if ok.sum() < A.IN_IMAGE * len(pc):
        return None
    uv = A.fisheye624_project(pc[ok], d["P"])
    u = np.clip(uv[:, 0].astype(int), 0, A.W - 1)
    v = np.clip(uv[:, 1].astype(int), 0, A.H - 1)
    return u, v, pc[ok, 2]


def footprint_eval(proj, dep, seg, uid):
    """'empty' or 'occupied_or_covered' for a projected old box grid on one frame's renders."""
    import cv2
    u, v, z = proj
    free = (dep[v, u] / 1000.0 >= z - EMPTY_TOL_M) & (seg[v, u].astype(np.uint64) != np.uint64(uid))
    # Most of a thin or open thing's box is air (a spoon, a fork, a chair): its grid points then read
    # free while it still stands there, so the place is called empty only if no pixel of the thing
    # itself lies inside the old box's outline in the image.
    mask = np.zeros((A.H, A.W), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.stack([u, v], 1).astype(np.int32)), 1)
    own = int((seg[mask.astype(bool)].astype(np.uint64) == np.uint64(uid)).sum())
    return "empty" if free.mean() >= EMPTY_SHARE and own == 0 else "occupied_or_covered"


def footprint(d, R, t, grid, uid):
    """The footprint test at frame t, reading its renders (used by the sample's check)."""
    proj = project_old(d, t, grid)
    if proj is None:
        return "out_of_view", None
    dep, dt1 = R.at("depth", d["ts"][t])
    seg, dt2 = R.at("seg", d["ts"][t])
    return footprint_eval(proj, dep, seg, uid), max(dt1, dt2)


def draw(d, seq_dir, frames_req, out_dir, res):
    """Frames of chosen events from the raw recording's RGB stream, read by device time so that
    they are the ground truth's own frames (the preview video starts earlier and is turned upright),
    with the thing's box grid (green), its old place's grid where the event has one (red) and the
    visibility file's boxes (blue); turned upright afterwards for viewing."""
    import cv2
    import pandas as pd
    from projectaria_tools.core import data_provider
    from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
    from projectaria_tools.core.stream_id import StreamId
    vrs = sorted(seq_dir.glob("*main_recording.vrs")) or sorted(seq_dir.glob("video.vrs"))
    if not vrs:
        return {"error": "no raw recording"}
    prov = data_provider.create_vrs_data_provider(str(vrs[0]))
    sid = StreamId("214-1")
    bbp = seq_dir / "2d_bounding_box_with_skeleton.csv"
    bb = pd.read_csv(bbp if bbp.exists() else seq_dir / "2d_bounding_box.csv", dtype={"stream_id": str})
    bb = bb[bb.stream_id == "214-1"]
    grids = {e["uid"]: e.get("_grid") for e in res["events"] if e.get("_grid")}
    info = {"gt_frames": d["F"], "images": [], "max_dt_ns": 0}
    for uid, frames in frames_req:
        k = d["dyn_index"].get(uid)
        for f in frames:
            img, rec = prov.get_image_data_by_time_ns(sid, int(d["ts"][f]), TimeDomain.DEVICE_TIME,
                                                      TimeQueryOptions.CLOSEST)
            info["max_dt_ns"] = max(info["max_dt_ns"], abs(int(rec.capture_timestamp_ns) - int(d["ts"][f])))
            img = cv2.cvtColor(np.ascontiguousarray(img.to_numpy_array()), cv2.COLOR_RGB2BGR)
            rows = bb[(bb["timestamp[ns]"] - d["ts"][f]).abs() <= 1_000_000]
            for r in rows.itertuples(index=False):
                cv2.rectangle(img, (int(r[3]), int(r[5])), (int(r[4]), int(r[6])), (255, 0, 0), 1)
            for pts, col in ((grids.get(uid), (0, 0, 255)),
                             (None if k is None or np.isnan(d["td"][k, f, 0]) else
                              A.grid_world(d["aabb"][uid], d["Rd"][k, f], d["td"][k, f]), (0, 255, 0))):
                if pts is None:
                    continue
                pc = (d["R_cw"][f] @ np.asarray(pts).T).T + d["t_cw"][f]
                okp = A.in_image(pc, d["P"])
                for (u, v) in A.fisheye624_project(pc[okp], d["P"]):
                    cv2.circle(img, (int(u), int(v)), 4, col, -1)
            img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
            name = f"{res['sequence']}_{uid}_{f}.jpg"
            cv2.imwrite(str(out_dir / name), img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            info["images"].append(name)
    return info


def one(seq, items, frames_req, out_dir, work):
    t0 = time.time()
    # Scratch in memory where the machine allows (ADT_TMP, e.g. /dev/shm/adt): on a rented disk's
    # baseline 125 MB/s, fetching and unpacking 8 GB a sequence for 12 workers left the disk 95%
    # busy and the cores idle (run 5, 18 November).
    tmp = Path(os.environ.get("ADT_TMP") or (Path(work) / "tmp")) / seq
    try:
        tmp.mkdir(parents=True, exist_ok=True)
        for it in items:
            zp = fetch(it, tmp)
            if zp is None:
                return seq, {"error": f"fetch failed: {it['group']}"}
            if zp.suffix == ".zip":          # the preview video and the raw recording come bare
                with zipfile.ZipFile(zp) as z:
                    names = z.namelist()
                    keep = names
                    for pair in WANTED:      # of a recording with and without bodies, only the one read
                        have = [n for n in names if Path(n).name in pair]
                        if have:
                            best = next(n for want in pair for n in have if Path(n).name == want)
                            keep = [n for n in keep if Path(n).name not in pair or n == best]
                    for n in keep:
                        z.extract(n, tmp)
                zp.unlink()
        hits = sorted(tmp.rglob("instances.json"))
        src = hits[0].parent
        if src != tmp:
            for p in src.iterdir():
                if not (tmp / p.name).exists():
                    shutil.move(str(p), str(tmp / p.name))
        for p in list(tmp.rglob("*.vrs")) + list(tmp.rglob("*.mp4")):
            if p.parent != tmp and not (tmp / p.name).exists():
                shutil.move(str(p), str(tmp / p.name))
        A.KEEP_FRAMES = True
        d = A.load(tmp)
        st, share, centre = A.states(d)
        ev, moves, jumps = A.events(d, st, share, centre)
        res = {"sequence": seq, "events": ev}
        R = Renders(tmp)
        out = {"sequence": seq, "renders": R.which, "moved": [], "covered": [], "relocations": []}
        jobs = {}                      # frame -> callbacks on (depth, masks); each frame read once

        def fp(f, grid, uid, sink):
            proj = project_old(d, f, grid)
            if proj is None:
                sink.append((f, "out_of_view"))
            else:
                jobs.setdefault(f, []).append(
                    lambda dep, seg, f=f, proj=proj, uid=uid, sink=sink:
                    sink.append((f, footprint_eval(proj, dep, seg, uid))))

        pending = []
        for e in ev:
            if e["type"] in ("moved_unseen", "moved_partly_seen") and not e.get("jump"):
                rec = {k: e[k] for k in ("object", "uid", "type", "outcome", "last_seen_s", "unseen_s",
                                         "old_place_in_view_vacant_frames")}
                sinks = {"vacant": [], "control": []}
                for key in sinks:
                    for f in even(e.get("_" + key, []), MAX_TEST):
                        fp(f, e["_grid"], e["uid"], sinks[key])
                pending.append(("moved", rec, sinks, None))
            elif e["type"] == "stayed" and e.get("_covered"):
                k = e["_k"]
                sink = []
                for f in even(e["_covered"], COVER_TEST):
                    pc = (d["R_cw"][f] @ centre[k, f]) + d["t_cw"][f]
                    if not A.in_image(pc[None], d["P"])[0]:
                        continue
                    u, v = A.fisheye624_project(pc[None], d["P"])[0]
                    jobs.setdefault(f, []).append(
                        lambda dep, seg, u=int(u), v=int(v), z=float(pc[2]), sink=sink:
                        sink.append((int(seg[v, u]), z - dep[v, u] / 1000.0)))
                pending.append(("covered", e, sink, None))
        for m in moves:
            if not m.get("known") or not m.get("_vacant"):
                continue
            rec = {k: m[k] for k in ("object", "dist_m", "max_vis_during", "vacant_frames", "vacant_before_next_seen")}
            sinks = {"vacant": [], "control": []}
            for key in sinks:
                for f in even(m.get("_" + key, []), RELOC_TEST):
                    fp(f, m["_grid"], m["_uid"], sinks[key])
            pending.append(("relocation", rec, sinks, m["_next_seen"]))
        max_dt = 0
        for f in sorted(jobs):
            dep, dt1 = R.at("depth", d["ts"][f])
            seg, dt2 = R.at("seg", d["ts"][f])
            max_dt = max(max_dt, dt1, dt2)
            for cb in jobs[f]:
                cb(dep, seg)
        out["frames_read"] = len(jobs)

        def tally(cls, nxt=None):
            r = {"tested": len(cls), "empty": sum(1 for _, c in cls if c == "empty"),
                 "occupied_or_covered": sum(1 for _, c in cls if c == "occupied_or_covered")}
            if nxt is not None:
                r["empty_before_next_seen"] = sum(1 for f, c in cls if c == "empty" and f < nxt)
            else:
                r["first_empty_s"] = next((round(f / A.FPS, 2) for f, c in sorted(cls) if c == "empty"), None)
            return r

        for kind, rec, sinks, nxt in pending:
            if kind == "covered":
                e = rec
                ids = [i for i, _ in sinks]
                occ = Counter_top(ids)
                out["covered"].append({
                    "object": e["object"], "uid": e["uid"], "covered_frames": e["covered_frames"],
                    "raycast": e.get("occluder"), "tested": len(ids),
                    "self_at_centre": sum(1 for i in ids if i == e["uid"]),
                    "occluder_seg": {"category": d["objects"].get(occ, {}).get("category") if occ else None,
                                     "movable": bool(occ in set(d["dyn"])) if occ else None,
                                     "is_object": bool(occ in d["objects"]) if occ else None},
                    "gap_m_median": round(float(np.median([g for _, g in sinks])), 3) if sinks else None})
                continue
            for key in ("vacant", "control"):
                rec[key] = tally(sinks[key], nxt)
            out["moved" if kind == "moved" else "relocations"].append(rec)
        out["max_render_dt_ns"] = int(max_dt)
        if frames_req:
            out["images"] = draw(d, tmp, frames_req, out_dir, res)
        out["seconds"] = round(time.time() - t0)
        return seq, out
    except Exception:                   # noqa: BLE001
        return seq, {"error": traceback.format_exc(limit=4)}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def Counter_top(ids):
    if not ids:
        return None
    vals, counts = np.unique(np.array(ids, dtype=np.int64), return_counts=True)
    return int(vals[np.argmax(counts)])


def summary(folder: str) -> dict:
    """Totals over a depth pass's per-sequence results (development share only)."""
    from collections import Counter, defaultdict
    t = Counter()
    units = defaultdict(set)
    split = json.loads((Path(__file__).resolve().parent / "adt_census_split.json").read_text())["sequences"]
    ctl_by_obj = Counter()
    files = {f.stem: f for f in Path(folder).glob("*.json")}
    files.update({f.parent.name: f for f in Path(folder).glob("*/result.json")})
    for f in [files[k] for k in sorted(files)]:
        r = json.loads(f.read_text())
        if "error" in r:
            t["sequences_failed"] += 1
            continue
        t["sequences"] += 1
        unit = split[r["sequence"]]["unit"]
        t["max_render_dt_ms"] = max(t["max_render_dt_ms"], round(r["max_render_dt_ns"] / 1e6))
        for m in r["moved"]:
            kind = m["type"]
            t[f"{kind}/tested_events"] += 1
            if m["vacant"]["tested"]:
                t[f"{kind}/vacant_in_view"] += 1
                t[f"{kind}/vacant_frames_tested"] += m["vacant"]["tested"]
                t[f"{kind}/vacant_frames_empty"] += m["vacant"]["empty"]
            if m["vacant"]["empty"]:
                t[f"{kind}/seen_empty"] += 1
                units[f"{kind}/seen_empty"].add(unit)
            t["control_frames_tested"] += m["control"]["tested"]
            t["control_frames_empty"] += m["control"]["empty"]
        for m in r["relocations"]:
            t["removals/tested"] += 1
            t["removals/vacant_frames_tested"] += m["vacant"]["tested"]
            t["removals/vacant_frames_empty"] += m["vacant"]["empty"]
            if m["vacant"]["empty"]:
                key = "removals/seen_empty/" + ("move_unseen" if m["max_vis_during"] < A.HIDDEN else "move_seen")
                t[key] += 1
                units[key].add(unit)
            if m["vacant"]["empty_before_next_seen"]:
                t["removals/seen_empty_before_next_seen"] += 1
            t["control_frames_tested"] += m["control"]["tested"]
            t["control_frames_empty"] += m["control"]["empty"]
            if m["control"]["empty"]:
                ctl_by_obj[m["object"]] += m["control"]["empty"]
        for c in r["covered"]:
            t["covered/events"] += 1
            t["covered/frames_tested"] += c["tested"]
            t["covered/self_at_centre"] += c["self_at_centre"]
            rc, sg = (c.get("raycast") or {}), c["occluder_seg"]
            if sg.get("category") is not None:
                t["covered/seg_occluder_is_object"] += 1
                t["covered/seg_and_raycast_same_category"] += int(rc.get("category") == sg.get("category"))
                t["covered/seg_occluder_movable"] += int(bool(sg.get("movable")))
            else:
                t["covered/seg_occluder_not_an_object"] += 1
    out = {"totals": dict(sorted(t.items())), "units_with": {k: len(v) for k, v in sorted(units.items())},
           "control_empty_by_object": dict(ctl_by_obj.most_common())}
    print(json.dumps(out, indent=1))
    return out


def main():
    global WORK
    if sys.argv[1] == "summary":
        summary(sys.argv[2])
        return
    WORK, URLS, PLAN, WORKERS = Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
    items = json.loads(URLS.read_text())
    plan = json.loads(PLAN.read_text())
    out_dir = WORK / "out_depth"
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "units").mkdir(parents=True, exist_ok=True)
    by_seq = {}
    for it in items:
        by_seq.setdefault(it["seq"], []).append(it)
    seqs = [s for s in plan["sequences"] if s in by_seq]
    log(f"{len(seqs)} sequences to read")
    results = {}
    with ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as pp:
        futs = {}
        for s in seqs:
            its = [i for i in by_seq[s] if i["group"] in GROUPS or (i["group"] == "main_vrs" and s in plan["frames"])]
            futs[pp.submit(one, s, its, plan["frames"].get(s, []), out_dir / "images", str(WORK))] = s
        for k, f in enumerate(as_completed(futs)):
            seq, r = f.result()
            results[seq] = r
            (out_dir / f"{seq}.json").write_text(json.dumps(r, indent=1, default=float))
            unit = out_dir / "units" / seq          # fetched by the driver as each finishes (spot reclaims)
            unit.mkdir(parents=True, exist_ok=True)
            (unit / "result.json").write_text(json.dumps(r, indent=1, default=float))
            for im in (r.get("images") or {}).get("images", []):
                if (out_dir / "images" / im).exists():
                    shutil.copy(out_dir / "images" / im, unit / im)
            (unit / "DONE").write_text("done")
            log(f"read {k + 1}/{len(seqs)}" + (f" ERROR {seq}: {r['error'].strip().splitlines()[-1]}" if "error" in r else ""))
    URLS.unlink()
    log("finished; the address list deleted")


if __name__ == "__main__":
    main()
