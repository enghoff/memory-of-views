"""Machine-side runner of the ADT census: fetch each sequence's ground truth and online calibration,
check them, count, and keep the held-out share to totals only.

Run on the rented machine by the project's machine driver (not shipped):
  python -I adt_census_run.py <code_dir> <work_dir> <urls.json> <split.json> <workers>
`urls.json` lists {seq, group, filename, sha1, size, url} for the `main_groundtruth` and
`mps_slam_calibration` groups; it is deleted once every download has finished. Each zip is checked
against its published SHA-1, unpacked into <work_dir>/gt/<seq>/ and counted by adt_census.run_seq.
Results go to <work_dir>/results/; at the end the development share's per-sequence results are
copied to <work_dir>/out/dev/ and both shares' totals written to <work_dir>/out/totals/. The
held-out share's per-sequence results never leave the machine. Progress lines name no counts.
"""
import hashlib
import json
import multiprocessing
import shutil
import sys
import time
import traceback
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

CODE, WORK, URLS, SPLIT, WORKERS = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, str(CODE))
import adt_census  # noqa: E402
import adt_census_split  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) research-download/1.0"}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def fetch(item, zips: Path):
    dest = zips / item["filename"]
    for attempt in range(5):
        try:
            h = hashlib.sha1()
            req = urllib.request.Request(item["url"], headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    h.update(b)
                    f.write(b)
            if h.hexdigest() == item["sha1"] and dest.stat().st_size == item["size"]:
                return dest
            log(f"checksum or size mismatch on {item['filename']} (try {attempt + 1})")
        except Exception as e:          # noqa: BLE001 -- retried, then reported
            log(f"fetch failed {item['filename']} (try {attempt + 1}): {type(e).__name__}")
        time.sleep(5 * (attempt + 1))
    dest.unlink(missing_ok=True)
    return None


def unpack(zp: Path, seq_dir: Path):
    seq_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp) as z:
        z.extractall(seq_dir)
    zp.unlink()


def normalise(seq_dir: Path):
    """Move the ground-truth files up to seq_dir if the zip nested them in a folder."""
    hits = sorted(seq_dir.rglob("instances.json"))
    if not hits:
        raise FileNotFoundError("no instances.json in the ground truth")
    src = hits[0].parent
    if src != seq_dir:
        for p in src.iterdir():
            target = seq_dir / p.name
            if not target.exists():
                shutil.move(str(p), str(target))


def count(seq: str, seq_dir: str, out: str):
    try:
        res = adt_census.run_seq(Path(seq_dir))
        Path(out).write_text(json.dumps(res, default=float))
        shutil.rmtree(seq_dir, ignore_errors=True)      # unpacked, the whole set would not fit the disk
        return seq, None
    except Exception:                   # noqa: BLE001 -- reported per sequence
        return seq, traceback.format_exc(limit=3)


def main():
    t0 = time.time()
    items = json.loads(URLS.read_text())
    zips, gt, results, out = WORK / "zips", WORK / "gt", WORK / "results", WORK / "out"
    for p in (zips, gt, results, out / "dev", out / "totals"):
        p.mkdir(parents=True, exist_ok=True)
    by_seq = {}
    for it in items:
        by_seq.setdefault(it["seq"], []).append(it)
    log(f"{len(by_seq)} sequences, {sum(i['size'] for i in items) / 1e9:.2f} GB to fetch")
    failed, errors, done = [], {}, 0
    pending = {}
    with ThreadPoolExecutor(8) as tp, ProcessPoolExecutor(WORKERS, mp_context=multiprocessing.get_context("spawn")) as pp:
        def get_seq(seq):
            ok = True
            for it in by_seq[seq]:
                zp = fetch(it, zips)
                if zp is None:
                    ok = False
                    continue
                unpack(zp, gt / seq)
            if ok:
                normalise(gt / seq)
            return seq, ok
        futs = [tp.submit(get_seq, s) for s in sorted(by_seq)]
        fetched = 0
        for f in as_completed(futs):
            seq, ok = f.result()
            fetched += 1
            if not ok:
                failed.append(seq)
                continue
            pending[pp.submit(count, seq, str(gt / seq), str(results / f"{seq}.json"))] = seq
            if fetched % 20 == 0:
                log(f"fetched {fetched}/{len(by_seq)}")
        URLS.unlink()
        log(f"all fetches finished ({len(failed)} failed); the address list deleted")
        for f in as_completed(pending):
            seq, err = f.result()
            done += 1
            if err:
                errors[seq] = err
                log(f"count failed: {seq}: {err.strip().splitlines()[-1]}")
            if done % 20 == 0:
                log(f"counted {done}/{len(pending)}")
    # rule 2 of the split: concurrent sequences named in metadata join one unit
    split = json.loads(SPLIT.read_text())
    concurrent = {}
    for p in results.glob("*.json"):
        r = json.loads(p.read_text())
        c = (r.get("meta") or {}).get("concurrent_sequence") or ""
        if c:
            names = split["sequences"]
            match = ([n for n in names if n == c] or [n for n in names if n.startswith(c)]
                     or [n for n in names if c in n])
            concurrent[r["sequence"]] = match[0] if match else c
    changed = adt_census_split.merge_concurrent(split, concurrent)
    (out / "split_merged.json").write_text(json.dumps(split, indent=1))
    log(f"concurrent links found: {len(concurrent)}; shares changed by them: {len(changed)}")
    for name, v in split["sequences"].items():
        p = results / f"{name}.json"
        if v["share"] == "development" and p.exists():
            shutil.copy(p, out / "dev" / p.name)
    adt_census.total(str(out / "split_merged.json"), str(results), str(out / "totals"))
    info = {"seconds": round(time.time() - t0), "sequences": len(by_seq), "fetch_failed": failed,
            "count_failed": {k: v.strip().splitlines()[-1] for k, v in errors.items()},
            "concurrent_links": concurrent, "shares_changed_by_concurrent": changed,
            "code_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(CODE.glob("*.py"))}}
    (out / "run_info.json").write_text(json.dumps(info, indent=1))
    log(f"finished in {info['seconds']} s")


if __name__ == "__main__":
    main()
