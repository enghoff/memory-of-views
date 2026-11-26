"""Fetch every MultiScan scan's small files (annotations, alignment, metadata) by range requests -> OUT/meta/.

    python -I ms_meta.py OUTDIR
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import remote_zip as RZ  # noqa: E402

out = Path(sys.argv[1]) / "meta"
out.mkdir(parents=True, exist_ok=True)
files = json.load(open(Path(sys.argv[1]) / "ms_files.json"))
scans = sorted(n.split("/")[1][:-4] for n, s in files if n.startswith("scans/") and n.endswith(".zip"))


def one(s):
    dst = out / f"{s}.annotations.json"
    if dst.exists():
        return s, 0
    for k in range(3):
        try:
            f = RZ.RangeFile(f"scans/{s}.zip", block=1 << 17)
            import io, zipfile
            z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16))
            names = set(z.namelist())
            for m in ("align.json", "json", "annotations.json"):
                n = f"{s}/{s}.{m}"
                if n in names:
                    (out / f"{s}.{m}").write_bytes(z.read(n))
            info = {i.filename.split("/")[-1]: [i.file_size, i.compress_size] for i in z.infolist()}
            (out / f"{s}.members.json").write_text(json.dumps(info))
            return s, f.fetched
        except Exception as e:  # noqa: BLE001
            err = e
    return s, f"failed: {err}"


with ThreadPoolExecutor(8) as ex:
    tot = 0
    for s, r in ex.map(one, scans):
        if isinstance(r, str):
            print(s, r)
        else:
            tot += r
print(len(scans), "scans; fetched", round(tot / 1e6, 1), "MB")
