"""One MultiScan scan's geometry read over range requests: annotated mesh, per-frame cameras, annotations, alignment."""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import remote_zip as RZ  # noqa: E402

FLIP = np.diag([1.0, -1.0, -1.0, 1.0])     # ARKit camera axes (y up, z back) -> OpenCV (y down, z forward)


def parse_ply(b: bytes):
    """(V (n,3) float64, F (m,3) int64, face objectId (m,), face partId (m,)) of MultiScan's binary annotated ply."""
    end = b.index(b"end_header\n") + len(b"end_header\n")
    head = b[:end].decode("ascii").splitlines()
    nv = int(next(l for l in head if l.startswith("element vertex")).split()[-1])
    nf = int(next(l for l in head if l.startswith("element face")).split()[-1])
    vprops = []
    cur = None
    fprops = []
    for l in head:
        if l.startswith("element"):
            cur = l.split()[1]
        elif l.startswith("property") and cur == "vertex":
            vprops.append((l.split()[2], l.split()[1]))
        elif l.startswith("property") and cur == "face":
            fprops.append(l.split()[1:])
    tmap = {"double": "<f8", "float": "<f4", "uchar": "u1", "ushort": "<u2", "int": "<i4", "uint": "<u4"}
    vdt = np.dtype([(n, tmap[t]) for n, t in vprops])
    V = np.frombuffer(b, vdt, nv, end)
    off = end + nv * vdt.itemsize
    assert fprops[0][:3] == ["list", "uchar", "int"], fprops
    fdt = np.dtype([("n", "u1"), ("v", "<i4", 3)] + [(p[-1], tmap[p[0]]) for p in fprops[1:]])
    Fr = np.frombuffer(b, fdt, nf, off)
    assert (Fr["n"] == 3).all()
    X = np.stack([V["x"], V["y"], V["z"]], 1).astype(np.float64)
    return X, Fr["v"].astype(np.int64), Fr["objectId"].astype(np.int64), Fr["partId"].astype(np.int64)


class MScan:
    def __init__(self, sid: str, meta_dir: Path, mesh: bool = True, cams: bool = True):
        self.sid = sid
        self.ann = json.load(open(meta_dir / f"{sid}.annotations.json"))
        self.align = json.load(open(meta_dir / f"{sid}.align.json"))
        self.meta = json.load(open(meta_dir / f"{sid}.json"))
        r = self.align.get("reference_scan_alignment")
        self.to_ref = np.eye(4) if r is None else np.array(r["transformation"]).reshape(4, 4, order="F")
        self.ref = sid if r is None else r["target_id"]
        self.C = np.array(self.align["coordinate_transform"]).reshape(4, 4, order="F")
        st = next(s for s in self.meta["streams"] if s["type"] == "color_camera")
        self.res = (st["resolution"][1], st["resolution"][0])      # (w, h)
        self.nframes = st["number_of_frames"]
        f = RZ.RangeFile(f"scans/{sid}.zip", block=1 << 18)
        self.z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16))
        self.rf = f
        if mesh:
            self.V, self.F, self.foid, self.fpid = parse_ply(self.z.read(f"{sid}/{sid}.ply"))
        if cams:
            lines = self.z.read(f"{sid}/{sid}.jsonl").decode().splitlines()
            self.cams = [json.loads(l) for l in lines if l.strip()]

    def c2w(self, i: int, apply_C: bool = True) -> np.ndarray:
        """Camera-to-world, OpenCV axes, in the mesh's and annotations' frame: the inverse of coordinate_transform
        takes the device's world to it (checked: every camera centre of scene_00000_00 then lies inside the mesh's box,
        and none does with the transform itself or none)."""
        T = np.array(self.cams[i]["transform"]).reshape(4, 4, order="F") @ FLIP
        T = T / T[3, 3]
        return np.linalg.inv(self.C) @ T if apply_C else T

    def K(self, i: int) -> np.ndarray:
        return np.array(self.cams[i]["intrinsics"]).reshape(3, 3, order="F")
