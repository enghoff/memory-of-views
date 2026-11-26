"""Candidate route 10 rows on MultiScan from geometry alone (annotated meshes, per-frame cameras, alignments):
no video and no sensor depth are read. One JSON per room -> OUT/geo/<room>.json.

    python -I ms_rows.py DIR [room ...]       (DIR holds meta/, ms_census.json)

For each pair of consecutive scans (A, B) of a room and each annotated thing of A (not structure):
  L     the last sampled A frame on which the thing is sighted: half or more of its vertices in the frame, 25 or more
        visible pixels at the working size, and half or more of its silhouette visible.
  state from the annotations: present (same label in B, shift <= 0.10 m and box overlap >= 0.5), gone (label absent
        in B, or shift > 0.10 m with overlap < 0.10), otherwise between (left out). Labels are assumed to name the same
        thing across a room's scans (MultiScan's protocol); the audit tests that assumption.
  footprint (gone things): what of B stands inside the old box (shrunk 2 cm), not there in A; any makes the place
        occupied, whatever the views.
  per sampled B frame t with half or more of the old place's vertices in the frame and 25 or more of its pixels:
        the old place's front surface zP (A's faces carried into B, ray cast), against B's mesh depth zB there:
        behind (zB > zP + tol), at (|zB - zP| <= tol), nearer (zB < zP - tol), hole (no surface); tol = max(2 cm, 2%).
    removed   gone, an empty footprint, behind >= 0.75, hole <= 0.10 (the old place seen through to what lies behind
              it: positive evidence)
    occupied  gone, at + nearer >= 0.5 with at the larger, or seen through but with something in the footprint
              (something else stands there; reported)
    not_free  gone, nearer >= 0.5 (something nearer hides the place; reported)
    covered   present, its own silhouette half or more in frame and 25 px or more, under 5% of it visible, B's surface
              nearer than its own front on 75% or more of its silhouette, and the same of the remembered place itself
              (the old front: B's surface nearer on 75% or more of it, the thing seen on under 5%)
    visible   present, half or more of it visible (reported)
  strict: t before the thing's first sampled qualifying sighting in B (twice a second, half or more of it visible):
        not before every glimpse of it. Route 10's pair reads only L and t and needs no strictness.
Silhouettes are ray cast over every pixel a mesh's triangles can cover, edge-crossing ones included (`bbox`).
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ms_scan as MS  # noqa: E402

WS = (480, 360)
STEP = 30                     # every 30th frame: 2 a second at 60 Hz
MIN_PX = 25
TOL = (0.02, 0.02)
NEAR = 0.05                   # metres: the near plane
SHRINK = 0.02                 # the old box shrunk by this on every side, leaving out the surface it stood on and walls
FOOT_AREA = 0.002             # square metres of one thing's surface inside the old box that occupy the old place
# metres: a pair's walls, and its floors, must meet the later mesh within this (median), or the pair is unused. Set on
# 21 November before any audit footage, from one sound pair (scene_00097: 1.4 and 1.0 cm), one broken (scene_00018:
# walls 53 cm) and one whose fixed things all sat 0.5 m off (scene_00017: walls 3.8 cm), against the rows' own depth
# tolerance of max(2 cm, 2%).
ALIGN_MAX = 0.03


def o3d_scene(X, F):
    import open3d as o3d
    m = o3d.t.geometry.TriangleMesh()
    m.vertex.positions = o3d.core.Tensor(X.astype(np.float32))
    m.triangle.indices = o3d.core.Tensor(F.astype(np.int32))
    s = o3d.t.geometry.RaycastingScene()
    s.add_triangles(m)
    return s


def rays(K, c2w, box=None):
    x0, y0, x1, y1 = box if box is not None else (0, 0, WS[0], WS[1])
    ii, jj = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    dc = np.stack([(ii - K[0, 2]) / K[0, 0], (jj - K[1, 2]) / K[1, 1], np.ones_like(ii)], -1)
    dw = dc @ c2w[:3, :3].T
    return np.concatenate([np.broadcast_to(c2w[:3, 3], dw.shape), dw], -1).astype(np.float32)


def cast(scene, R):
    import open3d as o3d
    a = scene.cast_rays(o3d.core.Tensor(R))
    return a["t_hit"].numpy(), a["primitive_ids"].numpy()


def project(X, K, c2w):
    w2c = np.linalg.inv(c2w)
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = Xc[:, :2] / z[:, None] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, z


def in_frame(uv, z):
    ok = (z > NEAR) & (uv[:, 0] >= 0) & (uv[:, 0] < WS[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < WS[1])
    return float(ok.mean()), ok


def bbox(uv, z):
    """The image rectangle holding every pixel a mesh's triangles can cover: the projections of all its vertices in
    front of the camera, clipped to the frame (a triangle crossing the frame's edge covers in-frame pixels beyond its
    in-frame vertices), or the whole frame when any vertex is at or behind the near plane, where a triangle's
    projection is unbounded (Codex's design review, 21 November 2026, point 3)."""
    if (z <= NEAR).any():
        return (0, 0, WS[0], WS[1])
    u, v = uv[:, 0], uv[:, 1]
    return (int(min(WS[0], max(0, np.floor(u.min())))), int(min(WS[1], max(0, np.floor(v.min())))),
            int(max(0, min(WS[0], np.ceil(u.max()) + 1))), int(max(0, min(WS[1], np.ceil(v.max()) + 1))))


def face_geometry(s):
    """(centroid, area) of every face of a scan's mesh."""
    P = s.V[s.F]
    return P.mean(1), 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)


def in_box(X, o, T, shrink=SHRINK):
    """Which points X lie inside thing o's annotated box carried by T, shrunk by `shrink` on every side."""
    b = o["obb"]
    c = T[:3, :3] @ np.array(b["centroid"]) + T[:3, 3]
    Rb = T[:3, :3] @ np.array(b["normalizedAxes"]).reshape(3, 3, order="F")
    e = np.maximum(np.array(b["axesLengths"]) / 2 - shrink, 0.005)
    return (np.abs((X - c) @ Rb) <= e).all(1)


class Geo:
    def __init__(self, sid, meta, scan=None):
        """One scan's sampled frames ray-cast at the working size. `scan` stands in for MultiScan's own (tests build
        one by hand: V, F, foid, ann, cams, res, to_ref, ref, sid, K(f), c2w(f))."""
        self.s = scan if scan is not None else MS.MScan(sid, meta)
        s = self.s
        self.frames = list(range(0, len(s.cams), STEP))
        sc = np.diag([WS[0] / s.res[0], WS[1] / s.res[1], 1.0])
        self.K = {f: sc @ s.K(f) for f in self.frames}
        self.c2w = {f: s.c2w(f) for f in self.frames}
        self.scene = o3d_scene(s.V, s.F)
        self.z, self.ids = {}, {}
        for f in self.frames:
            t, p = cast(self.scene, rays(self.K[f], self.c2w[f]))
            hit = np.isfinite(t)
            ids = np.zeros(t.shape, np.int16)
            ids[hit] = s.foid[p[hit]]
            self.z[f], self.ids[f] = t.astype(np.float32), ids
        self.objs = {o["label"]: o for o in s.ann["objects"]}
        self.fc, self.fa = face_geometry(s)

    def thing(self, oid, T=None):
        keep = self.s.foid == oid
        F = self.s.F[keep]
        vs, inv = np.unique(F.ravel(), return_inverse=True)
        X = self.s.V[vs]
        if T is not None:
            X = X @ T[:3, :3].T + T[:3, 3]
        return X, inv.reshape(-1, 3)

    def front(self, scene, X, f):
        """(in-frame share, box, front depth over the box) of a thing's own mesh at frame f, or None."""
        uv, z = project(X, self.K[f], self.c2w[f])
        share, ok = in_frame(uv, z)
        if share < 0.5:
            return share, None, None
        b = bbox(uv, z)
        if b[2] <= b[0] or b[3] <= b[1]:
            return share, None, None
        t, _ = cast(scene, rays(self.K[f], self.c2w[f], b))
        return share, b, t


def tolerance(z):
    return np.maximum(TOL[0], TOL[1] * z)


def sighted(G: Geo, scene, X, oid, f):
    share, b, t = G.front(scene, X, f)
    if b is None:
        return False, 0, 0.0
    sil = np.isfinite(t)
    vis = G.ids[f][b[1]:b[3], b[0]:b[2]] == oid
    n_sil = int(sil.sum())
    n_vis = int((vis & sil).sum())
    return (n_vis >= MIN_PX and n_sil > 0 and n_vis / n_sil >= 0.5), n_vis, (n_vis / n_sil if n_sil else 0.0)


def obb_c(o, T):
    c = np.array(o["obb"]["centroid"])
    return T[:3, :3] @ c + T[:3, 3]


def overlap(oa, Ta, ob, Tb, pad=0.02, n=6):
    def box(o, T):
        b = o["obb"]
        return (T[:3, :3] @ np.array(b["centroid"]) + T[:3, 3],
                T[:3, :3] @ np.array(b["normalizedAxes"]).reshape(3, 3, order="F"), np.array(b["axesLengths"]) / 2)
    ca, Ra, ea = box(oa, Ta)
    cb, Rb, eb = box(ob, Tb)
    g = (np.arange(n) + 0.5) / n * 2 - 1
    P = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3) * ea
    L = ((P @ Ra.T + ca) - cb) @ Rb
    return float((np.abs(L) <= eb + pad).all(1).mean())


def footprint(GA: Geo, GB: Geo, o, M) -> dict:
    """What stands in a gone thing's old place in B, seen from no camera (Codex's design review, point 1): {label:
    square metres} of each thing of B (unlabelled surface as "<unlabelled>"; walls, floors and other structure left
    out) with FOOT_AREA or more of its surface inside the thing's box from A carried into B and shrunk by SHRINK, and
    not already there in A -- the thing itself counted whatever. A place with any is not empty, whatever the views."""
    A, B = GA.s, GB.s
    arch = {x["objectId"] for x in B.ann["objects"] if x["mobilityType"] == "arch"}
    labB = {x["objectId"]: x["label"] for x in B.ann["objects"]}
    labA = {x["objectId"]: x["label"] for x in A.ann["objects"]}
    inB, inA = in_box(GB.fc, o, M), in_box(GA.fc, o, np.eye(4))
    before = {}
    for k, a in zip(A.foid[inA], GA.fa[inA]):
        lab = labA.get(int(k), "<unlabelled>")
        before[lab] = before.get(lab, 0.0) + float(a)
    now = {}
    for k, a in zip(B.foid[inB], GB.fa[inB]):
        if int(k) in arch:
            continue
        lab = labB.get(int(k), "<unlabelled>")
        now[lab] = now.get(lab, 0.0) + float(a)
    return {lab: round(a, 4) for lab, a in now.items()
            if a >= FOOT_AREA and (lab == o["label"] or before.get(lab, 0.0) < FOOT_AREA)}


def old_place_hidden(GB: Geo, SP, XP, f, oidB) -> bool:
    """The remembered place itself hidden at B's frame f (Codex's design review, point 2): the old front (A's faces
    carried into B) half or more in frame with MIN_PX or more pixels, B's surface nearer than it on 75% or more of
    them, and the thing itself seen on under 5% of them."""
    share, b, zP = GB.front(SP, XP, f)
    if b is None:
        return False
    P = np.isfinite(zP)
    if P.sum() < MIN_PX:
        return False
    zB = GB.z[f][b[1]:b[3], b[0]:b[2]][P]
    zp = zP[P]
    near = np.isfinite(zB) & (zB < zp - tolerance(zp))
    own = GB.ids[f][b[1]:b[3], b[0]:b[2]][P] == oidB
    return bool(near.mean() >= 0.75 and own.mean() < 0.05)


def pair(GA: Geo, GB: Geo):
    A, B = GA.s, GB.s
    M = np.linalg.inv(B.to_ref) @ A.to_ref          # A's frame -> B's frame
    events = []
    for lab, o in GA.objs.items():
        if o["mobilityType"] == "arch" or lab.startswith("remove"):
            continue
        oid = o["objectId"]
        if (A.foid == oid).sum() < 30:
            continue
        ev = {"label": lab, "mob": o["mobilityType"], "size": round(float(max(o["obb"]["axesLengths"])), 3),
              "thin": round(float(min(o["obb"]["axesLengths"])), 3)}
        ob = GB.objs.get(lab)
        if ob is None:
            ev["state"] = "gone"
            ev["why"] = "absent"
        else:
            d = float(np.linalg.norm(obb_c(o, A.to_ref) - obb_c(ob, B.to_ref)))
            ov = overlap(o, A.to_ref, ob, B.to_ref)
            ev.update(shift=round(d, 3), overlap=round(ov, 3))
            ev["state"] = "present" if (d <= 0.10 and ov >= 0.5) else "gone" if (d > 0.10 and ov < 0.10) else "between"
        XA, FA = GA.thing(oid)
        SA = o3d_scene(XA, FA)
        L, Lpx = None, 0
        for f in reversed(GA.frames):
            ok, nv, _ = sighted(GA, SA, XA, oid, f)
            if ok:
                L, Lpx = f, nv
                break
        ev["L"], ev["L_px"] = L, Lpx
        if L is None or ev["state"] == "between":
            events.append(ev)
            continue
        XP, FP = GA.thing(oid, M)
        SP = o3d_scene(XP, FP)
        if ev["state"] == "gone":
            ev["footprint"] = footprint(GA, GB, o, M)
        oidB = ob["objectId"] if ob is not None else None
        if oidB is not None and (B.foid == oidB).sum() >= 30:
            XB, FB = GB.thing(oidB)
            SB = o3d_scene(XB, FB)
        else:
            XB = SB = None
        first_seen_B = None
        frames = {k: [] for k in ("removed", "occupied", "not_free", "covered", "visible")}
        for f in GB.frames:
            if SB is not None and first_seen_B is None:
                if sighted(GB, SB, XB, oidB, f)[0]:
                    first_seen_B = f
            if ev["state"] == "gone":
                share, b, zP = GB.front(SP, XP, f)
                if b is None:
                    continue
                P = np.isfinite(zP)
                if P.sum() < MIN_PX:
                    continue
                zB = GB.z[f][b[1]:b[3], b[0]:b[2]][P]
                zp = zP[P]
                tl = tolerance(zp)
                hole = ~np.isfinite(zB)
                behind = np.isfinite(zB) & (zB > zp + tl)
                near = np.isfinite(zB) & (zB < zp - tl)
                at = np.isfinite(zB) & ~behind & ~near
                sh = {k: float(v.mean()) for k, v in (("behind", behind), ("near", near), ("at", at), ("hole", hole))}
                if sh["behind"] >= 0.75 and sh["hole"] <= 0.10:
                    frames["occupied" if ev["footprint"] else "removed"].append(f)
                elif sh["near"] >= 0.5:
                    frames["not_free"].append(f)
                elif sh["at"] + sh["near"] >= 0.5:
                    frames["occupied"].append(f)
            elif SB is not None:
                share, b, zT = GB.front(SB, XB, f)
                if b is None:
                    continue
                S = np.isfinite(zT)
                if S.sum() < MIN_PX:
                    continue
                ids = GB.ids[f][b[1]:b[3], b[0]:b[2]][S]
                vis = float((ids == oidB).mean())
                if vis >= 0.5:
                    frames["visible"].append(f)
                elif vis < 0.05:
                    zB = GB.z[f][b[1]:b[3], b[0]:b[2]][S]
                    zt = zT[S]
                    near = np.isfinite(zB) & (zB < zt - tolerance(zt))
                    if near.mean() >= 0.75 and old_place_hidden(GB, SP, XP, f, oidB):
                        frames["covered"].append(f)
        ev["first_seen_B"] = first_seen_B
        ev["frames"] = {k: v for k, v in frames.items() if v}
        ev["strict"] = {k: sum(1 for f in v if first_seen_B is None or f < first_seen_B) for k, v in frames.items() if v}
        events.append(ev)
    return events


def alignment(GA: Geo, GB: Geo) -> dict:
    """How well A's structure, carried into B by the alignments, meets B's mesh, judged on surfaces chosen without
    looking at any shift (Codex's design review, point 10): the median distance in metres from A's wall faces, and
    apart from them its floor and ceiling faces (up to 20,000 each, evenly chosen), to B's surface. A pair is used
    only if both are ALIGN_MAX or less; one whose alignment failed would misplace every old place it carries."""
    import open3d as o3d
    A, B = GA.s, GB.s
    M = np.linalg.inv(B.to_ref) @ A.to_ref
    arch = [x["objectId"] for x in A.ann["objects"] if x["mobilityType"] == "arch"]
    sel = np.isin(A.foid, arch)
    P = A.V[A.F[sel]]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    up = np.linalg.inv(A.C)[:3, :3] @ np.array([0.0, 1.0, 0.0])
    up /= np.linalg.norm(up)
    out = {}
    for name, m in (("walls", np.abs(n @ up) < 0.3), ("floors", np.abs(n @ up) > 0.9)):
        X = GA.fc[sel][m]
        if len(X) == 0:
            out[name] = None
            continue
        X = X[np.linspace(0, len(X) - 1, min(20000, len(X))).astype(int)] @ M[:3, :3].T + M[:3, 3]
        d = GB.scene.compute_distance(o3d.core.Tensor(X.astype(np.float32))).numpy()
        out[name] = round(float(np.median(d)), 4)
    out["ok"] = all(out[k] is not None and out[k] <= ALIGN_MAX for k in ("walls", "floors"))
    return out


def room(args):
    rid, scans, meta, out = args
    dst = out / f"{rid}.json"
    if dst.exists():
        return rid, "done"
    t0 = time.time()
    res = {"room": rid, "pairs": []}
    try:
        prev = None
        for k in range(len(scans) - 1):
            GA = prev if prev is not None else Geo(scans[k], meta)
            GB = Geo(scans[k + 1], meta)
            if GA.s.ref != GB.s.ref:
                res["pairs"].append({"A": scans[k], "B": scans[k + 1], "skip": "different reference"})
            else:
                res["pairs"].append({"A": scans[k], "B": scans[k + 1], "nA": len(GA.frames), "nB": len(GB.frames),
                                     "align": alignment(GA, GB), "events": pair(GA, GB)})
            prev = GB
        res["seconds"] = round(time.time() - t0, 1)
        dst.write_text(json.dumps(res))
        return rid, res["seconds"]
    except Exception as e:  # noqa: BLE001
        return rid, f"failed: {type(e).__name__}: {e}"


if __name__ == "__main__":
    D = Path(sys.argv[1])
    meta, out = D / "meta", D / "geo"
    out.mkdir(exist_ok=True)
    scans = sorted(p.name.split(".")[0] for p in meta.glob("*.annotations.json"))
    rooms = {}
    for s in scans:
        rooms.setdefault(s[:11], []).append(s)
    todo = [(r, ss, meta, out) for r, ss in sorted(rooms.items()) if len(ss) >= 2]
    if len(sys.argv) > 2:
        todo = [t for t in todo if t[0] in sys.argv[2:]]
    workers = int(__import__("os").environ.get("MS_WORKERS", "4"))
    with ProcessPoolExecutor(workers) as ex:
        for rid, r in ex.map(room, todo):
            print(rid, r, flush=True)
