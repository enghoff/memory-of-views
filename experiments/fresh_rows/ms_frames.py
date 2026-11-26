"""The audit's frames, sensor checks and blind montages for drawn MultiScan items (docs/fresh-rows-pilot.md).

    python -I ms_frames.py DIR ITEMS.json OUTDIR

ITEMS: a list of {"id", "room", "A", "B", "label", "L", "t", "src"} where src says which scan each panel comes from:
"pair" (L in A; t and the clearest view in B: an audit item) or "same" (all panels from A: a qualification item, with
"label_place" naming the thing whose place panels 2-4 outline; equal to "label" unless it is a swapped control; and
"shift", metres, moving that outline off the thing for an empty-place or floating-outline control).
MS_TMP must name the folder for the temporary copies (for a held-out build, one inside that build's folders).
Per pair of scans the video and the sensor depth are streamed through a temporary file that is deleted at once; only
the montages and a record per item are kept. The record (OUTDIR/records.json) holds the sensor checks and is never shown
to a reader; the montage (OUTDIR/montages/<id>.png) depends on geometry and image quality only, not on the label.
"""
import io
import json
import os
import sys
import tempfile
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lm_stage1a_readable as Q  # noqa: E402  (sharpness: the whole frame's variance of the Laplacian; SHARP_FRAC 0.5)
import ms_rows as R  # noqa: E402
import remote_zip as RZ  # noqa: E402
import same_scan as SC  # noqa: E402

N_CAND = 6                          # L: the latest sharp one of the last 6 sightings; t: of the 6 class frames nearest the middle

DEPTH_WH = (256, 192)
TOL = (0.05, 0.05)                  # sensor against mesh: max(5 cm, 5%) (3RScan reading's COVER_TOL)
POSE_SHARE, POSE_VALID = 0.8, 1000  # the 3RScan reading's pose check
PANEL = 512
OUTLINE = (255, 214, 0)
SEP_FRAMES = 120                    # the clearest view at least 2 s from t when one exists
N_CLEAR = 4                         # photo 4: the first sharp one of the 4 clearest views
LOCAL_MIN_PX, LOCAL_MIN_SHARE = 50, 0.3   # the sensor's own reading of a place counts only with this much of it valid


class Local:
    """A member fetched whole to a temporary file by parallel range requests (deleted by close())."""

    def __init__(self, G, name):
        # never the system's default temporary folder: a held-out build's copies must stay inside its own folders
        # (Codex's design review, point 8), so MS_TMP is required
        fd, self.path = tempfile.mkstemp(dir=os.environ["MS_TMP"])
        with os.fdopen(fd, "wb") as o:
            RZ.fetch_member(G.s.z, G.s.rf, name, o)

    def close(self):
        os.remove(self.path)


def stream_member(path, chunk=1 << 22):
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            yield b


def zlib_frames(path, frame_bytes, want: set):
    """{frame index: bytes} of the wanted frames of a raw-deflate frame stream (MultiScan's .zlib streams)."""
    d = zlib.decompressobj(-zlib.MAX_WBITS)
    buf, k, out = bytearray(), 0, {}
    last = max(want)
    for b in stream_member(path):
        buf += d.decompress(b)
        while len(buf) >= frame_bytes:
            if k in want:
                out[k] = bytes(buf[:frame_bytes])
            del buf[:frame_bytes]
            k += 1
        if k > last:
            break
    return out, k


def video_frames(tmp, want: set, sharp_every=30):
    """{index: RGB frame} of the wanted frames, the sharpness of every sharp_every-th frame, and the frame count."""
    import cv2
    try:
        cap = cv2.VideoCapture(tmp)
        out, sharp, k = {}, {}, 0
        last = max(want)
        while True:
            ok = cap.grab()
            if not ok:
                break
            if k in want or k % sharp_every == 0:
                ok, im = cap.retrieve()
                im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                if k in want:
                    out[k] = im
                if k % sharp_every == 0:
                    sharp[k] = Q.sharpness(im)
            k += 1
        cap.release()
        return out, sharp, k
    finally:
        pass


def upright_k(T_raw: np.ndarray) -> int:
    """Quarter turns (np.rot90's k) bringing the device world's up (+y, gravity) to the image's top."""
    up = T_raw[:3, :3].T @ np.array([0.0, 1.0, 0.0])
    v, best, bk = np.array([up[0], up[1]]), -np.inf, 0
    for k in range(4):
        if -v[1] > best:
            best, bk = -v[1], k
        v = np.array([v[1], -v[0]])
    return bk


def mask_full(G: R.Geo, scene, X, f, size):
    """The silhouette of a mesh (all of it, hidden parts included) at frame f, at `size` (w, h)."""
    K = np.diag([size[0] / G.s.res[0], size[1] / G.s.res[1], 1.0]) @ G.s.K(f)
    c2w = G.c2w[f]
    uv, z = R.project(X, K, c2w)
    ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < size[0]) & (uv[:, 1] >= 0) & (uv[:, 1] < size[1])
    m = np.zeros((size[1], size[0]), bool)
    zz = np.full((size[1], size[0]), np.inf, np.float32)
    if ok.sum() < 3:
        return m, zz
    old = R.WS
    R.WS = size
    try:
        b = R.bbox(uv, z)                   # every pixel the triangles can cover, edge-crossing ones included
        t, _ = R.cast(scene, R.rays(K, c2w, b))
    finally:
        R.WS = old
    m[b[1]:b[3], b[0]:b[2]] = np.isfinite(t)
    zz[b[1]:b[3], b[0]:b[2]] = t
    return m, zz


def scene_depth(G: R.Geo, f, size):
    K = np.diag([size[0] / G.s.res[0], size[1] / G.s.res[1], 1.0]) @ G.s.K(f)
    old = R.WS
    R.WS = size
    try:
        t, p = R.cast(G.scene, R.rays(K, G.c2w[f]))
    finally:
        R.WS = old
    ids = np.zeros(t.shape, np.int32)
    hit = np.isfinite(t)
    ids[hit] = G.s.foid[p[hit]]
    return t, ids


def clearest(G: R.Geo, scene, X, avoid=None, exclude=None, n=N_CLEAR):
    """Up to n sampled frames of G, best first, for photo 4: the views of the mesh X (half or more in frame, 25 px or
    more) least blocked by nearer surfaces, the largest first among those within 0.05 of the best share, then the rest
    by share; frames within SEP_FRAMES of `avoid` are passed over when another qualifies, and frames `exclude(f)`
    refuses always. The caller takes the first sharp one (a label-independent image rule, Codex's design review,
    point 9)."""
    cand = []
    for f in G.frames:
        if exclude is not None and exclude(f):
            continue
        share, b, zP = G.front(scene, X, f)
        if b is None:
            continue
        P = np.isfinite(zP)
        if P.sum() < R.MIN_PX:
            continue
        zB = G.z[f][b[1]:b[3], b[0]:b[2]][P]
        zp = zP[P]
        free = float((~(np.isfinite(zB) & (zB < zp - R.tolerance(zp)))).mean())
        cand.append((f, free, int(P.sum())))
    if not cand:
        return []
    far = [c for c in cand if avoid is None or abs(c[0] - avoid) >= SEP_FRAMES] or cand
    best = max(c[1] for c in far)
    top = sorted((c for c in far if c[1] >= best - 0.05), key=lambda c: (-c[2], c[0]))
    rest = sorted((c for c in far if c[1] < best - 0.05), key=lambda c: (-c[1], -c[2], c[0]))
    return [c[0] for c in top + rest][:n]


def draw(img, mask, thick=3):
    import cv2
    im = np.ascontiguousarray(img.copy())
    m = cv2.resize(mask.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, cs, -1, OUTLINE, thick)
    return im


def panel(img, num, k):
    import cv2
    im = np.ascontiguousarray(np.rot90(img, k))
    h, w = im.shape[:2]
    s = PANEL / max(h, w)
    im = cv2.resize(im, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    cv2.rectangle(im, (0, 0), (40, 34), (0, 0, 0), -1)
    cv2.putText(im, str(num), (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def crop(img, mask):
    """A square around the mask at the frame's full resolution, three times its longer side (at least a fifth of
    the frame's short side), shifted inside the frame."""
    import cv2
    H, W = img.shape[:2]
    m = cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    v, u = np.nonzero(m)
    if len(u) == 0:
        return img, m
    side = int(min(max(3 * max(u.max() - u.min(), v.max() - v.min()), min(W, H) // 5), min(W, H)))
    cx, cy = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
    x0 = int(min(max(cx - side / 2, 0), W - side))
    y0 = int(min(max(cy - side / 2, 0), H - side))
    return img[y0:y0 + side, x0:x0 + side], m[y0:y0 + side, x0:x0 + side]


def grid(ps):
    h = max(p.shape[0] for p in ps)
    out = np.full((2 * h + 8, 2 * PANEL + 8, 3), 255, np.uint8)
    for i, p in enumerate(ps):
        y, x = (i // 2) * (h + 8), (i % 2) * (PANEL + 8)
        out[y:y + p.shape[0], x:x + p.shape[1]] = p
    return out


def sensor_checks(G: R.Geo, f, depth: np.ndarray, conf: np.ndarray, X_scene=None, X=None, mode=None):
    """The pose check (the frame's high-confidence sensor depths within TOL of the mesh) and, for an item's mesh,
    the share of its pixels where the sensor is behind / nearer than its front surface."""
    zr, _ = scene_depth(G, f, DEPTH_WH)
    valid = (conf >= 2) & (depth > 0) & np.isfinite(zr)
    within = np.abs(depth - zr) <= np.maximum(TOL[0], TOL[1] * zr)
    n = int(valid.sum())
    out = {"pose_valid": n, "pose_agree": round(float((within & valid).sum() / max(n, 1)), 3)}
    out["pose_ok"] = bool(n >= POSE_VALID and out["pose_agree"] >= POSE_SHARE)
    if X_scene is not None:
        m, zz = mask_full(G, X_scene, X, f, DEPTH_WH)
        v = m & (conf >= 1) & (depth > 0)
        k = int(v.sum())
        tl = np.maximum(TOL[0], TOL[1] * zz)
        # the place's own reading counts only with enough of it valid (Codex's design review, point 7)
        out.update(place_sil=int(m.sum()), place_px=k,
                   local_ok=bool(k >= LOCAL_MIN_PX and k >= LOCAL_MIN_SHARE * max(int(m.sum()), 1)),
                   behind=round(float((depth > zz + tl)[v].mean()) if k else -1, 3),
                   nearer=round(float((depth < zz - tl)[v].mean()) if k else -1, 3),
                   at=round(float((np.abs(depth - zz) <= tl)[v].mean()) if k else -1, 3))
    return out


def run_pair(D, items, outdir):
    meta = D / "meta"
    A, B = items[0]["A"], items[0]["B"]
    GA = R.Geo(A, meta)
    GB = GA if B == A else R.Geo(B, meta)
    plan = []
    for it in items:
        oa = GA.objs[it["label"]]
        XA, FA = GA.thing(oa["objectId"])
        SA = R.o3d_scene(XA, FA)
        cands = []                              # the last N_CAND sightings, latest first: L is the latest sharp one
        for f in reversed(GA.frames):
            if f <= it["L"] and R.sighted(GA, SA, XA, oa["objectId"], f)[0]:
                cands.append(f)
                if len(cands) >= N_CAND:
                    break
        it["L_cands"] = cands or [it["L"]]
        tc = it.get("t_cands") or [it["t"]]
        mid = tc[len(tc) // 2]
        it["t_cands"] = sorted(tc, key=lambda f: (abs(f - mid), f))[:N_CAND]
        exclude = None
        if it["src"] == "same":
            op = GA.objs[it.get("label_place", it["label"])]
            XP, FP = GA.thing(op["objectId"])
            if it.get("shift"):                 # an outline moved off the thing (q_empty, q_float)
                XP = XP + np.asarray(it["shift"])
            G2 = GA
        else:
            M = np.linalg.inv(GB.s.to_ref) @ GA.s.to_ref
            XP, FP = GA.thing(oa["objectId"], M)
            G2 = GB
        SP = R.o3d_scene(XP, FP)
        if it.get("shift"):                     # photo 4 keeps to the views its control allows (same_scan.view_ok)
            mode = "float" if it.get("outline_on") == "structure" else "empty"
            exclude = (lambda f, S=SP, X=XP, oid=oa["objectId"], m=mode: not SC.view_ok(GA, S, X, oid, f, m))
        c = clearest(G2, SP, XP, avoid=it["t"], exclude=exclude)
        plan.append((it, XA, SA, XP, SP, G2, c))
    want = defaultdict(set)
    for it, XA, SA, XP, SP, G2, c in plan:
        want[A].update(it["L_cands"])
        want[G2.s.sid].update(it["t_cands"])
        want[G2.s.sid].update(c)
    frames, depth, conf, sharp = {}, {}, {}, {}
    for sid, ws in want.items():
        G = GA if sid == A else GB
        loc = Local(G, f"{sid}/{sid}.mp4")
        try:
            im, sh, nvid = video_frames(loc.path, ws)
        finally:
            loc.close()
        if os.environ.get("MS_NO_DEPTH"):
            dp = {f: np.zeros(DEPTH_WH[0] * DEPTH_WH[1], np.float16).tobytes() for f in ws}
            cf = {f: np.zeros(DEPTH_WH[0] * DEPTH_WH[1], np.uint8).tobytes() for f in ws}
        else:
            loc = Local(G, f"{sid}/{sid}.depth.zlib")
            try:
                dp, nd = zlib_frames(loc.path, DEPTH_WH[0] * DEPTH_WH[1] * 2, ws)
            finally:
                loc.close()
            loc = Local(G, f"{sid}/{sid}.confidence.zlib")
            try:
                cf, nc = zlib_frames(loc.path, DEPTH_WH[0] * DEPTH_WH[1], ws)
            finally:
                loc.close()
        frames[sid] = im
        depth[sid] = {k: np.frombuffer(v, np.float16).reshape(DEPTH_WH[1], DEPTH_WH[0]).astype(np.float32)
                      for k, v in dp.items()}
        conf[sid] = {k: np.frombuffer(v, np.uint8).reshape(DEPTH_WH[1], DEPTH_WH[0]) for k, v in cf.items()}
        sharp[sid] = (sh, float(np.median(list(sh.values()))) if sh else None, nvid, G.s.nframes)
    recs = []
    for it, XA, SA, XP, SP, G2, cs in plan:
        sA, sB = A, G2.s.sid

        def rel(sid, f):
            return Q.sharpness(frames[sid][f]) / sharp[sid][1] if f in frames[sid] and sharp[sid][1] else 0.0
        L = next((f for f in it["L_cands"] if rel(sA, f) >= Q.SHARP_FRAC), None)
        t = next((f for f in it["t_cands"] if rel(sB, f) >= Q.SHARP_FRAC), None)
        c = next((f for f in cs if rel(sB, f) >= Q.SHARP_FRAC), cs[0] if cs else None)
        rec = {"id": it["id"], "clear": c, "L": L, "t": t, "L_geo": it["L"], "t_geo": it["t"]}
        rec["frames_counted"] = {sid: sharp[sid][2:] for sid in {sA, sB}}
        rec["sharp"] = {"L": round(rel(sA, L), 2) if L else None, "t": round(rel(sB, t), 2) if t else None,
                        "clear": round(rel(sB, c), 2) if c is not None else None}
        if L is None or t is None:
            rec["why"] = "no sharp " + ("last sighting" if L is None else "test frame") + " among the candidates"
            recs.append(rec)
            continue
        if L not in frames[sA] or t not in frames[sB]:
            rec["why"] = "frame not decoded"
            recs.append(rec)
            continue
        mL, _ = mask_full(GA, SA, XA, L, (480, 360))
        visL = GA.ids[L] == GA.objs[it["label"]]["objectId"]
        mt, _ = mask_full(G2, SP, XP, t, (480, 360))
        rec["L_check"] = sensor_checks(GA, L, depth[sA][L], conf[sA][L], SA, XA)
        rec["t_check"] = sensor_checks(G2, t, depth[sB][t], conf[sB][t], SP, XP)
        kL = upright_k(GA.s.c2w(L, False))
        kt = upright_k(G2.s.c2w(t, False))
        ps = [panel(draw(frames[sA][L], visL & mL if (visL & mL).any() else mL), 1, kL),
              panel(draw(frames[sB][t], mt), 2, kt)]
        ci, cm = crop(frames[sB][t], mt)
        ps.append(panel(draw(ci, cm), 3, kt))
        if c is not None and c in frames[sB]:
            mc, _ = mask_full(G2, SP, XP, c, (480, 360))
            ps.append(panel(draw(frames[sB][c], mc), 4, upright_k(G2.s.c2w(c, False))))
            rec["c_check"] = sensor_checks(G2, c, depth[sB][c], conf[sB][c], SP, XP)
        import cv2
        (outdir / "montages").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(outdir / "montages" / f"{it['id']}.png"), cv2.cvtColor(grid(ps), cv2.COLOR_RGB2BGR))
        rec["panels"] = len(ps)
        recs.append(rec)
    return recs


if __name__ == "__main__":
    D, items, outdir = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3])
    outdir.mkdir(parents=True, exist_ok=True)
    rp = outdir / "records.json"
    done = json.load(open(rp)) if rp.exists() else []
    seen = {r["id"] for r in done}
    groups = defaultdict(list)
    todo = [it for it in items if it["id"] not in seen]
    first_pair = {}
    for it in todo:
        if it["src"] == "pair":
            first_pair.setdefault(it["A"], it["B"])
    for it in todo:                     # a same-scan item rides with a pair of its scan, so the scan is fetched once
        b = it["B"] if it["src"] == "pair" else first_pair.get(it["A"], it["A"])
        groups[(it["A"], b)].append(it)
    for (a, b), its in sorted(groups.items()):
        for it in its:
            it["B"] = b
        try:
            recs = run_pair(D, its, outdir)
        except Exception as e:  # noqa: BLE001
            recs = [{"id": it["id"], "why": f"failed: {type(e).__name__}: {e}"} for it in its]
        done += recs
        json.dump(done, open(rp, "w"), indent=0)
        print(a, b, len(its), "items", sum("panels" in r for r in recs), "montages", flush=True)
