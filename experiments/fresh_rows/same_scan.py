"""Known-answer candidates inside one scan (no change possible): for each development pair's first scan A, the
pair rule run with A against itself -> DIR/audit/same_scan.json {seen, swap, blocked, empty, float}.

    python -I same_scan.py DIR ROOMS.txt [OUT.json]

seen     the thing seen again later in the scan (THERE / THING_VISIBLE)
swap     panels 2-4 outline a different thing of another class at its own place (NOT_THERE / OTHER_THING)
blocked  the thing at a frame where nearer surfaces hide it (THERE / BLOCKED)
empty    panels 2-4 outline the thing's shape moved 1-2 m across the floor onto open floor: nothing of the mesh inside
         the moved box, the floor beneath it at the box's own bottom, the place seen through at t and the thing itself
         out of view (NOT_THERE / OPEN_EMPTY) -- the removed rows' decisive answer (Codex's design review, point 4)
float    panels 2-4 outline the thing's shape lifted 0.7 m into the air, nothing beneath it for 0.4 m or more: a
         misplaced outline, whose right answer is CANNOT_TELL (Codex's design review, point 4)
The empty and floating controls' answers come from the same geometry as the labels, so each is looked at by eye
before use, as the blocked ones are.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import ms_rows as R  # noqa: E402

GAP = 240          # a test frame at least 4 s from L
SALT = "fresh-rows-same-scan-2026-11-21"
PER_SCAN = 2       # empty and floating controls sought per scan, each


def up_axis(s) -> np.ndarray:
    """The room's up in the mesh's frame: ARKit's world y (against gravity) carried by the inverse of
    coordinate_transform, as the cameras are."""
    u = np.linalg.inv(s.C)[:3, :3] @ np.array([0.0, 1.0, 0.0])
    return u / np.linalg.norm(u)


def shifts(up, kind):
    h1 = np.cross(up, [1.0, 0.0, 0.0])
    if np.linalg.norm(h1) < 0.1:
        h1 = np.cross(up, [0.0, 1.0, 0.0])
    h1 /= np.linalg.norm(h1)
    h2 = np.cross(up, h1)
    ang = np.arange(8) * np.pi / 4
    if kind == "empty":
        return [d * (np.cos(a) * h1 + np.sin(a) * h2) for d in (1.0, 1.5, 2.0) for a in ang]
    return [0.7 * up] + [0.7 * up + 0.5 * (np.cos(a) * h1 + np.sin(a) * h2) for a in ang]


def view_ok(G: R.Geo, SS, XS, oid, f, kind) -> bool:
    """Frame f shows a moved outline as its control needs: the thing itself out of view (under MIN_PX pixels), the
    outline half or more in frame with MIN_PX or more pixels, seen through (75% or more of it behind, 10% or less
    holes), and for a floating outline only structure (walls, floor, ceiling) behind 95% or more of it, so that it
    plainly hangs in the air. ms_frames.py applies the same to photo 4 (`outline_on`)."""
    if int((G.ids[f] == oid).sum()) >= R.MIN_PX:
        return False
    share, bb, zP = G.front(SS, XS, f)
    if bb is None:
        return False
    P = np.isfinite(zP)
    if P.sum() < R.MIN_PX:
        return False
    zB = G.z[f][bb[1]:bb[3], bb[0]:bb[2]][P]
    zp = zP[P]
    behind = np.isfinite(zB) & (zB > zp + R.tolerance(zp))
    if behind.mean() < 0.75 or (~np.isfinite(zB)).mean() > 0.10:
        return False
    if kind == "float":
        arch = np.array(sorted(x["objectId"] for x in G.s.ann["objects"] if x["mobilityType"] == "arch"))
        ids = G.ids[f][bb[1]:bb[3], bb[0]:bb[2]][P]
        return bool(np.isin(ids, arch).mean() >= 0.95)
    return True


def moved(G: R.Geo, o, up, kind, L):
    """(shift, test frames) of the first shift of thing o that makes a valid control of `kind`, or None."""
    labels = {x["objectId"]: x["label"] for x in G.s.ann["objects"]}
    b = o["obb"]
    c = np.array(b["centroid"])
    Rb = np.array(b["normalizedAxes"]).reshape(3, 3, order="F")
    bottom = c - up * float(np.abs(Rb.T @ up) @ (np.array(b["axesLengths"]) / 2))
    oid = o["objectId"]
    X, F = G.thing(oid)
    for s in shifts(up, kind):
        T = np.eye(4)
        T[:3, 3] = s
        inside = R.in_box(G.fc, o, T)
        if G.fa[inside].sum() >= R.FOOT_AREA:              # something (structure included) stands there
            continue
        start = bottom + s + (0.3 * up if kind == "empty" else 0.0)
        hit, prim = R.cast(G.scene, np.concatenate([start, -up])[None].astype(np.float32))
        d = float(hit[0])
        if kind == "empty":
            if not (np.isfinite(d) and abs(d - 0.3) <= 0.04
                    and labels.get(int(G.s.foid[prim[0]]), "").startswith("floor")):
                continue
        elif np.isfinite(d) and d < 0.4:
            continue
        XS = X + s
        SS = R.o3d_scene(XS, F)
        ts = [f for f in G.frames if abs(f - L) >= GAP and view_ok(G, SS, XS, oid, f, kind)]
        if ts:
            return [round(float(v), 4) for v in s], ts
    return None


def main():
    D = Path(sys.argv[1])
    rooms = sorted(set(Path(sys.argv[2]).read_text().split()))
    seen, swap, blocked, empty, floating = [], [], [], [], []
    for r in rooms:
        g = json.load(open(D / "geo" / f"{r}.json"))
        A = g["pairs"][0]["A"]
        GA = R.Geo(A, D / "meta")
        evs = [e for e in R.pair(GA, GA) if e.get("L") is not None and e["state"] == "present"]
        for e in evs:
            base = dict(room=r, A=A, B=A, label=e["label"], L=e["L"])
            vis = [f for f in e.get("frames", {}).get("visible", []) if abs(f - e["L"]) >= GAP]
            if vis:
                seen.append(dict(base, t=vis[len(vis) // 2], t_cands=vis))
            cov = e.get("frames", {}).get("covered", [])
            if cov:
                blocked.append(dict(base, t=cov[len(cov) // 2], t_cands=cov))
            for y in evs:
                if y["label"].rsplit(".", 1)[0] == e["label"].rsplit(".", 1)[0]:
                    continue
                if not (0.5 <= y["size"] / max(e["size"], 1e-3) <= 2.0):
                    continue
                vy = [f for f in y.get("frames", {}).get("visible", []) if abs(f - e["L"]) >= GAP]
                if vy:
                    swap.append(dict(base, place=y["label"], t=vy[len(vy) // 2], t_cands=vy))
        up = up_axis(GA.s)
        movable = sorted((e for e in evs if e["mob"] == "movable" and 0.15 <= e["size"] <= 1.5),
                         key=lambda e: hashlib.sha256(f"{SALT}|{A}|{e['label']}".encode()).hexdigest())
        for kind, out in (("empty", empty), ("float", floating)):
            k = 0
            for e in movable:
                if k >= PER_SCAN:
                    break
                got = moved(GA, GA.objs[e["label"]], up, kind, e["L"])
                if got:
                    s, ts = got
                    out.append(dict(room=r, A=A, B=A, label=e["label"], L=e["L"], shift=s, t=ts[len(ts) // 2],
                                    t_cands=ts, outline_on="structure" if kind == "float" else "open"))
                    k += 1
        print(r, len(seen), len(swap), len(blocked), len(empty), len(floating), flush=True)
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else D / "audit" / "same_scan.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"seen": seen, "swap": swap, "blocked": blocked, "empty": empty, "float": floating},
              open(out, "w"), indent=0)


if __name__ == "__main__":
    main()
