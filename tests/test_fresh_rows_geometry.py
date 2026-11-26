"""The fresh-rows row builder's geometric rules on hand-built scans (experiments/fresh_rows/ms_rows.py;
docs/fresh-rows-pilot.md; Codex's design review of 21 November 2026, points 1-3).

Each case is a failing case for a fault the review named, built by hand so the answer is known: a smaller thing put
where a removed thing stood, a present thing shifted so that its new place is hidden while its old place shows, and a
mesh crossing the image's edge. A thin thing taken off a table documents the builder's conservative side: it is not
called removed, since the table lies within the tolerance of the thing's old front.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("open3d")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "fresh_rows"))
import ms_rows as R  # noqa: E402

W, H = R.WS
FOCAL = 400.0


def box_mesh(c, half, n=4):
    """A box's surface, each face cut into n x n squares (two triangles each)."""
    c, half = np.asarray(c, float), np.asarray(half, float)
    V, F = [], []
    g = np.linspace(-1, 1, n + 1)
    for ax in range(3):
        for s in (-1, 1):
            o = [a for a in range(3) if a != ax]
            base = len(V)
            for i in g:
                for j in g:
                    p = np.zeros(3)
                    p[ax], p[o[0]], p[o[1]] = s, i, j
                    V.append(c + p * half)
            for i in range(n):
                for j in range(n):
                    a = base + i * (n + 1) + j
                    F += [[a, a + 1, a + n + 1], [a + 1, a + n + 2, a + n + 1]]
    return np.array(V), np.array(F)


def obj(label, oid, c, half, mob="movable"):
    return {"label": label, "objectId": oid, "mobilityType": mob,
            "obb": {"centroid": list(map(float, c)), "normalizedAxes": [1, 0, 0, 0, 1, 0, 0, 0, 1],
                    "axesLengths": [2 * float(h) for h in half]}}


class Scan:
    """A scan built by hand: things as boxes (label, centre, half sizes), one camera, identity alignment."""

    def __init__(self, sid, things, cam_pos, look=(0.0, 1.0, 0.0)):
        Vs, Fs, ids, objs = [], [], [], []
        n0 = 0
        for k, (label, c, half, mob) in enumerate(things, start=1):
            V, F = box_mesh(c, half)
            Vs.append(V)
            Fs.append(F + n0)
            ids.append(np.full(len(F), k))
            n0 += len(V)
            objs.append(obj(label, k, c, half, mob))
        self.V, self.F, self.foid = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(ids)
        self.fpid = np.zeros(len(self.F), np.int64)
        self.ann = {"objects": objs}
        self.cams = [None]
        self.res = (W, H)
        self.to_ref = np.eye(4)
        self.sid, self.ref = sid, "room"
        z = np.asarray(look, float) / np.linalg.norm(look)          # forward
        x = np.cross(z, [0.0, 0.0, 1.0])
        x /= np.linalg.norm(x)
        y = np.cross(z, x)                                         # down
        self.T = np.eye(4)
        self.T[:3, :3] = np.stack([x, y, z], 1)
        self.T[:3, 3] = cam_pos

    def K(self, i):
        return np.array([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1.0]])

    def c2w(self, i, apply_C=True):
        return self.T.copy()


ROOM = [("floor.1", (0, 0, -0.05), (3, 3, 0.05), "arch"), ("wall.1", (0, 2.0, 1.5), (3, 0.05, 1.5), "arch")]


def events(A, B):
    return {e["label"]: e for e in R.pair(R.Geo(A.sid, None, A), R.Geo(B.sid, None, B))}


def test_a_smaller_thing_at_the_old_place_is_not_removed():
    cam = (0.0, -2.0, 0.6)
    A = Scan("a", ROOM + [("box.1", (0, 0, 0.2), (0.2, 0.2, 0.2), "movable")], cam)
    B = Scan("b", ROOM + [("bin.1", (0, 0, 0.1), (0.1, 0.1, 0.1), "movable")], cam)
    e = events(A, B)["box.1"]
    assert e["state"] == "gone" and e["L"] == 0
    assert "removed" not in e["frames"], "a thing standing in the old footprint left the place called empty"
    assert "bin.1" in e["footprint"]


def test_an_empty_old_place_is_removed():
    cam = (0.0, -2.0, 0.6)
    A = Scan("a", ROOM + [("box.1", (0, 0, 0.2), (0.2, 0.2, 0.2), "movable")], cam)
    B = Scan("b", ROOM + [("bin.1", (1.2, 0, 0.1), (0.1, 0.1, 0.1), "movable")], cam)
    e = events(A, B)["box.1"]
    assert e["frames"].get("removed") == [0] and not e["footprint"]


def test_a_shifted_thing_hidden_at_its_new_place_with_its_old_place_showing_is_not_covered():
    cam = (0.0, -2.0, 0.6)
    thing = ("box.1", (0, 0, 0.15), (0.15, 0.15, 0.15), "movable")
    moved = ("box.1", (0.095, 0, 0.15), (0.15, 0.15, 0.15), "movable")
    # a screen in front hiding the shifted box and only part of the old place: from x = -0.04 to 0.4
    screen = ("screen.1", (0.18, -0.45, 0.25), (0.22, 0.01, 0.25), "movable")
    A = Scan("a", ROOM + [thing], cam)
    B = Scan("b", ROOM + [moved, screen], cam)
    e = events(A, B)["box.1"]
    assert e["state"] == "present"
    assert "covered" not in e["frames"], "the remembered place is in view, so the row is not covered"


def test_a_thing_hidden_over_its_old_place_too_is_covered():
    cam = (0.0, -2.0, 0.6)
    thing = ("box.1", (0, 0, 0.15), (0.15, 0.15, 0.15), "movable")
    moved = ("box.1", (0.03, 0, 0.15), (0.15, 0.15, 0.15), "movable")
    screen = ("screen.1", (0.0, -0.45, 0.3), (0.4, 0.01, 0.3), "movable")
    A = Scan("a", ROOM + [thing], cam)
    B = Scan("b", ROOM + [moved, screen], cam)
    e = events(A, B)["box.1"]
    assert e["state"] == "present" and e["frames"].get("covered") == [0]


def test_a_mesh_crossing_the_image_edge_keeps_its_whole_silhouette():
    # a long box running out of the left side of the frame, its vertices few and far apart
    cam = (0.0, -2.0, 0.6)
    A = Scan("a", ROOM + [("bench.1", (-0.9, 0, 0.3), (1.0, 0.2, 0.3), "movable")], cam)
    G = R.Geo("a", None, A)
    X, Fm = G.thing(A.ann["objects"][-1]["objectId"])
    S = R.o3d_scene(X, Fm)
    f = G.frames[0]
    share, b, t = G.front(S, X, f)
    full, _ = R.cast(S, R.rays(G.K[f], G.c2w[f]))
    if b is None:
        pytest.skip("under half the bench in frame: the case needs a share of a half or more")
    assert int(np.isfinite(t).sum()) == int(np.isfinite(full).sum())


def test_a_thin_thing_taken_off_a_table_is_not_called_removed():
    # documented conservative side: a 1 cm book's old front lies within the tolerance of the table beneath it
    cam = (0.0, -1.0, 1.6)
    table = ("table.1", (0, 0, 0.7), (0.5, 0.4, 0.02), "movable")
    book = ("book.1", (0, 0, 0.725), (0.12, 0.16, 0.005), "movable")
    A = Scan("a", ROOM + [table, book], cam, look=(0.0, 1.0, -1.0))
    B = Scan("b", ROOM + [table], cam, look=(0.0, 1.0, -1.0))
    e = events(A, B)["book.1"]
    assert e["state"] == "gone"
    assert "removed" not in e.get("frames", {})
