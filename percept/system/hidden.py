"""The hidden-thing state (phase C, step C-5; docs/hidden-state.md): where
each thing that cannot be seen is, whether it is hidden or gone, what
carries it, and which it is when it comes back.

This module is the sole authority for a track's visibility, its place while
unseen and its carrier; the loop (percept/system/loop.py) switches P4's
rules off and asks it.

**The predicted extent E** (the design's rule 1). At each sighting whose
mask is *whole* -- its area at least `whole` of the median of the track's
last `whole_n` seen areas -- the track stores the view: the pixels of the
mask's outer contours (every part's), evenly subsampled to at most half of
`points`, and its pixels on a regular grid (the least stride leaving at
most half; finer for a thin mask), at most half -- the contour sets the
hull of a clean mask, the grid keeps one whose rim spilled onto what lies
behind -- each lifted with that frame's
metric depth and pose to a world point and kept only within `spill` radii
of the detection's place, stored as offsets from that place (`View`). At a
tick, for a hypothesis with place p, the points are p plus the offsets
(the thing taken not to turn while unseen), carried into the tick's camera;
those nearer than `near` in front of the eye are dropped; with fewer than 3
left, or a hull under a pixel's area, E is undefined (None). E is the
convex hull of the rest, projected (`Extent`: its polygon in continuous
image coordinates, where pixel (row v, column u) has its centre at
(u + 0.5, v + 0.5), its continuous area, and `front`, the share of the
stored points in front of the eye).

*The uncovered share* u = front * (pixels of E in the image, by pixel
centre, not under the cover) / max(E's continuous area, its pixels in the
image): what lies beyond the image's edge, or behind the eye, counts as
covered -- out of view -- as C-3's truth takes the share out of view from
the continuous area and the in-image pixels.

*The disc* (`disc_extent`), the matched alternative: the circle of the
projected radius f r / z about the projected place, as a 64-gon.

**The state** (`HiddenState`; the design's rules 2-5). Per heavy tick the
loop calls `predict(t)` before its prompts -- each unseen thing's live
hypotheses carried to t, which it prompts, costs its claims against, and
updates from -- and `update(...)` after tracks3d's commit, with every live
track's filter state, the sightings of this tick (mask, look, and what
lifting the mask needs), and the camera when the tick is *judged* (it has
a pose and a scale). On a sighting a thing is seen and its hypotheses,
candidates and occluder are cleared. A thing unseen for the first time at
k0 gets its own-motion hypothesis H0 (held at the place of its last whole
sighting, or coasting from it at its velocity over its last four whole
sightings until at most `coast_s` after it vanished, when that speed is at
least `coast_speed` and at least `coast_z` times its own sd from the two
sightings' place sd; repairs after the freeze, before anything was read:
a partial mask's place lies toward its visible side, and the depth's noise
at a few metres gives a still thing a speed above `coast_speed`), its contact candidates (other live
tracks with a stored surface point within r + d of its place: its radius
and its place's sd) -- each a *supporter* when lower than it by more than
r/2 along `up`, an *encloser* otherwise -- and its occluder (the seen
track whose mask covers the largest share, at least `cover_min`, of its E).
On every later tick, causally: an encloser risen more than r above its
lowest height since k0 leaves the candidates (and, as the carrier,
releases the thing: the carried hypothesis becomes its own-motion one,
held where it is); a candidate whose displacement since k0 (along the
floor for an encloser) exceeds r becomes the carrier when there is none
(the larger cover share at k0, then the lower id), the carried hypothesis
H1 starting at H0's place at k0 plus that displacement; a carrier that
ends releases the thing; a candidate that has carried, been released or
risen is never a candidate again. On a judged tick each live hypothesis is
judged: u at least `u` on `refute_ticks` judged ticks running refutes it
(a covered judged tick resets the run; a change of carrier resets H1's);
with none left the thing is **gone**, else **hidden**. A gone thing is
ended after `gone_keep_s`. The published place is H1's while H1 is live,
else H0's; a hidden carrier moves by its own published place (a cycle
holds). `ended` lists the tracks the loop must end.

*Arms* (docs/hidden-state.md, "The arms"): `extent` hull or disc;
`carrier` on or off; `own` gated (the design), held (no prediction) or cv
(constant velocity, no gate or limit); `refute_ticks` 2 or 1.

*Identity* (rule 5): `gallery_of(tid)` the looks kept for long gaps (the
loop hands them to tracks3d); `gate_var(t)` the variance widening the
place gate of tracks unseen for more than `widen_after_s`; `occluder(tid)`
the track whose masks the thing may not take until its return.

Numpy and OpenCV only. Times are seconds; places metres in the world.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Settings:
    """The state's constants (docs/hidden-state.md, "Its constants, and
    where each comes from"); every one declared, one fitted (the look
    width, which lives in tracks3d)."""
    whole: float = 0.7              # a whole view: this share of the median of the last `whole_n` seen areas
    whole_n: int = 20
    points: int = 400               # an extent's stored points, at most
    spill: float = 2.0              # a stored point lies within this many radii of the detection's place
    near: float = 0.1               # metres in front of the eye: nearer points are dropped
    u: float = 0.25                 # uncovered at this share of E
    refute_ticks: int = 2           # a hypothesis uncovered this many judged ticks running is refuted
    coast_speed: float = 0.15       # m/s over the last four sightings: moving when it vanished
    coast_z: float = 2.0            #   and at least this many of that speed's own sd (repair after the freeze)
    coast_s: float = 1.0            # coasting at most this long, then held
    gone_keep_s: float = 5.0        # a gone track ended after this long gone
    gallery: int = 16               # looks kept for long gaps
    gallery_s: float = 1.0          #   one at least this long after the last
    widen_after_s: float = 1.0      # the place gate widened for a track unseen this long
    widen_mps: float = 1.5          #   by its radius plus this speed times the time unseen, as an sd
    long_gap: bool = True           # the gallery, the widened gate and the exclusion (R4's (b) switches all off)
    cover_min: float = 0.1          # an occluder covers at least this share of E at the disappearance
    up: tuple | None = None         # the world's up (unit), when it is known; None: every candidate a supporter
    extent: str = "hull"            # the arms: hull or disc
    carrier: bool = True            #   the carried hypothesis on or off
    own: str = "gated"              #   gated, held or cv
    gone: str = "cover"             # the basis of "gone": E uncovered by the tick's masks (as frozen), or "depth":
                                    #   E's pixels whose depth lies clearly beyond the place (a study after the freeze)
    absent_sd: float = 0.05         #   depth: the place's depth sd, this share of it (the loop's depth_sd_rel)
    absent_z: float = 2.0           #   depth: a pixel is free space beyond the place's depth + radius + this many sd


@dataclass
class View:
    """A whole view's lifted contour: offsets (n, 3) from the detection's
    place, the detection's radius and its place's standard deviation."""
    offsets: np.ndarray
    radius: float
    sd: float


@dataclass
class Extent:
    """E at a tick: its polygon (m, 2) in continuous image coordinates (a
    convex polygon, in order), its continuous area in pixels, and the share
    of its points in front of the eye."""
    poly: np.ndarray
    area: float
    front: float


# -- the extent ------------------------------------------------------------------------------------------------

def contour_pixels(mask: np.ndarray) -> np.ndarray:
    """The (row, column) of every pixel on the mask's outer contours."""
    import cv2
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.zeros((0, 2), int)
    xy = np.concatenate([c.reshape(-1, 2) for c in cs])
    return xy[:, ::-1]


def view_from_mask(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, c2w: np.ndarray, place: np.ndarray,
                   radius: float, sd: float, s: Settings = Settings()) -> View | None:
    """A whole view stored (module docstring); None with fewer than 3 points
    kept."""
    m = mask & (depth > 0)
    half = s.points // 2
    edge = contour_pixels(m)
    if len(edge) > half:
        edge = edge[np.linspace(0, len(edge) - 1, half).round().astype(int)]
    n = int(m.sum())
    step = max(1, int(np.ceil(np.sqrt(n / max(half, 1)))))
    while step > 1 and int(m[::step, ::step].sum()) < min(half, n) // 4:   # a thin mask: a finer grid
        step -= 1
    gv, gu = np.nonzero(m[::step, ::step])
    grid = np.stack([gv * step, gu * step], 1)
    if len(grid) > half:
        grid = grid[np.linspace(0, len(grid) - 1, half).round().astype(int)]
    vu = np.concatenate([edge, grid]) if len(grid) else edge
    if len(vu) < 3:
        return None
    v, u = vu[:, 0], vu[:, 1]
    d = depth[v, u]
    Xc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d], 1)
    X = Xc @ np.asarray(c2w, float)[:3, :3].T + np.asarray(c2w, float)[:3, 3]
    off = X - np.asarray(place, float)
    keep = np.linalg.norm(off, axis=1) <= s.spill * float(radius)
    if keep.sum() < 3:
        return None
    return View(offsets=off[keep], radius=float(radius), sd=float(sd))


def _to_camera(K: np.ndarray, w2c: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Xc = X @ np.asarray(w2c, float)[:3, :3].T + np.asarray(w2c, float)[:3, 3]
    z = Xc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return np.stack([K[0, 0] * Xc[:, 0] / zs + K[0, 2], K[1, 1] * Xc[:, 1] / zs + K[1, 2]], 1), z


def _poly(uv: np.ndarray, front: float) -> Extent | None:
    import cv2
    hull = cv2.convexHull(uv.astype(np.float64).astype(np.float32)).reshape(-1, 2).astype(float)
    if len(hull) < 3:
        return None
    x, y = hull[:, 0], hull[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area < 1.0:
        return None
    return Extent(poly=hull, area=area, front=float(front))


def hull_extent(view: View, place: np.ndarray, K: np.ndarray, w2c: np.ndarray, near: float = 0.1) -> Extent | None:
    """E for a hypothesis at `place` seen through `w2c` (module docstring)."""
    X = np.asarray(place, float) + view.offsets
    uv, z = _to_camera(K, w2c, X)
    ok = z >= near
    if ok.sum() < 3:
        return None
    return _poly(uv[ok], ok.mean())


def disc_extent(place: np.ndarray, radius: float, K: np.ndarray, w2c: np.ndarray, near: float = 0.1,
                sides: int = 64) -> Extent | None:
    """The disc: the projected radius about the projected place, a 64-gon."""
    uv, z = _to_camera(K, w2c, np.asarray(place, float)[None])
    z = float(z[0])
    if z < near:
        return None
    rho = K[0, 0] * float(radius) / z
    a = np.arange(sides) * 2 * np.pi / sides
    return _poly(uv[0] + rho * np.stack([np.cos(a), np.sin(a)], 1), 1.0)


def raster(ext: Extent, size: tuple[int, int]) -> np.ndarray:
    """E's pixels in the image (H, W) bool: those whose centre lies in the
    polygon (its boundary included)."""
    W, H = int(size[0]), int(size[1])
    out = np.zeros((H, W), bool)
    P = ext.poly
    lo = np.floor(P.min(0) - 0.5).astype(int)
    hi = np.ceil(P.max(0) - 0.5).astype(int)
    u0, v0 = max(lo[0], 0), max(lo[1], 0)
    u1, v1 = min(hi[0], W - 1), min(hi[1], H - 1)
    if u1 < u0 or v1 < v0:
        return out
    v, u = np.mgrid[v0:v1 + 1, u0:u1 + 1]
    x, y = u + 0.5, v + 0.5
    a, b = P, np.roll(P, -1, 0)
    sign = np.sign(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]))
    inside = np.ones(x.shape, bool)
    for (ax, ay), (bx, by) in zip(a, b):
        cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        inside &= sign * cross >= -1e-9
    out[v0:v1 + 1, u0:u1 + 1] = inside
    return out


def uncovered(ext: Extent, size: tuple[int, int], cover: np.ndarray) -> float:
    """The uncovered share u of E under `cover` (H, W) bool (module
    docstring)."""
    E = raster(ext, size)
    n_img = int(E.sum())
    if not n_img:
        return 0.0
    return float(ext.front * (E & ~cover).sum() / max(ext.area, n_img))


def absent(ext: Extent, cam, depth: np.ndarray, place: np.ndarray, radius: float, sd_rel: float = 0.05,
           z_sd: float = 2.0) -> tuple[float, np.ndarray]:
    """The depth basis's u: the share of E showing free space where the
    thing would stand -- its pixels whose depth exceeds the place's depth
    by the radius and `z_sd` sd (the sd `sd_rel` of the place's depth) --
    normalised as `uncovered` is (E beyond the image or behind the eye, and
    a pixel without a depth, never free). Nearer depth (an occluder, tracked
    or not) and depth at the thing's own surface (the thing itself, seen
    but unclaimed) are not evidence of absence. Returns (u, the free
    pixels)."""
    K, w2c, size = cam
    E = raster(ext, size)
    n_img = int(E.sum())
    if not n_img:
        return 0.0, E
    z = float(_to_camera(K, w2c, np.asarray(place, float)[None])[1][0])
    D = np.asarray(depth, float)
    free = E & (np.where(np.isfinite(D), D, -np.inf) > z + float(radius) + z_sd * sd_rel * z)
    return float(ext.front * free.sum() / max(ext.area, n_img)), free


def covered_share(ext: Extent, size: tuple[int, int], mask: np.ndarray) -> float:
    """The share of E's pixels in the image that `mask` covers (0 with none)."""
    E = raster(ext, size)
    n = int(E.sum())
    return float((E & mask).sum() / n) if n else 0.0


# -- the state ----------------------------------------------------------------------------------------------------

@dataclass
class TrackNow:
    """What the state reads of a live track at a tick (from tracks3d): its
    filter's place, covariance and velocity (m/s), radius, its last
    detection's place sd, and its last sightings [(t, place)]."""
    place: np.ndarray
    cov: np.ndarray
    vel: np.ndarray
    radius: float
    sd: float
    recent: list


@dataclass
class Sighting:
    """A track's sighting this tick: its accepted mask and look, the
    detection's place, radius and sd, and the depth and pose its view is
    lifted with (None: no view stored)."""
    mask: np.ndarray
    look: np.ndarray
    place: np.ndarray
    radius: float
    sd: float
    depth: np.ndarray | None = None
    c2w: np.ndarray | None = None


@dataclass
class Hyp:
    """A hypothesis of where an unseen thing is: `own` (held, or coasting at
    `vel` from `t0` until `coast_until`) or `carried` (its carrier, the
    anchor it was at when the thing vanished)."""
    kind: str
    place: np.ndarray
    cov: np.ndarray
    vel: np.ndarray
    t0: float
    coast_until: float
    carrier: int | None = None
    run: int = 0


@dataclass
class Cand:
    """A contact candidate fixed at the disappearance."""
    supports: bool
    cover: float
    place0: np.ndarray
    low: float
    out: bool = False
    dist: float = 0.0                   # its stored points' least distance from the anchor at the disappearance


@dataclass
class Thing:
    """The state's record of one track."""
    seen_t: float
    last_place: np.ndarray
    last_cov: np.ndarray
    last_vel: np.ndarray
    view: View | None = None
    whole: list = None                  # the last four whole sightings, (t, the detection's place)
    areas: list = None
    gallery: list = None
    gallery_t: float = -np.inf
    state: str = "seen"
    hyps: list = None
    cands: dict = None
    anchor: np.ndarray | None = None
    cov0: np.ndarray | None = None
    occluder: int | None = None
    carrier: int | None = None
    gone_t: float | None = None
    pub: np.ndarray | None = None       # the last published place while unseen

    def __post_init__(self):
        self.areas = [] if self.areas is None else self.areas
        self.whole = [] if self.whole is None else self.whole
        self.gallery = [] if self.gallery is None else self.gallery
        self.hyps = [] if self.hyps is None else self.hyps
        self.cands = {} if self.cands is None else self.cands


COUNTS = ("judged", "unjudged", "undefined", "first_unseen", "candidates", "occluders", "carriers", "released",
          "refuted_own", "refuted_carried", "gone", "returned", "ended", "cycles")


class HiddenState:
    """The hidden-thing state (module docstring). `on_judge`, when set, is
    called with each judged hypothesis: (t, tid, kind, place, the hull's
    Extent or None, the disc's, the u used)."""

    def __init__(self, s: Settings = Settings()):
        if s.gone not in ("cover", "depth"):
            raise ValueError(f"gone: 'cover' or 'depth', not {s.gone!r}")
        self.s = s
        self.things: dict[int, Thing] = {}
        self.counts = {k: 0 for k in COUNTS}
        self.up = None if s.up is None else np.asarray(s.up, float) / np.linalg.norm(s.up)
        self.on_judge = None
        self.cover = None
        self.depth = None                 # this judged tick's depth (H, W), the depth basis's evidence
        self.free = None                  # the depth basis: the free pixels of the hypothesis judged last
        self._before = None               # inside `update`: the things as they stood when its updates began

    # -- reading
    def visibility(self, tid: int) -> str:
        th = self.things.get(tid)
        return "seen" if th is None else th.state

    def moves_with(self, tid: int) -> int | None:
        th = self.things.get(tid)
        return None if th is None or th.state == "seen" else th.carrier

    def occluder(self, tid: int) -> int | None:
        th = self.things.get(tid)
        return None if th is None or th.state == "seen" or not self.s.long_gap else th.occluder

    def gallery_of(self, tid: int) -> list:
        th = self.things.get(tid)
        return [] if th is None or not self.s.long_gap else th.gallery

    def since_seen(self, tid: int, t: float) -> float:
        th = self.things.get(tid)
        return 0.0 if th is None else max(t - th.seen_t, 0.0)

    def gate_var(self, t: float, now: dict) -> dict:
        """Track id -> variance added on each axis to its place gate, for
        tracks unseen longer than `widen_after_s` (rule 5)."""
        s, out = self.s, {}
        if not s.long_gap:
            return out
        for tid, th in self.things.items():
            dt = t - th.seen_t
            if th.state != "seen" and dt > s.widen_after_s and tid in now:
                out[tid] = (now[tid].radius + s.widen_mps * dt) ** 2
        return out

    # -- places
    def _floor(self, d: np.ndarray, supports: bool) -> np.ndarray:
        if supports or self.up is None:
            return d
        return d - (d @ self.up) * self.up

    def _height(self, p: np.ndarray) -> float:
        return 0.0 if self.up is None else float(p @ self.up)

    def _own(self, h: Hyp, t: float) -> tuple[np.ndarray, np.ndarray]:
        dt = max(min(t, h.coast_until) - h.t0, 0.0)
        vel = h.vel if t < h.coast_until else np.zeros(3)
        return h.place + h.vel * dt, vel

    def _place_of(self, tid: int, t: float, now: dict, visiting: frozenset = frozenset(), things: dict | None = None):
        """A live track's place and velocity at t: the filter's if seen,
        else its published hypothesis (chains through carriers; a cycle
        holds the thing at its own-motion place). `things`: the records read
        (the live ones by default); a carrier is read by `_other`."""
        th = (self.things if things is None else things).get(tid)
        if th is None or th.state == "seen":
            tr = now[tid]
            return np.asarray(tr.place, float), np.asarray(tr.vel, float)
        if th.state == "gone" or not th.hyps:
            return th.pub, np.zeros(3)
        for h in th.hyps:
            if h.kind == "carried":
                if h.carrier in visiting or h.carrier not in now:
                    self.counts["cycles"] += h.carrier in visiting
                    break
                cp, cv = self._other(h.carrier, t, now, visiting | {tid})
                c = th.cands[h.carrier]
                return th.anchor + self._floor(cp - c.place0, c.supports), self._floor(cv, c.supports)
        own = [h for h in th.hyps if h.kind == "own"]
        return self._own(own[0], t) if own else (th.pub, np.zeros(3))

    def _other(self, cid: int, t: float, now: dict, visiting: frozenset = frozenset()):
        """Another thing's place and velocity at t, as it stood when this
        tick's updates began (inside `update`; as it is, outside). A repair
        after the freeze (check (ii), permutation; tests/test_hidden_state.py,
        the same-tick test): the tick updated the unseen things one by one in
        id order, each reading the others as the loop had left them, so a
        thing vanishing on the same tick as its candidate read the candidate
        at the tracker's place or at its own hypothesis's by which id was the
        lower -- on calibration scene 33000001 a carrier chosen under one
        labelling and released under the other."""
        return self._place_of(cid, t, now, visiting, self._before)

    def _hyp_place(self, th: Thing, tid: int, h: Hyp, t: float, now: dict):
        if h.kind == "own":
            return self._own(h, t)
        if h.carrier not in now:
            return h.place, np.zeros(3)
        cp, cv = self._other(h.carrier, t, now, frozenset({tid}))
        c = th.cands[h.carrier]
        return th.anchor + self._floor(cp - c.place0, c.supports), self._floor(cv, c.supports)

    def predict(self, t: float, now: dict) -> dict:
        """Each unseen thing's live hypotheses at t, published first:
        {tid: [(kind, place, cov, vel), ...]}; a gone thing's last place."""
        out = {}
        for tid, th in self.things.items():
            if th.state == "seen" or tid not in now:
                continue
            if th.state == "gone":
                out[tid] = [("gone", th.pub, now[tid].cov, np.zeros(3))]
                continue
            out[tid] = []
            for h in sorted(th.hyps, key=lambda h: h.kind != "carried"):
                p, v = self._hyp_place(th, tid, h, t, now)
                out[tid].append((h.kind, p, self._cov(th, h, now), v))
        return out

    def _cov(self, th: Thing, h: Hyp, now: dict) -> np.ndarray:
        if h.kind == "carried" and th.cov0 is not None and h.carrier in now:
            return th.cov0 + np.asarray(now[h.carrier].cov, float)
        return h.cov

    def published(self, tid: int, t: float, now: dict) -> tuple[np.ndarray, np.ndarray]:
        """An unseen thing's published place and velocity at t."""
        return self._place_of(tid, t, now)

    # -- extents
    def _extent(self, th: Thing, radius: float, place: np.ndarray, cam) -> Extent | None:
        K, w2c, _ = cam
        if self.s.extent == "disc" or th.view is None:
            return disc_extent(place, radius, K, w2c, self.s.near)
        return hull_extent(th.view, place, K, w2c, self.s.near)

    # -- the tick
    def update(self, t: float, now: dict, seen: dict, cam=None, depth: np.ndarray | None = None) -> list:
        """One heavy tick, after tracks3d's commit (module docstring).
        `now`: {tid: TrackNow} for every live track; `seen`: {tid:
        Sighting} for this tick's sightings; `cam`: (K, w2c, (W, H)) on a
        judged tick, else None; `depth`: the tick's depth (H, W), the
        evidence of the depth basis (without it a tick is judged on the
        cover). Returns the tracks to end."""
        s = self.s
        self.depth = None if cam is None or depth is None else np.asarray(depth, float)
        for tid in [i for i in self.things if i not in now]:
            del self.things[tid]
        for tid, tr in now.items():
            if tid not in self.things:
                self.things[tid] = Thing(seen_t=t, last_place=np.asarray(tr.place, float),
                                         last_cov=np.asarray(tr.cov, float), last_vel=np.asarray(tr.vel, float))
        self.returned = []
        for tid, sg in seen.items():
            if tid in self.things:
                self._sighting(tid, sg, now[tid], t, cam)
        self.counts["judged" if cam is not None else "unjudged"] += 1
        size = None if cam is None else cam[2]
        cover = None
        self.cover = None                 # this tick's cover, for a reader's diagnostics
        if cam is not None:
            cover = np.zeros((size[1], size[0]), bool)
            for sg in seen.values():
                cover |= sg.mask
            self.cover = cover
        # each thing's update reads the others as they stood here (`_other`): never one another's half-done update,
        # so the outcome does not hang on the order of the ids (check (ii))
        self._before = {tid: replace(th, hyps=[replace(h) for h in th.hyps], cands=dict(th.cands))
                        for tid, th in self.things.items()}
        for tid in sorted(self.things):
            th = self.things[tid]
            if tid in seen or th.state == "gone":
                continue
            if th.state == "seen":
                self._first_unseen(tid, th, t, now, seen, cam)
            self._carry(tid, th, t, now)
            th.pub = self._place_of(tid, t, now)[0]
            if cam is not None:
                self._judge(tid, th, t, now, cover, cam)
            if not th.hyps and th.state == "hidden":
                th.state, th.gone_t = "gone", t
                th.carrier = None
                self.counts["gone"] += 1
            if th.state == "hidden":
                th.pub = self._place_of(tid, t, now)[0]
        self._before = None
        ended = [tid for tid, th in self.things.items()
                 if th.state == "gone" and t - th.gone_t >= s.gone_keep_s - 1e-9]
        for tid in ended:
            del self.things[tid]
            self.counts["ended"] += 1
        return ended

    def _sighting(self, tid: int, sg: Sighting, tr: TrackNow, t: float, cam) -> None:
        s, th = self.s, self.things[tid]
        if th.state != "seen":
            self.returned.append(tid)
            self.counts["returned"] += 1
        th.state, th.seen_t, th.gone_t = "seen", t, None
        th.hyps, th.cands, th.anchor, th.cov0, th.occluder, th.carrier = [], {}, None, None, None, None
        th.last_place, th.last_cov = np.asarray(tr.place, float), np.asarray(tr.cov, float)
        th.last_vel = np.asarray(tr.vel, float)
        area = float(sg.mask.sum())
        th.areas = (th.areas + [area])[-s.whole_n:]
        whole = area >= s.whole * float(np.median(th.areas))
        if whole:
            th.whole = (th.whole + [(t, np.asarray(sg.place, float).copy(), float(sg.sd))])[-4:]
        if whole and cam is not None and sg.depth is not None and sg.c2w is not None:
            v = view_from_mask(sg.mask, sg.depth, cam[0], sg.c2w, sg.place, sg.radius, sg.sd, s)
            if v is not None:
                th.view = v
        if not th.gallery or t - th.gallery_t >= s.gallery_s - 1e-9:
            th.gallery.append(np.asarray(sg.look, float))
            th.gallery_t = t
            if len(th.gallery) > s.gallery:
                del th.gallery[1]

    def _first_unseen(self, tid: int, th: Thing, t: float, now: dict, seen: dict, cam) -> None:
        s, tr = self.s, now[tid]
        self.counts["first_unseen"] += 1
        th.state = "hidden"
        # from the last whole sighting (repair after the freeze): a partial mask's place lies toward its
        # visible side, and E's points are offsets from a whole view's place
        rec = th.whole if th.whole else tr.recent
        t_w, p_w = (th.whole[-1][0], th.whole[-1][1]) if th.whole else (th.seen_t, th.last_place)
        vel, until = np.zeros(3), t_w
        if s.own != "held" and len(rec) >= 2 and rec[-1][0] > rec[0][0]:
            # the same velocity in both arms, so that they differ only in the gate and the limit
            v = (np.asarray(rec[-1][1], float) - np.asarray(rec[0][1], float)) / (rec[-1][0] - rec[0][0])
            # the speed's own sd from the two sightings' place sd (repair after the freeze: 0.15 m/s is below
            # the depth's noise at a few metres, so a still thing coasted on it)
            sd_a, sd_b = (r_[2] if len(r_) > 2 else float(tr.sd) for r_ in (rec[0], rec[-1]))
            sv = float(np.hypot(sd_a, sd_b)) / (rec[-1][0] - rec[0][0])
            if s.own == "cv":
                vel, until = v, np.inf
            elif np.linalg.norm(v) >= max(s.coast_speed, s.coast_z * sv):
                vel, until = v, th.seen_t + s.coast_s
        h0 = Hyp("own", np.asarray(p_w, float).copy(), th.last_cov.copy(), vel, t_w, until)
        th.hyps = [h0]
        th.anchor, _ = self._own(h0, t)
        th.cov0 = h0.cov
        r, d = float(tr.radius), float(tr.sd)
        ext = None if cam is None else self._extent(th, r, th.anchor, cam)
        # the occluder: the most covering, a tie to the nearer the eye, then by place -- never by id, which a reader
        # may permute (check (ii); repair after the freeze, tests/test_hidden_state.py, the tied tests)
        best, best_k = None, None
        for cid in sorted(now):
            if cid == tid:
                continue
            cov_share = 0.0
            if ext is not None and cid in seen:
                cov_share = covered_share(ext, cam[2], seen[cid].mask)
                if cov_share >= s.cover_min:
                    pc = np.asarray(now[cid].place, float)
                    key = (-cov_share, float(_to_camera(cam[0], cam[1], pc[None])[1][0]), tuple(pc))
                    if best_k is None or key < best_k:
                        best, best_k = cid, key
            if not s.carrier:
                continue
            other = (self.things if self._before is None else self._before).get(cid)
            if other is None or other.view is None:
                continue
            cp, _ = self._other(cid, t, now, frozenset({tid}))
            if cp is None:
                continue
            dist = np.linalg.norm(cp + other.view.offsets - th.anchor, axis=1).min()
            if dist <= r + d:
                sup = True if self.up is None else bool(self._height(th.anchor) - self._height(cp) > r / 2)
                th.cands[cid] = Cand(supports=sup, cover=cov_share, place0=np.asarray(cp, float).copy(),
                                     low=self._height(cp), dist=float(dist))
                self.counts["candidates"] += 1
        th.occluder = best
        self.counts["occluders"] += best is not None

    def _release(self, th: Thing, t: float, now: dict, tid: int) -> None:
        h1 = next((h for h in th.hyps if h.kind == "carried"), None)
        if h1 is not None:
            p = self._hyp_place(th, tid, h1, t, now)[0] if h1.carrier in now else h1.place
            th.hyps = [Hyp("own", np.asarray(p, float).copy(), self._cov(th, h1, now), np.zeros(3), t, t)]
        if th.carrier in th.cands:
            th.cands[th.carrier].out = True
        th.carrier = None
        self.counts["released"] += 1

    def _carry(self, tid: int, th: Thing, t: float, now: dict) -> None:
        """The candidates and the carrier at t (module docstring)."""
        r = float(now[tid].radius)
        for cid, c in sorted(th.cands.items()):
            if c.out:
                continue
            if cid not in now:
                c.out = True
                if cid == th.carrier:
                    self._release(th, t, now, tid)
                continue
            cp, _ = self._other(cid, t, now, frozenset({tid}))
            if cp is None:
                continue
            h = self._height(cp)
            c.low = min(c.low, h)
            if self.up is not None and not c.supports and h - c.low > r:
                if cid == th.carrier:
                    self._release(th, t, now, tid)
                c.out = True
        if th.carrier is None and self.s.carrier:
            movers = []
            for cid, c in th.cands.items():
                if c.out:
                    continue
                cp, _ = self._other(cid, t, now, frozenset({tid}))
                if cp is not None and np.linalg.norm(self._floor(cp - c.place0, c.supports)) > r:
                    # the most covering, a tie to the nearer the anchor, then by place: never by id (check (ii))
                    movers.append(((-c.cover, c.dist, tuple(c.place0)), cid))
            if movers:
                cid = min(movers, key=lambda m: m[0])[1]
                th.carrier = cid
                th.hyps = [h for h in th.hyps if h.kind != "carried"]
                th.hyps.append(Hyp("carried", th.anchor.copy(), th.cov0, np.zeros(3), t, t, carrier=cid))
                self.counts["carriers"] += 1
        for h in th.hyps:
            if h.kind == "carried" and h.carrier in now:
                h.place = self._hyp_place(th, tid, h, t, now)[0]

    def _judge(self, tid: int, th: Thing, t: float, now: dict, cover: np.ndarray, cam) -> None:
        s, r = self.s, float(now[tid].radius)
        keep = []
        for h in th.hyps:
            p, _ = self._hyp_place(th, tid, h, t, now)
            ext = self._extent(th, r, p, cam)
            self.free = None
            if ext is None:
                u = None
            elif s.gone == "depth" and self.depth is not None:
                u, self.free = absent(ext, cam, self.depth, p, r, s.absent_sd, s.absent_z)
            else:
                u = uncovered(ext, cam[2], cover)
            if self.on_judge is not None:
                hull = None if th.view is None else hull_extent(th.view, p, cam[0], cam[1], s.near)
                self.on_judge(t, tid, h.kind, p, hull, disc_extent(p, r, cam[0], cam[1], s.near), u)
            if ext is None:
                self.counts["undefined"] += 1
                keep.append(h)
                continue
            h.run = h.run + 1 if u >= s.u else 0
            if h.run >= s.refute_ticks:
                self.counts["refuted_" + h.kind] += 1
                if h.kind == "carried":
                    if h.carrier in th.cands:
                        th.cands[h.carrier].out = True
                    th.carrier = None
                continue
            keep.append(h)
        th.hyps = keep
