"""A 3D-generic state per thing: the successor proposed for P4 in stage 3
(docs/stage3-tracks3d.md; why, in
docs/paths-to-later-stages.md and docs/reviews/2026-11-01-fable-project-review.md,
section A).

Today's P4 (`percept/system/state.py`, `Track`, `associate` and the track
part of `System._commit`) is written in floor units on a plane. The 3D
simulator, real video and a robot's camera need a track whose place is a point in
space, lifted from a detection's depth. This module keeps P4's logic and
lifts its geometry; it leaves state.py and every caller of it untouched, so
the B2 system does not change.

**The track** (`Track3`): a constant-velocity Kalman filter on detections'
3D places and covariances (white acceleration of `accel_sd` a tick squared
on every estimated axis), its radius (the mean of its last four
sightings'), its look (the mean of its last four sightings' looks), whether
hidden, whether known, the tick, place, covariance and look of its last
sighting, still or moving (LOOK-1's rule over its last WINDOW_SIGHTINGS
sightings), and its open course's sightings for P5. *A detection*
(`Detection3`) is a 3D place with its covariance, an extent (the thing's
radius) and a look vector; where its place comes from -- a floor-contact
ray, a depth network, a stereo pair -- is not this module's business.

*Association* each tick by the least total cost of -log place likelihood
(the squared Mahalanobis distance over two under the predicted covariance
plus the detection's, with the half log-determinant) and -log look
likelihood (the cosine distance through a Gaussian kernel of width
`look_width`), each gated: place at `jump_sd` standard deviations (a
sighting further off is a *jump*, never evidence for the track, and starts
a new one) and look at `look_gate` kernel widths. The place gate is the
same Mahalanobis radius in two and three dimensions; in three it admits a
little more probability mass (5 sd: 1.4e-5 outside against 3.7e-6), a
declared choice.

*Coasting:* a track without a sighting is carried at constant velocity, its
covariance growing, and held where it is (velocity zero) where its
predicted place falls in an occupied place -- through an injected
`occupied` query, so any map serves. *Marking unknown:* an unpaired known
track is marked unknown when its predicted place is observed free (an
injected `observed_free` query) or when it is *taken over* -- its predicted
place within the larger of its radius and a detection's of any detection
this tick (state.py's declared heuristic, m2_p4_retire). An unknown track
keeps its identifier, enters association and is known again when it takes a
sighting. Nothing is inferred from time unseen alone. *Capacity:* at most
`max_tracks`; a birth beyond that drops the least recently seen unknown
track, else the least recently seen known one; identifiers are never
reused; every drop is counted.

**The floor case.** With `floor` set (the floor plane's height on the
vertical axis z), the vertical is fixed by the constraint: a thing rests on
the floor, its centre at z = floor + radius, its vertical velocity zero.
The constraint is applied exactly, by estimating only the horizontal axes:
the filter's state is (x, y, vx, vy) with P4's own matrices, a detection's
vertical place and covariance are not read, and a track's 3D place is
(x, y, floor + radius) with zero vertical variance. Run so, the module
reproduces P4 bit for bit on the same detections, free places and occupied
places (tests/test_tracks3d.py, both on P4's own harness and replaying the
full M2 tick). Without `floor`, all three axes are estimated.

**What it does not do.** No detector, no depth, no map: detections and the
two queries come from outside. No physics: the motion model is constant
velocity in 3D, so *gravity is left out* -- a thing in free fall is followed
while it is seen through the process noise, but its coasted prediction
falls behind by g t^2 / 2 while hidden (the test pins this down), and with
process noise sized for walkers a falling thing is lost even in view. So
(Fable's review, T2, agreed with Fable): `accel_sd` may be given per axis,
the horizontal fitted on the setting's walkers and the vertical, in a
setting with gravity, declared as at least g at the frame rate
(`gravity_accel_sd`), a physical constant and never a fit; and `carry`
takes an injected `prediction` per track (P5's successor's, for an
unsupported thing) in place of the filter's. A prediction into an occupied
place is held there, so `occupied` already acts as support. The tracker
carries P4's `physics`, `detector` and `reference` slots on a track and
`more` on the evidence, and leaves them alone. Not carried: state.py's
diagnostic second association pass (`LOOK_GATE2`, off in the system).

**Units.** The defaults are P4's, in M1's floor units a tick. In metres at
another frame rate, the horizontal `accel_sd`, `speed_sd0`, `MOVING` (LOOK-1's
still-or-moving threshold, per setting and frame rate) and, per detector,
`look_width` are to be refitted on training material, as P4's were.

The two queries take the places and the tracks' radii, so a 3D map can
answer for the body rather than the centre (T5); the floor case's closures
ignore the radii. `place_refused` counts the pairs refused by the place
gate alone, so a detector's dishonest covariance shows in the tallies (T3).
`snapshot` and `restore` copy the whole carried state.

Numpy only (and scipy's assignment solver, which state.py already uses);
association is vectorised over all pairs. The system draws no random
numbers; ties go to the lower index.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.optimize import linear_sum_assignment

# P4's constants (state.py), copied rather than imported so that this module does not pull in the gaze stack;
# tests/test_tracks3d.py checks they agree.
MAX_TRACKS = 32
LOOKS_KEPT = 4
ACCEL_SD = 0.01                  # floor units a tick squared
SPEED_SD0 = 0.05                 # floor units a tick: a newborn track's velocity spread
JUMP_SD = 5.0                    # standard deviations: a sighting further from the prediction is a jump
LOOK_GATE = 3.0                  # kernel widths of cosine distance
LOOK_WIDTH = 0.1                 # cosine distance: the look kernel's provisional width until fitted
MOVING, WINDOW_SIGHTINGS = 0.008, 4
L_MAX = 2048                     # an open course's cap
RETIRE_TAKEN, RETIRE_SD, RETIRE_ABSTAIN = True, 0.0, None   # state.py's system values (m2_p4_retire)

COUNTERS = ("assoc_pairs", "births", "tracks_dropped", "sightings_dropped", "p4_unknown_free", "p4_unknown_taken",
            "place_refused", "tracks_ended")

G = 9.81                         # m s^-2: the one physical constant a setting with gravity declares (T2)

# places (n, 3) and the tracks' radii (n,) -> bool (n,); the floor case's closures ignore the radii.
Query = Callable[[np.ndarray, np.ndarray], np.ndarray]
# P5's successor's prediction (track, from tick, to tick) -> (x, P) in the track's estimated axes, or None for the
# filter's own.
Prediction = Callable[["Track3", int, int], "tuple[np.ndarray, np.ndarray] | None"]


def gravity_accel_sd(rate_hz: float, g: float = G) -> float:
    """The vertical process noise a setting with gravity declares: g in
    metres a tick squared at `rate_hz` ticks a second (0.0109 at 30), a
    physical constant, never refitted on walkers (Fable's review, T2)."""
    return g / float(rate_hz) ** 2


@dataclass
class Detection3:
    """One detection: a 3D place in the room's frame and its covariance,
    the thing's extent (radius) and its look."""

    place: np.ndarray              # (3,)
    cov: np.ndarray                # (3, 3)
    radius: float
    look: np.ndarray


@dataclass
class Track3:
    """The record of one thing (module docstring). `x` and `P` hold the
    estimated axes' places then velocities: (x, y, z, vx, vy, vz) in 3D,
    (x, y, vx, vy) on a floor."""

    id: int
    x: np.ndarray
    P: np.ndarray
    born: int
    last_t: int
    last_place: np.ndarray
    last_cov: np.ndarray
    last_look: np.ndarray
    floor: float | None = None
    radii: list = field(default_factory=list)
    looks: list = field(default_factory=list)
    places: list = field(default_factory=list)      # (t, place) of the last WINDOW_SIGHTINGS sightings
    sightings: list = field(default_factory=list)   # the open course's: (t, place, cov, d2)
    gallery: list = field(default_factory=list)     # looks kept for long gaps, by their owner (hidden.py); read by association
    hidden: bool = False
    known: bool = True
    held: bool = False             # coasting held at an occupied place on its last carry
    physics: object = None         # P5's successor's state (P4's slot; the tracker leaves it alone)
    detector: dict | None = None   # LOOK-1's detector state (readouts)
    reference: dict | None = None  # the memory from before an absence (readouts)

    @property
    def dim(self) -> int:
        return len(self.x) // 2

    @property
    def radius(self) -> float:
        return float(np.mean(self.radii))

    @property
    def look(self) -> np.ndarray:
        return np.mean(self.looks, 0)

    @property
    def place(self) -> np.ndarray:
        """The 3D place: on a floor, the centre at floor + radius."""
        return _place3(self.x, self.floor, self.radius)

    @property
    def velocity(self) -> np.ndarray:
        d = self.dim
        return self.x[d:] if d == 3 else np.concatenate([self.x[d:], [0.0]])

    @property
    def cov(self) -> np.ndarray:
        """The 3D place's covariance (zero vertically on a floor)."""
        d = self.dim
        out = np.zeros((3, 3))
        out[:d, :d] = self.P[:d, :d]
        return out

    @property
    def moving(self) -> bool:
        if len(self.places) < 2:
            return False
        d = self.dim
        (t0, p0), (t1, p1) = self.places[0], self.places[-1]
        return bool(_norm(p1[:d] - p0[:d]) / max(t1 - t0, 1) >= MOVING)


def _norm(e: np.ndarray) -> float:
    """Euclidean length, by hypot (state.py's, for two axes)."""
    r = np.hypot(e[0], e[1])
    for v in e[2:]:
        r = np.hypot(r, v)
    return float(r)


def _place3(x: np.ndarray, floor: float | None, radius: float) -> np.ndarray:
    d = len(x) // 2
    if d == 3:
        return x[:3].copy()
    return np.array([x[0], x[1], floor + radius])


def motion_model(dim: int, accel_sd) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constant velocity on `dim` axes, state (places, velocities): F, Q
    (white acceleration of `accel_sd` a tick squared, a scalar for every
    axis or one per axis (x, y, z), of which the first `dim` are read) and
    H. For two axes and P4's scalar these are state.py's _F, _Q and _H
    exactly."""
    eye = np.eye(dim)
    F = np.block([[eye, eye], [np.zeros((dim, dim)), eye]])
    B = np.array([[0.25, 0.5], [0.5, 1.0]])
    if np.ndim(accel_sd) == 0:
        Q = float(accel_sd) ** 2 * np.kron(B, eye)
    else:
        Q = np.kron(B, np.diag(np.asarray(accel_sd, float)[:dim] ** 2))
    H = np.eye(dim, 2 * dim)
    return F, Q, H


def cosine_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine distance between every row of a (n, k) and of b (m, k),
    (n, m); 1 where either is zero (state.py's `cosine_distance`)."""
    na = np.sqrt(np.einsum("ik,ik->i", a, a))
    nb = np.sqrt(np.einsum("ik,ik->i", b, b))
    dots = a @ b.T
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 1.0 - dots / (na[:, None] * nb[None, :])
    return np.where((na[:, None] == 0) | (nb[None, :] == 0), 1.0, out)


@dataclass
class Evidence3:
    """What a tick's evidence step computed, before any commit."""

    t: int
    detections: list
    predicted: dict                # track id -> (x, P, held) before this tick's update
    pairs: dict                    # detection index -> track id
    d2: np.ndarray                 # detections by tracks (in `predicted`'s order): squared Mahalanobis distance
    more: dict = field(default_factory=dict)   # the readouts' evidence (P4's slot)


class Tracks3D:
    """The state per thing in 3D (module docstring). `floor`, if given,
    is the floor's height: the floor case, in which only the horizontal axes
    are estimated. `look_width` is the fitted look kernel's width."""

    def __init__(self, look_width: float = LOOK_WIDTH, floor: float | None = None, l_max: int = L_MAX,
                 accel_sd=ACCEL_SD, speed_sd0: float = SPEED_SD0, jump_sd: float = JUMP_SD,
                 look_gate: float = LOOK_GATE, max_tracks: int = MAX_TRACKS, takeover: bool = RETIRE_TAKEN):
        self.look_width = float(look_width)
        self.takeover = bool(takeover)       # P4's takeover rule; off where hidden.py judges visibility
        self.gate_var: dict[int, float] = {}  # track id -> variance added on each axis to its place gate (a long gap)
        self.floor = None if floor is None else float(floor)
        self.dim = 2 if floor is not None else 3
        self.l_max = int(l_max)
        self.accel_sd = float(accel_sd) if np.ndim(accel_sd) == 0 else np.asarray(accel_sd, float).reshape(3)
        self.speed_sd0 = float(speed_sd0)
        self.jump_sd, self.look_gate, self.max_tracks = float(jump_sd), float(look_gate), int(max_tracks)
        self.F, self.Q, self.H = motion_model(self.dim, self.accel_sd)
        self.reset()

    def reset(self) -> None:
        self.t = -1
        self.tracks: dict[int, Track3] = {}
        self.next_id = 0
        self.counters = {k: 0 for k in COUNTERS}

    def snapshot(self) -> dict:
        """The whole carried state, copied (COND-0's deep copy)."""
        return copy.deepcopy({"t": self.t, "tracks": self.tracks, "next_id": self.next_id, "counters": self.counters})

    def restore(self, snap: dict) -> None:
        snap = copy.deepcopy(snap)
        self.t, self.tracks, self.next_id, self.counters = snap["t"], snap["tracks"], snap["next_id"], snap["counters"]

    # -- the filter

    def predict(self, x: np.ndarray, P: np.ndarray, ticks: int = 1) -> tuple[np.ndarray, np.ndarray]:
        F, Q = self.F, self.Q
        for _ in range(ticks):
            x, P = F @ x, F @ P @ F.T + Q
        return x, P

    def carry(self, t: int, occupied: Query | None = None, prediction: Prediction | None = None) -> dict:
        """Every track carried to t without new evidence: the filter's
        prediction, or `prediction`'s where it answers for a track (P5's
        successor's, for an unsupported thing), held at its place (velocity
        zero) where that falls in an occupied place. Pure. {id: (x, P,
        held)}."""
        out = {}
        ticks = max(t - self.t, 1)
        for tid, tr in self.tracks.items():
            got = None if prediction is None else prediction(tr, self.t, self.t + ticks)
            if got is None:
                x, P = self.predict(tr.x, tr.P, ticks)
            else:
                x, P = np.asarray(got[0], float), np.asarray(got[1], float)
            out[tid] = (x, P, False)
        if occupied is not None and out:
            ids = list(out)
            places = np.stack([_place3(out[i][0], self.floor, self.tracks[i].radius) for i in ids])
            occ = np.asarray(occupied(places, np.array([self.tracks[i].radius for i in ids])), bool).reshape(-1)
            for i, o in zip(ids, occ):
                if o:
                    tr = self.tracks[i]
                    d = self.dim
                    out[i] = (np.concatenate([tr.x[:d], np.zeros(d)]), out[i][1], True)
        return out

    def _costs(self, pred: dict, dets: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Detections by tracks (in `pred`'s order): the squared Mahalanobis
        distance, the log-determinant of the summed covariance, and the look
        distance in kernel widths (module docstring)."""
        ids = list(pred)
        n, m, d = len(dets), len(ids), self.dim
        if not (n and m):
            z = np.full((n, m), np.inf)
            return z, z.copy(), z.copy()
        X = np.stack([pred[i][0][:d] for i in ids])                       # (m, d)
        PP = np.stack([pred[i][1][:d, :d] + np.eye(d) * self.gate_var.get(i, 0.0) for i in ids])   # (m, d, d)
        Z = np.stack([np.asarray(q.place, float)[:d] for q in dets])      # (n, d)
        R = np.stack([np.asarray(q.cov, float)[:d, :d] for q in dets])    # (n, d, d)
        S = PP[None, :, :, :] + R[:, None, :, :]
        E = Z[:, None, :] - X[None, :, :]
        sol = np.linalg.solve(S, E[..., None])[..., 0]
        d2 = np.einsum("nmi,nmi->nm", E, sol)
        logdet = np.log(np.linalg.det(S))
        looks = np.stack([np.asarray(q.look) for q in dets])
        tlooks = np.stack([self.tracks[i].look for i in ids])
        c = cosine_distances(looks, tlooks)
        for j, i in enumerate(ids):                                       # the gallery: the least distance
            gal = self.tracks[i].gallery
            if gal:
                c[:, j] = np.minimum(c[:, j], cosine_distances(looks, np.stack(gal)).min(1))
        return d2, logdet, c / self.look_width

    def _cost(self, d2, logdet, c) -> np.ndarray:
        ok = (d2 <= self.jump_sd ** 2) & (c <= self.look_gate)
        return np.where(ok, 0.5 * d2 + 0.5 * logdet + 0.5 * c * c, np.inf)

    def associate(self, pred: dict, dets: list, forbid: dict | None = None) -> tuple[dict, np.ndarray]:
        """Detections paired with tracks by least total cost (module
        docstring). Pure apart from the pair tally. `forbid` ({track id:
        detection indices}): pairs never made. Returns {detection index:
        track id} and the squared Mahalanobis distances (detections by
        tracks, in `pred`'s order)."""
        ids = list(pred)
        out: dict[int, int] = {}
        d2, logdet, c = self._costs(pred, dets)
        if not (len(dets) and len(ids)):
            return out, d2
        self.counters["assoc_pairs"] += len(dets) * len(ids)
        self.counters["place_refused"] += int(((d2 > self.jump_sd ** 2) & (c <= self.look_gate)).sum())
        cost = self._cost(d2, logdet, c)
        for j, tid in enumerate(ids):
            for i in (forbid or {}).get(tid, ()):
                if 0 <= i < len(dets):
                    cost[i, j] = np.inf
        big = 1e9
        cc = np.where(np.isfinite(cost), cost, big)
        r, k = linear_sum_assignment(cc)
        for i, j in zip(r, k):
            if cc[i, j] < big:
                out[int(i)] = ids[j]
        return out, d2

    def claim_costs(self, pred: dict, dets: list, claims: list) -> tuple[np.ndarray, np.ndarray]:
        """Each claim (detection index, track id) -- a detection that says
        it is a given track's, as a mask made by prompting at that track's
        predicted place does -- costed as association costs it: finite
        where the detection passes that track's place and look gates, inf
        where it fails either or the track is not in `pred`; and whether it
        passes the place gate alone. Pure."""
        out = np.full(len(claims), np.inf)
        near = np.zeros(len(claims), bool)
        ids = [tid for (_, tid) in claims if tid in pred]
        if not ids:
            return out, near
        sub = {tid: pred[tid] for tid in dict.fromkeys(ids)}
        col = {tid: j for j, tid in enumerate(sub)}
        d2, logdet, c = self._costs(sub, dets)
        cost = self._cost(d2, logdet, c)
        for n, (i, tid) in enumerate(claims):
            if tid in col:
                out[n] = cost[i, col[tid]]
                near[n] = d2[i, col[tid]] <= self.jump_sd ** 2
        return out, near

    # -- the tick

    def evidence(self, t: int, dets: list, occupied: Query | None = None,
                 prediction: Prediction | None = None, assigned: dict | None = None,
                 forbid: dict | None = None) -> Evidence3:
        """The tick's evidence from the carried state and the detections
        only; changes nothing but the pair tallies. `assigned` ({detection
        index: track id}): pairs settled before association -- claims a
        caller has checked with `claim_costs` -- kept as given; the
        remaining detections are associated with the remaining tracks,
        never in a pair `forbid` ({track id: detection indices}) names."""
        pred = self.carry(t, occupied, prediction)
        pairs = {int(i): tid for i, tid in (assigned or {}).items() if tid in pred}
        if len(set(pairs.values())) != len(pairs):
            raise ValueError("an assigned track is given more than one detection")
        rest = [i for i in range(len(dets)) if i not in pairs]
        taken = set(pairs.values())
        sub = {tid: v for tid, v in pred.items() if tid not in taken}
        pos = {i: a for a, i in enumerate(rest)}
        fb = {tid: {pos[i] for i in idx if i in pos} for tid, idx in (forbid or {}).items()}
        got, _ = self.associate(sub, [dets[i] for i in rest], fb)
        for a, tid in got.items():
            pairs[rest[a]] = tid
        d2, _, _ = self._costs(pred, dets)
        return Evidence3(t=t, detections=list(dets), predicted=pred, pairs=pairs, d2=d2)

    def commit(self, ev: Evidence3, observed_free: Query | None = None, may_birth=None) -> None:
        """Commit a tick: updates, coasting, marking unknown, births -- of
        every unpaired detection, or, given `may_birth` (detection indices),
        of those only."""
        c, t, d = self.counters, ev.t, self.dim
        cols = {tid: j for j, tid in enumerate(ev.predicted)}
        seen = set()
        for i, tid in ev.pairs.items():
            self._update(self.tracks[tid], ev.predicted[tid], ev.detections[i], t, float(ev.d2[i, cols[tid]]))
            seen.add(tid)
        unpaired = [tid for tid in self.tracks if tid not in seen]
        for tid in unpaired:
            tr = self.tracks[tid]
            tr.x, tr.P, tr.held = ev.predicted[tid]
            tr.hidden = True
        free = {}
        ask = [tid for tid in unpaired if self.tracks[tid].known]
        if observed_free is not None and ask:
            res = np.asarray(observed_free(np.stack([self.tracks[i].place for i in ask]),
                                           np.array([self.tracks[i].radius for i in ask])), bool).reshape(-1)
            free = dict(zip(ask, res))
        for tid in unpaired:
            tr = self.tracks[tid]
            if tr.known and free.get(tid, False):
                tr.known = False
                c["p4_unknown_free"] += 1
            if tr.known and self.takeover:
                sd = float(np.sqrt(max(np.linalg.eigvalsh(tr.P[:d, :d]).max(), 0.0)))
                spread = RETIRE_SD * sd
                for q in ([] if RETIRE_ABSTAIN is not None and sd > RETIRE_ABSTAIN * tr.radius else ev.detections):
                    if _norm(np.asarray(q.place, float)[:d] - tr.x[:d]) + spread <= max(q.radius, tr.radius):
                        tr.known = False
                        c["p4_unknown_taken"] += 1
                        break
        allowed = None if may_birth is None else {int(i) for i in may_birth}
        for i, q in enumerate(ev.detections):
            if i not in ev.pairs and (allowed is None or i in allowed):
                self._birth(q, t)
        self.t = t

    def step(self, dets: list, observed_free: Query | None = None, occupied: Query | None = None,
             t: int | None = None, prediction: Prediction | None = None, assigned: dict | None = None,
             may_birth=None, forbid: dict | None = None) -> Evidence3:
        """One tick: evidence, then commit. `t` defaults to the next tick;
        `assigned`, `forbid` and `may_birth` as `evidence` and `commit` take
        them."""
        t = self.t + 1 if t is None else int(t)
        ev = self.evidence(t, dets, occupied, prediction, assigned, forbid)
        self.commit(ev, observed_free, may_birth)
        return ev

    def _update(self, tr: Track3, pred: tuple, q: Detection3, t: int, d2: float) -> None:
        x, P, _ = pred
        d = self.dim
        S = P[:d, :d] + np.asarray(q.cov, float)[:d, :d]
        K = P[:, :d] @ np.linalg.inv(S)
        tr.x = x + K @ (np.asarray(q.place, float)[:d] - x[:d])
        tr.P = (np.eye(2 * d) - K @ self.H) @ P
        tr.P = 0.5 * (tr.P + tr.P.T)
        tr.hidden, tr.known, tr.held = False, True, False
        self._sighting(tr, q, t, d2)

    def _sighting(self, tr: Track3, q: Detection3, t: int, d2: float) -> None:
        place, cov = np.array(q.place, float), np.array(q.cov, float)
        tr.last_t, tr.last_place, tr.last_cov, tr.last_look = t, place, cov, np.array(q.look)
        tr.radii = (tr.radii + [float(q.radius)])[-LOOKS_KEPT:]
        tr.looks = (tr.looks + [q.look])[-LOOKS_KEPT:]
        tr.places = (tr.places + [(t, place.copy())])[-WINDOW_SIGHTINGS:]
        tr.sightings.append((t, place.copy(), cov.copy(), d2))
        if len(tr.sightings) > self.l_max:
            tr.sightings.pop(0)
            self.counters["sightings_dropped"] += 1

    def _birth(self, q: Detection3, t: int) -> None:
        if len(self.tracks) >= self.max_tracks:
            unknown = [tr for tr in self.tracks.values() if not tr.known]
            pool = unknown or list(self.tracks.values())
            drop = min(pool, key=lambda tr: (tr.last_t, tr.id))
            del self.tracks[drop.id]
            self.counters["tracks_dropped"] += 1
        d = self.dim
        P = np.zeros((2 * d, 2 * d))
        P[:d, :d] = np.asarray(q.cov, float)[:d, :d]
        P[d:, d:] = np.eye(d) * self.speed_sd0 ** 2
        place = np.asarray(q.place, float)
        tr = Track3(id=self.next_id, x=np.concatenate([place[:d], np.zeros(d)]), P=P, born=t, last_t=t,
                    last_place=place.copy(), last_cov=np.array(q.cov, float), last_look=np.array(q.look),
                    floor=self.floor)
        self._sighting(tr, q, t, 0.0)
        self.tracks[tr.id] = tr
        self.next_id += 1
        self.counters["births"] += 1

    def end(self, tid: int) -> None:
        """A track ended by its owner (the hidden-thing state ends a thing
        gone long enough); its identifier is never reused."""
        if self.tracks.pop(tid, None) is not None:
            self.counters["tracks_ended"] += 1

    # -- what readouts may use

    def known_tracks(self) -> list[Track3]:
        return [tr for tr in self.tracks.values() if tr.known]
