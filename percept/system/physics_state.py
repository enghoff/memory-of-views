"""Physics per property in the state, and the forecast (phase C, step C-8;
docs/phase-c-outline.md, sections 3 and 4).

What it does. For each thing the state holds, it keeps the thing's recent
world places, says what kind of motion the thing is in now -- at rest,
moving steadily, in free flight, sliding to a stop -- and gives the
contract's `forecast` (the place at +0.1, +0.3 and +1.0 s, world),
`forecast_sd` and `properties` (percept/system/message.py, contract c0-2: mass since c0-2).
A property is claimed only where behaviour revealed it:

- *restitution*, an explicit coefficient, measured at each observed bounce
  as the rebound's speed along "up" over the arrival's, from free-flight
  arcs fitted either side of the impact; several bounces combine by their
  inverse variances. It is run forward through the law (flight, then a
  rebound at e times the arrival speed). This is the route the physics
  study chose for bounciness (docs/physics-models-result.md: the explicit
  coefficient through the law with a learned correction): the correction
  is a hook here (`Config.correction`), empty until it is trained on 3D
  tracks and judged in the simulator (plan step c_8d);
- *friction_summary*, three numbers -- the slide's deceleration in units of
  g (the effective coefficient a Coulomb slide would have), the speed it
  was seen at, and the samples it rests on -- with their deviations. The
  physics study found a learned per-thing summary predicted the stop as
  well as the fitted law in range and no better than it outside, by about
  1 mm to spare, so the summary here is the law's own statistic: the
  learned form is not needed for the forecast the study scored, and it
  generalises outside a training range where the learned one may not. A
  learned summary on 3D tracks would be judged against it in the simulator
  (c_8d), not assumed.

Gravity. The part works in the state's world frame. Where gravity's
direction in that frame is known (`gravity`, m/s^2), free flight is
recognised by an acceleration near it, bounces by the reversal of the speed
along "up", and slides by a deceleration along the support. Where it is not
(a world from monocular SLAM before gravity is aligned), no free flight
is claimed by default and no property is claimed -- a deceleration of
unknown orientation is forecast but not called friction. Free flight
recognised by an acceleration whose size is near g, held for a quarter of a
second, its direction taken from the track (`flight_needs_gravity=False`),
misfired on TAPVid-3D's development sample: people's hands reach g in any
direction and then stop, and on Panoptic Studio its 35 queries forecast
367 mm worse than constant velocity at +0.3 s (docs/c8-physics-forecast.md).

Cost. Each forecast is a few small least-squares fits on at most a few
seconds of one thing's history: no GPU, no network. The cost per thing
is measured by `cost()` and reported by the step's reading.

Not here: carriers and hidden things (C-5's state moves a hidden thing with
its carrier and gives this part the carried places), contact between
things, and rolling. `forecast_from` is the same forecast for one track
given as arrays, for readings.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

G0 = 9.81
HORIZONS = (0.1, 0.3, 1.0)
SUMMARY_LEN = 3


@dataclass(frozen=True)
class Config:
    """Every setting of the part. Defaults are set from physics or on the
    development material named in the step's reading, never on what it
    reads."""
    window_v: float = 0.2          # s, the line fit giving place and velocity
    window_a: float = 0.3          # s, the quadratic fit that says the mode
    keep: float = 3.0              # s of history kept
    min_samples_a: int = 5
    sigma_floor: float = 1e-3      # m, the least place noise a fit assumes
    trim: bool = True              # drop a window's oldest samples where they straddle a change of motion
    trim_k: float = 3.0
    noise_window: float = 1.0      # s of history the track's own noise is judged on
    signif: float = 4.0            # an acceleration counts at this many deviations
    ballistic_band: tuple = (0.75, 1.25)   # |a| / g in free flight
    ballistic_angle: float = 30.0  # degrees from gravity, where it is known
    flight_span: float = 0.25      # s: without gravity told, free flight must hold this long
    flight_needs_gravity: bool = True   # free flight only where gravity is told (TAPVid-3D's development, 7 Nov)
    rest_speed: float = 0.03       # m/s; below this (and below rest_k deviations) a thing rests
    rest_k: float = 2.5
    slide_up_speed: float = 0.15   # m/s along up, at most, for a slide
    slide_max_g: float = 1.5       # a deceleration above this many g is no slide
    decel_cos: float = -0.9        # acceleration against velocity, without gravity
    bounce_min_speed: float = 0.5  # m/s arriving, for a rebound to count
    bounce_samples: int = 3        # samples at least on each side of an impact
    bounce_arc: float = 0.3        # s of flight fitted each side
    e_prior: tuple = (0.5, 0.25)   # a bounce's coefficient where none was seen
    q: dict = field(default_factory=lambda: {"rest": 0.5, "moving": 3.0, "ballistic": 1.0,
                                              "sliding": 1.0, "sliding_known": 1.5, "decelerating": 2.0,
                                              "unknown": 3.0})
    physics: bool = True           # False: constant velocity on the same fit (the baseline)
    ballistic: bool = True         # ablations
    sliding: bool = True
    bounce: bool = True
    snap_rest: bool = True
    correction: Callable | None = None   # learned correction to e: f(info dict) -> delta e
    mass: bool = True              # mass from momentum exchanged at an impact between two things (c_8c)
    kink_window: float = 0.05      # s each side of an impact whose places give the velocity before and after
    kink_min_samples: int = 3      # samples at least in each of those windows
    kink_min_dv: float = 0.2       # m/s: the least change of velocity taken for an impact
    pair_dt: float = 2.5           # sample intervals: two things' impacts this close in time are one impact
    pair_reach: float = 1.5        # their centres within this many times the sum of their extents (+ 5 cm) ...
    pair_dist: float = 0.5         # ... or, where an extent is not known, within this many metres
    exchange_cos: float = 0.7      # the two changes of velocity opposed at least this well (cosine)


# --------------------------------------------------------------------------- fits

def _polyfit(ts: np.ndarray, xs: np.ndarray, deg: int, t0: float, sigma_floor: float, sd=None):
    """Least squares of xs (n, 3) on powers of (ts - t0) up to deg; returns
    the coefficients (deg+1, 3), their deviations (deg+1, 3) and the
    residual RMS. The noise each fit assumes is the larger of the residual
    and the given place deviation (or the floor)."""
    coef, cov, rms = _lsq(ts - t0, xs, deg)
    floor = sigma_floor if sd is None else max(sigma_floor, float(np.nanmean(sd)))
    sig = np.maximum(rms, floor)
    csd = np.sqrt(np.clip(np.diag(cov), 0, None))[:, None] * sig[None, :]
    return coef, csd, rms


def _lsq(t: np.ndarray, xs: np.ndarray, deg: int):
    """Polynomial least squares by the normal equations (the windows are a
    few to a few tens of samples, the degree at most 2, times centred on the
    newest sample): coefficients, (A'A)^-1 and the residual RMS per axis."""
    A = np.vander(t, deg + 1, increasing=True)
    M = A.T @ A
    try:
        Mi = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        Mi = np.linalg.pinv(M)
    coef = Mi @ (A.T @ xs)
    res = xs - A @ coef
    dof = max(len(t) - (deg + 1), 1)
    return coef, Mi, np.sqrt((res * res).sum(0) / dof)


def _trimmed(ts, xs, sel: np.ndarray, deg: int, least: int, noise: float, k: float) -> np.ndarray:
    """`sel` with its oldest samples dropped until a fit of degree `deg` to
    what is left is within k times the noise (RMS over the axes): so that a
    window does not straddle a change of motion -- a relaunch, a catch, a
    collision -- the newest motion's samples alone are fitted. Keeps at
    least `least` samples."""
    idx = np.where(sel)[0]
    while len(idx) > least:
        _, _, rms = _lsq(ts[idx] - ts[idx[-1]], xs[idx], deg)
        if np.sqrt((rms * rms).mean()) <= k * noise:
            break
        idx = idx[1:]
    out = np.zeros_like(sel)
    out[idx] = True
    return out


def _noise(xs: np.ndarray) -> float:
    """The track's own place noise, robustly: the median absolute third
    difference over its recent samples, scaled to a deviation (a third
    difference of independent noise has variance 20 sigma^2, and a steady
    acceleration -- free flight, a slide -- adds nothing to it); the median
    ignores the few samples where the motion changes."""
    if len(xs) < 5:
        return 0.0
    d3 = xs[3:] - 3 * xs[2:-1] + 3 * xs[1:-2] - xs[:-3]
    return float(1.4826 * np.median(np.abs(d3)) / np.sqrt(20.0))


def _line_known_g(ts, xs, g, t0, sigma_floor):
    """Place and velocity at t0 of free flight under a known g, by a line
    fit to the places with gravity's part taken off."""
    t = ts - t0
    ys = xs - 0.5 * g[None, :] * t[:, None] ** 2
    coef, csd, rms = _polyfit(ts, ys, 1, t0, sigma_floor)
    return coef[0], coef[1], csd[0], csd[1], rms


# --------------------------------------------------------------------------- the part

class _Thing:
    __slots__ = ("t", "x", "sd", "extent", "impacts", "contact_h", "e_obs", "slides", "checked",
                 "kbuf", "kchecked", "kinks", "exchanges")

    def __init__(self, keep_n: int):
        self.t = deque(maxlen=keep_n)
        self.x = deque(maxlen=keep_n)
        self.sd = deque(maxlen=keep_n)
        self.extent = None
        self.impacts = []      # times of detected impacts
        self.contact_h = []    # height along up at each impact
        self.e_obs = []        # (e, sd)
        self.slides = []       # (mu, sd_mu, speed, sd_speed, n)
        self.checked = -1.0    # time of the last sample examined as an impact
        self.kbuf = deque(maxlen=3)   # the last samples examined for a change of velocity: (t, dv, dv_sd, place)
        self.kchecked = -1.0
        self.kinks = []        # changes of velocity found, not yet paired: [t, dv, dv_sd, place, dt]
        self.exchanges = []    # (partner id, log(m_this / m_partner), sd, t)


class PhysicsState:
    """The physics part of the state: `observe` each sighting, `forecast`
    for the message. Things are keyed by the state's ids."""

    def __init__(self, gravity=None, floor: float | None = None, cfg: Config | None = None,
                 horizons=HORIZONS, rate_hz: float = 60.0):
        self.cfg = cfg or Config()
        self.g = None if gravity is None else np.asarray(gravity, float)
        self.up = None if self.g is None else -self.g / np.linalg.norm(self.g)
        self.gmag = G0 if self.g is None else float(np.linalg.norm(self.g))
        self.floor = floor
        self.horizons = tuple(horizons)
        self._keep_n = int(self.cfg.keep * rate_hz) + 2
        self.things: dict[int, _Thing] = {}
        self.told_mass: dict[int, float] = {}

    def set_mass(self, tid: int, kg: float) -> None:
        """A thing whose mass is known (told, or a reference): the things it
        exchanges momentum with get absolute masses."""
        self.told_mass[tid] = float(kg)

    # ------------------------------------------------------------- input
    def observe(self, tid: int, t: float, place, sd=None, extent: float | None = None) -> None:
        th = self.things.get(tid)
        if th is None:
            th = self.things[tid] = _Thing(self._keep_n)
        if th.t and t <= th.t[-1]:
            raise ValueError(f"thing {tid}: time {t} not after {th.t[-1]}")
        th.t.append(float(t))
        th.x.append(np.asarray(place, float))
        th.sd.append(None if sd is None else np.asarray(sd, float))
        if extent is not None:
            th.extent = float(extent)
        while th.t and th.t[-1] - th.t[0] > self.cfg.keep:
            th.t.popleft(); th.x.popleft(); th.sd.popleft()
        if self.cfg.physics and self.cfg.bounce and self.up is not None:
            self._find_impact(th)
        if self.cfg.physics and self.cfg.mass:
            self._find_kink(tid, th)

    def forget(self, tid: int) -> None:
        self.things.pop(tid, None)

    def restart(self, tid: int) -> None:
        """The thing's track restarts (it was hidden and is seen again, or
        was moved while unseen): its places are dropped, so no motion is
        read across the gap, and what its behaviour revealed is kept."""
        th = self.things.get(tid)
        if th is None:
            return
        for d in (th.t, th.x, th.sd, th.kbuf):
            d.clear()
        th.kinks.clear()
        th.checked = th.kchecked = -1.0

    # ------------------------------------------------------------- mass
    def _vel_at(self, ts, xs, idx, t0, quad_idx, refine: bool):
        """Velocity at t0 from the places at `idx` (a line), or, with
        `refine`, from the longer `quad_idx` (a quadratic) where its
        acceleration is significant -- a slide or a fall just before or after
        an impact -- with its per-axis deviation."""
        c = self.cfg
        noise = max(c.sigma_floor, _noise(xs[quad_idx]) if refine and len(quad_idx) >= 5 else 0.0)
        coef, csd, _ = _polyfit(ts[idx], xs[idx], 1, t0, noise)
        if refine and len(quad_idx) >= 5:
            q, qsd, _ = _polyfit(ts[quad_idx], xs[quad_idx], 2, t0, noise)
            a, a_sd = 2 * q[2], 2 * qsd[2]
            a_mag = float(np.linalg.norm(a))
            if a_mag > c.signif * float(np.sqrt(np.sum((a_sd * a / max(a_mag, 1e-12)) ** 2))):
                return q[1], qsd[1]
        return coef[1], csd[1]

    def _find_kink(self, tid: int, th: _Thing) -> None:
        """Examine the sample a window back from the newest for a change of
        velocity: lines (or quadratics) fitted to the places either side,
        each evaluated there. A change that is the largest of its
        neighbours' and significant is an impact, paired with another
        thing's at the same moment and place (`_pair`)."""
        c = self.cfg
        n = len(th.t)
        if n < 2 * c.kink_min_samples + 1:
            return
        ts = np.fromiter(th.t, float)
        dt = float(np.median(np.diff(ts[-min(n, 10):])))
        w = max(c.kink_min_samples, int(round(c.kink_window / dt)))
        m = n - 1 - 2 * w
        if m < w or ts[m] <= th.kchecked:
            return
        th.kchecked = ts[m]
        start = max(0, m - 1 - 2 * w)
        xs = np.array([th.x[i] for i in range(start, n)])
        ts = ts[start:]
        m -= start

        def dv_at(k, refine):
            vb, sb = self._vel_at(ts, xs, np.arange(k - w, k), ts[k], np.arange(max(0, k - 2 * w), k), refine)
            va, sa = self._vel_at(ts, xs, np.arange(k + 1, k + 1 + w), ts[k],
                                  np.arange(k + 1, min(len(ts), k + 1 + 2 * w)), refine)
            dv, dv_sd = va - vb, np.sqrt(sa ** 2 + sb ** 2)
            if self.up is not None:     # supports push along up: only the rest is exchanged between things
                dv = dv - (dv @ self.up) * self.up
                dv_sd = np.sqrt(np.clip(dv_sd ** 2 - (dv_sd * self.up) ** 2, 0, None))
            return dv, dv_sd

        # the neighbours are compared by lines alone (cheap); a candidate is
        # measured again, refined, before it counts
        dv, dv_sd = dv_at(m, False)
        th.kbuf.append((ts[m], dv, dv_sd, xs[m]))
        if len(th.kbuf) < 3:
            return
        (_, d0, _, _), (t1, d1, s1, p1), (_, d2, _, _) = th.kbuf
        mag = float(np.linalg.norm(d1))
        if not (mag >= np.linalg.norm(d0) and mag > np.linalg.norm(d2) and mag >= c.kink_min_dv):
            return
        k1 = int(np.searchsorted(ts, t1))
        if k1 >= w and abs(ts[k1] - t1) < 1e-9:
            d1, s1 = dv_at(k1, True)
            mag = float(np.linalg.norm(d1))
            if mag < c.kink_min_dv:
                return
        if mag <= c.signif * float(np.sqrt(np.sum((s1 * d1 / mag) ** 2))):
            return
        kink = [t1, d1, s1, p1, dt]
        if not self._pair(tid, th, kink):
            th.kinks.append(kink)
        th.kinks[:] = [k for k in th.kinks if t1 - k[0] <= c.keep]

    def _pair(self, tid: int, th: _Thing, kink) -> bool:
        """Pair an impact with another thing's at the same moment and place,
        and record the momentum they exchanged: m_a dv_a = -m_b dv_b along
        the impulse's direction n, so log(m_b / m_a) = log(-(dv_a . n) /
        (dv_b . n)), with n the direction of dv_b - dv_a."""
        c = self.cfg
        t1, d1, s1, p1, dt = kink
        best = None
        for oid, ot in self.things.items():
            if oid == tid:
                continue
            for k in ot.kinks:
                if abs(k[0] - t1) > c.pair_dt * max(dt, k[4]) + 1e-9:
                    continue
                dist = float(np.linalg.norm(k[3] - p1))
                reach = (c.pair_reach * (th.extent + ot.extent) + 0.05
                         if th.extent is not None and ot.extent is not None else c.pair_dist)
                if dist > reach:
                    continue
                if best is None or abs(k[0] - t1) < abs(best[2][0] - t1):
                    best = (oid, ot, k)
        if best is None:
            return False
        oid, ot, k = best
        da, sa, db, sb = d1, s1, k[1], k[2]
        n = db - da
        n = n / max(float(np.linalg.norm(n)), 1e-12)
        pa, pb = float(da @ n), float(db @ n)
        cos = -float(da @ db) / max(float(np.linalg.norm(da) * np.linalg.norm(db)), 1e-12)
        ot.kinks.remove(k)
        if not (pa < 0 < pb) or cos < c.exchange_cos:
            return True             # paired, but not an exchange between these two alone
        lr = float(np.log(-pa / pb))                   # log(m_b / m_a)
        s = float(np.sqrt((np.sqrt(np.sum((sa * n) ** 2)) / -pa) ** 2 + (np.sqrt(np.sum((sb * n) ** 2)) / pb) ** 2))
        s = max(s, 1e-3)
        t = 0.5 * (t1 + k[0])
        th.exchanges.append((oid, -lr, s, t))         # this thing is a
        ot.exchanges.append((tid, lr, s, t))
        return True

    def mass_of(self, tid: int) -> dict | None:
        """The thing's mass where an exchange revealed it, as a log: absolute
        (log kg, `ref` None) where its partner's mass is told, else relative
        to the partner it is best known against (`ref` that partner's id);
        exchanges with one reference combine by their inverse variances."""
        th = self.things.get(tid)
        if th is None or not th.exchanges:
            return None
        absolute = [(lr + np.log(self.told_mass[o]), s) for o, lr, s, _ in th.exchanges if o in self.told_mass]
        if absolute:
            v, s = _combine([a for a, _ in absolute], [b for _, b in absolute])
            return {"value": v, "sd": s, "ref": None}
        by = {}
        for o, lr, s, _ in th.exchanges:
            by.setdefault(o, []).append((lr, s))
        best = None
        for o, obs in by.items():
            v, s = _combine([a for a, _ in obs], [b for _, b in obs])
            if best is None or s < best[2]:
                best = (o, v, s)
        return {"value": best[1], "sd": best[2], "ref": best[0]}

    # ------------------------------------------------------------- bounces
    def _find_impact(self, th: _Thing) -> None:
        """Examine the sample bounce_samples back from the newest: is it the
        lowest point of a rebound? Each sample is examined once."""
        c = self.cfg
        n = len(th.t)
        m = n - 1 - c.bounce_samples
        if m < c.bounce_samples:
            return
        ts = np.fromiter(th.t, float)
        if ts[m] <= th.checked:
            return
        th.checked = ts[m]
        xs = np.array(th.x)
        h = xs @ self.up
        if not (h[m] <= h[m - 1] and h[m] <= h[m + 1]):
            return
        if th.impacts and ts[m] - th.impacts[-1] < c.bounce_samples * float(np.median(np.diff(ts))):
            return
        lo = ts[m] - c.bounce_arc
        before = np.where((ts >= lo) & (np.arange(n) < m))[0]
        if th.impacts:
            before = before[ts[before] > th.impacts[-1] + 1e-9]
        after = np.arange(m + 1, n)
        if len(before) < c.bounce_samples or len(after) < c.bounce_samples:
            return
        t0 = ts[m]
        pb, vb, spb, svb, rb = _line_known_g(ts[before], xs[before], self.g, t0, c.sigma_floor)
        pa, va, spa, sva, ra = _line_known_g(ts[after], xs[after], self.g, t0, c.sigma_floor)
        # each arc must be free flight: its fit within a few noise levels
        sdl = list(th.sd)
        noise = max(c.sigma_floor, _mean_sd(sdl, before), _mean_sd(sdl, after))
        if (rb @ np.ones(3)) / 3 > 3 * noise or (ra @ np.ones(3)) / 3 > 3 * noise:
            return
        # ... and each side must rise or fall: a thing resting or gliding on
        # a support fits a short "arc" too (c_8c found e claimed at rest)
        if np.ptp(h[before]) < 5 * noise or np.ptp(h[after]) < 5 * noise:
            return
        # impact time where the two arcs meet along up (same curvature, so linear)
        hb, ha = pb @ self.up, pa @ self.up
        vbu, vau = vb @ self.up, va @ self.up
        if vbu - vau == 0:
            return
        dt = (ha - hb) / (vbu - vau)
        if abs(dt) > 1.5 * (ts[m + 1] - ts[m - 1]):
            return
        g_up = self.g @ self.up                       # -|g|
        v_in = vbu + g_up * dt
        v_out = vau + g_up * dt
        if v_in > -c.bounce_min_speed or v_out <= 0:
            return
        e = -v_out / v_in
        s_in = np.sqrt(np.sum((svb * self.up) ** 2))
        s_out = np.sqrt(np.sum((sva * self.up) ** 2))
        e_sd = float(np.sqrt((s_out / v_in) ** 2 + (v_out * s_in / v_in ** 2) ** 2))
        if c.correction is not None:
            e = e + float(c.correction({"e": e, "v_in": -v_in, "v_out": v_out}))
        th.impacts.append(t0 + dt)
        th.contact_h.append(float(hb + vbu * dt + 0.5 * g_up * dt * dt))
        th.e_obs.append((float(e), max(e_sd, 1e-3)))

    # ------------------------------------------------------------- properties
    def properties(self, tid: int) -> dict:
        """What behaviour has revealed of the thing (a slide is recorded when
        the thing's mode is worked out, at each `forecast`): the message's
        properties and, where an exchange revealed it, `mass` -- {"value":
        log mass, "sd", "ref": None for kg, else the id it is relative to}
        (contract c0-2's `mass`; `forecast` carries it too)."""
        out = self.properties_of(self.things[tid])
        m = self.mass_of(tid)
        if m is not None:
            out["mass"] = m
        return out

    @staticmethod
    def properties_of(th: _Thing) -> dict:
        out = {}
        if th.e_obs:
            v, s = _combine([e for e, _ in th.e_obs], [s for _, s in th.e_obs])
            out["restitution"] = {"value": v, "sd": s}
        if th.slides:
            mu, smu = _combine([r[0] for r in th.slides], [r[1] for r in th.slides])
            last = th.slides[-1]
            out["friction_summary"] = {"value": [mu, float(last[2]), float(sum(r[4] for r in th.slides))],
                                       "sd": [smu, last[3], 0.0]}
        return out

    # ------------------------------------------------------------- forecast
    def forecast(self, tid: int, t: float | None = None) -> dict:
        """The thing's forecast fields at message time t (default: its last
        sighting): {"forecast", "forecast_sd", "properties", "mode"}."""
        th = self.things[tid]
        # only the recent past is fitted: the windows and the noise's second
        n = len(th.t)
        span = max(self.cfg.window_a, self.cfg.window_v, self.cfg.noise_window)
        k = n - 1
        while k > 0 and th.t[-1] - th.t[k - 1] <= span + 1e-9:
            k -= 1
        ts = np.fromiter((th.t[i] for i in range(k, n)), float, n - k)
        xs = np.array([th.x[i] for i in range(k, n)])
        sdl = [th.sd[i] for i in range(k, n)]
        t_now = ts[-1] if t is None else float(t)
        mode, state = self._mode(th, ts, xs, sdl)
        props = self.properties_of(th)
        fc, fsd = {}, {}
        for h in self.horizons:
            tau = t_now - ts[-1] + h
            p, s = self._roll(th, mode, state, tau, props)
            fc[f"{h}"] = [float(v) for v in p]
            fsd[f"{h}"] = [float(v) for v in s]
        m = self.mass_of(tid)                       # contract c0-2's mass, beside what the roll-out uses
        return {"forecast": fc, "forecast_sd": fsd, "properties": props if m is None else dict(props, mass=m),
                "mode": mode}

    def _mode(self, th: _Thing, ts: np.ndarray, xs: np.ndarray, sdl: list):
        c = self.cfg
        t_last = ts[-1]
        if len(ts) == 1:
            return "unknown", {"p": xs[-1], "v": np.zeros(3), "sp": np.full(3, c.sigma_floor), "sv": np.zeros(3)}
        since = th.impacts[-1] if th.impacts else -np.inf
        # the line fit: place and velocity now
        sel_v = (ts >= t_last - c.window_v - 1e-9) & (ts > since)
        if sel_v.sum() < 2:
            sel_v = np.zeros(len(ts), bool); sel_v[-2:] = True
        noise = max(c.sigma_floor, _mean_sd(sdl, np.where(sel_v)[0]), _noise(xs))
        if c.trim:
            sel_v = _trimmed(ts, xs, sel_v, 1, 2, noise, c.trim_k)
        sdv = _sds(sdl, sel_v)
        coef, csd, _ = _polyfit(ts[sel_v], xs[sel_v], 1, t_last, noise, sdv)
        base = {"p": coef[0], "v": coef[1], "sp": csd[0], "sv": csd[1]}
        if not c.physics:
            return "moving", base
        # the quadratic fit: what kind of motion
        sel_a = (ts >= t_last - c.window_a - 1e-9) & (ts > since)
        speed = float(np.linalg.norm(base["v"]))
        if c.trim and sel_a.sum() > c.min_samples_a:
            sel_a = _trimmed(ts, xs, sel_a, 2, c.min_samples_a, noise, c.trim_k)
        if sel_a.sum() >= c.min_samples_a:
            sda = _sds(sdl, sel_a)
            q, qsd, _ = _polyfit(ts[sel_a], xs[sel_a], 2, t_last, noise, sda)
            a = 2 * q[2]
            a_sd = 2 * qsd[2]
            a_mag = float(np.linalg.norm(a))
            # significant along its own direction
            a_dir = a / max(a_mag, 1e-12)
            a_sig = a_mag > c.signif * float(np.sqrt(np.sum((a_sd * a_dir) ** 2)))
            # free flight
            span_a = float(ts[sel_a][-1] - ts[sel_a][0])
            untold_ok = not c.flight_needs_gravity and span_a >= c.flight_span - 1e-9
            if (c.ballistic and a_sig and (self.g is not None or untold_ok)
                    and c.ballistic_band[0] * G0 <= a_mag <= c.ballistic_band[1] * G0):
                ok = True
                if self.g is not None:
                    cosang = float(a @ self.g) / (a_mag * self.gmag)
                    ok = cosang >= np.cos(np.radians(c.ballistic_angle))
                if ok:
                    g = self.g if self.g is not None else a / a_mag * G0
                    p, v, sp, sv, _ = _line_known_g(ts[sel_a], xs[sel_a], g, t_last, noise)
                    return "ballistic", {"p": p, "v": v, "sp": sp, "sv": sv, "g": g}
            # a slide to rest
            if c.sliding and a_sig and speed > c.rest_speed:
                vhat = q[1] / max(np.linalg.norm(q[1]), 1e-9)
                if self.up is not None:
                    v_up = float(q[1] @ self.up)
                    a_up = float(a @ self.up)
                    vh = q[1] - v_up * self.up
                    ah = a - a_up * self.up
                    vh_n = float(np.linalg.norm(vh))
                    if vh_n > c.rest_speed:
                        u = vh / vh_n
                        a_par = float(ah @ u)
                        a_perp = float(np.linalg.norm(ah - a_par * u))
                        if (abs(v_up) < c.slide_up_speed and abs(a_up) < 0.25 * G0 and a_par < 0
                                and -a_par < c.slide_max_g * self.gmag and a_perp < 0.5 * -a_par):
                            mu = -a_par / self.gmag
                            mu_sd = float(np.sqrt(np.sum((a_sd * u) ** 2))) / self.gmag
                            sp_sd = float(np.sqrt(np.sum((qsd[1] * u) ** 2)))
                            rec = (mu, max(mu_sd, 1e-3), vh_n, sp_sd, int(sel_a.sum()), t_last)
                            # one record a slide: a later look at the same slide replaces it
                            if th.slides and t_last - th.slides[-1][5] <= c.window_a:
                                if t_last > th.slides[-1][5]:
                                    th.slides[-1] = rec
                            else:
                                th.slides.append(rec)
                            del th.slides[:-8]
                            return "sliding", {"p": q[0], "v": vh, "sp": qsd[0], "sv": qsd[1], "decel": -a_par,
                                               "u": u}
                else:
                    cosv = float(a @ vhat) / max(a_mag, 1e-9)
                    if cosv < c.decel_cos and a_mag < c.ballistic_band[0] * G0:
                        return "decelerating", {"p": q[0], "v": q[1], "sp": qsd[0], "sv": qsd[1],
                                                "decel": a_mag, "u": vhat}
        # moving along its support after a slide showed its friction: the
        # revealed coefficient forecasts the stop before this slide shows it
        if (c.sliding and self.up is not None and th.slides and speed > c.rest_speed
                and t_last - th.slides[-1][5] > c.window_a):
            v_up = float(base["v"] @ self.up)
            vh = base["v"] - v_up * self.up
            vh_n = float(np.linalg.norm(vh))
            if abs(v_up) < c.slide_up_speed and vh_n > c.rest_speed:
                mu = self.properties_of(th)["friction_summary"]["value"][0]
                return "sliding_known", {"p": base["p"], "v": vh, "sp": base["sp"], "sv": base["sv"],
                                         "decel": mu * self.gmag, "u": vh / vh_n}
        if c.snap_rest and speed < max(c.rest_speed, c.rest_k * float(np.linalg.norm(base["sv"]))):
            return "rest", {"p": base["p"], "v": np.zeros(3), "sp": base["sp"], "sv": base["sv"]}
        return "moving", base

    def _roll(self, th: _Thing, mode: str, st: dict, tau: float, props: dict):
        c = self.cfg
        q = c.q.get(mode, 3.0)
        sd = np.sqrt(st["sp"] ** 2 + (tau * st["sv"]) ** 2 + (0.5 * q * tau * tau) ** 2)
        if mode == "ballistic":
            return self._flight(th, st, tau, props), sd
        if mode in ("sliding", "sliding_known", "decelerating"):
            v = float(np.linalg.norm(st["v"]))
            a = st["decel"]
            t_stop = v / a
            s = v * tau - 0.5 * a * tau * tau if tau < t_stop else v * v / (2 * a)
            return st["p"] + s * st["u"], sd
        return st["p"] + st["v"] * tau, sd

    def _flight(self, th: _Thing, st: dict, tau: float, props: dict) -> np.ndarray:
        """Free flight from st, rebounding off the thing's contact height
        (where a bounce showed it, or the floor plus its extent) at e times
        the arrival speed."""
        g = st["g"]
        p, v = st["p"].copy(), st["v"].copy()
        contact = None
        if self.up is not None and self.cfg.bounce:
            if th.contact_h:
                contact = th.contact_h[-1]
            elif self.floor is not None:
                contact = self.floor + (th.extent or 0.0)
        if contact is None:
            return p + v * tau + 0.5 * g * tau * tau
        e = props.get("restitution", {}).get("value", self.cfg.e_prior[0])
        up, gu = self.up, float(g @ self.up)
        left = tau
        for _ in range(50):
            h, vu = float(p @ up) - contact, float(v @ up)
            # time to reach contact: h + vu t + gu t^2 / 2 = 0, the later root
            disc = vu * vu - 2 * gu * h
            t_hit = (-vu - np.sqrt(max(disc, 0.0))) / gu if gu != 0 else np.inf
            if not (t_hit > 1e-9) or t_hit >= left:
                return p + v * left + 0.5 * g * left * left
            p = p + v * t_hit + 0.5 * g * t_hit * t_hit
            v = v + g * t_hit
            vn = float(v @ up)
            v = v - vn * up - e * vn * up
            left -= t_hit
            if -e * vn < 0.05:
                v = v - float(v @ up) * up
                return p + v * left
        return p


# --------------------------------------------------------------------------- helpers

def _mean_sd(sdl, idx) -> float:
    vals = [float(np.mean(sdl[i])) for i in idx if sdl[i] is not None]
    return float(np.mean(vals)) if vals else 0.0


def _sds(sdl, sel: np.ndarray):
    sds = [sdl[i] for i in np.where(sel)[0]]
    if any(s is None for s in sds):
        return None
    return np.array(sds)


def _combine(vals, sds) -> tuple[float, float]:
    w = 1.0 / np.square(np.asarray(sds, float))
    v = float(np.sum(w * np.asarray(vals, float)) / np.sum(w))
    return v, float(1.0 / np.sqrt(np.sum(w)))


def forecast_from(ts, xs, horizons=HORIZONS, cfg: Config | None = None, gravity=None,
                  floor: float | None = None) -> dict:
    """The forecast of one track given as arrays (times, (n, 3) world
    places), from its last sample: {"0.1": place, ...}, plus "mode"."""
    ps = PhysicsState(gravity=gravity, floor=floor, cfg=cfg, horizons=horizons)
    for t, x in zip(ts, xs):
        ps.observe(0, float(t), x)
    out = ps.forecast(0)
    res = {k: np.asarray(v) for k, v in out["forecast"].items()}
    res["mode"] = out["mode"]
    res["sd"] = {k: np.asarray(v) for k, v in out["forecast_sd"].items()}
    return res


def cost(n_things: int = 20, n_ticks: int = 300, hz: float = 30.0, seed: int = 0, cfg: Config | None = None,
         gravity_told: bool = True) -> dict:
    """Seconds a tick for `n_things` things, each observed and forecast
    every tick, on this machine's one thread: the part's cost per tick."""
    rng = np.random.default_rng(seed)
    ps = PhysicsState(gravity=np.array([0, 0, -G0]) if gravity_told else None, cfg=cfg)
    v = rng.normal(0, 1, (n_things, 3))
    x0 = rng.normal(0, 1, (n_things, 3))
    times = []
    for k in range(n_ticks):
        t = k / hz
        t0 = time.perf_counter()
        for i in range(n_things):
            ps.observe(i, t, x0[i] + v[i] * t + rng.normal(0, 0.003, 3))
            ps.forecast(i)
        times.append(time.perf_counter() - t0)
    a = np.array(times[n_ticks // 10:])
    return {"things": n_things, "hz": hz, "gravity_told": gravity_told, "median_ms": float(np.median(a) * 1e3),
            "p95_ms": float(np.percentile(a, 95) * 1e3), "per_thing_us": float(np.median(a) / n_things * 1e6)}


__all__ = ["Config", "PhysicsState", "forecast_from", "cost", "HORIZONS", "SUMMARY_LEN", "replace"]
