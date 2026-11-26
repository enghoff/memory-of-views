"""The skeleton (phase C, step C-1; docs/phase-c-outline.md, section 3): one
causal loop at the camera's own resolution and frame rate, camera frames
in, one message a frame out. Parts are wired in, none improved; what this
module adds is the wiring, the draft message, the schedule of the two
paths, and the clock that measures each part's cost on the device it runs
on.

**The two paths.** Every frame runs the *fast path*: the camera's pose (the
latest the pose source has published), its motion since the last frame,
each thing's place carried to the frame's time and its forecast, and the
message. Every `heavy_every`-th frame also runs the *heavy path*: depth,
the metric scale of the pose, the segmenter prompted at the places the state
predicts (and discovery on keyframes), each mask lifted to a 3D detection,
the tracks' update (`tracks3d`), and the map's fusion (`map3d`) with the
people's masks as its mover input. Run offline here, each frame is
processed before the next (offline-causal: nothing reads a later frame, and
nothing is dropped for lateness), every part's wall time is recorded, and
what the two paths would do in real time on the device -- both latencies of
the outline's section 7 -- is worked out afterwards from those times
(`timeline`), so accuracy never depends on the machine.

**Prompting from the state** (the prompt-source study and its review: no
off-the-shelf box source finds small things well). Before the heavy path's
segmentation each track is carried to the tick (tracks3d's own prediction),
its predicted place projected into the frame with its extent -- to each
side, the median over its recent sightings of its mask's bounding box
(`_prompt_box`, two repairs after C-5's freeze) -- grown by
`prompt_grow`, and that box prompts the segmenter; a hidden track is
prompted too, which is how it is found again. *Discovery*, on keyframes
only (every `keyframe_every`-th heavy frame, and any heavy frame while no
track is known): the person segmenter's people, then a grid of point
prompts, each kept where no mask already covers it.

**Identity** (C-5's first repair, 7 November; tests/test_loop_identity.py).
A mask made by prompting at a track's predicted place *claims* that track:
it is that track's sighting if it passes the track's own place and look
gates (tracks3d's association gates), and nobody's otherwise -- never
another track's, never a birth. Prompted masks that are one thing (IoU at
least `same_iou`) keep only the least costly claim; the others' tracks are
unseen that tick and none is deleted for it (a thing in its container, or
a twin behind its twin, shares a mask with another without being it;
Codex's review of 7 November, point 1). Discovery looks only where no
accepted claim lies, nor a refused one at its prompter's place whose
prompter was seen within `odd_look_ticks` heavy ticks (the thing with an
odd look, not found again as a new one; after that it may be); discovered
masks are associated with the tracks no claim took, and only those left
over are born. C-1's runs, before this, bred a new track from
every prompt that landed off its thing -- most often a hidden thing's prompt
landing on its neighbour -- and hit the 64-track cap on every recording,
57% of prompted masks paired with another identity
(experiments/c5_identity.py, runs/c5/identity_diag). *Not handled:* a
re-estimated metric scale leaves the tracks' places at the scale they were
lifted at (a rescaling of the tracks alone has no consistent meaning while
detections mix scaled translation with metric depth and the map is left as
it is; Codex, point 3); the scale settles within the first second on the
recordings read.

**The hidden-thing state** (C-5; percept/system/hidden.py, docs/hidden-state.md;
tests/test_loop_hidden.py). With `state="hidden"` (the default) the state is
the sole authority for a track's visibility, its place while unseen and its
carrier: P4's rules are off (no map-free test, no takeover), and each heavy
tick the state's hypotheses for every unseen thing are carried to the tick
and each is prompted; a claim is costed against the hypothesis that
prompted it, a track keeps its least costly passing claim, and a mask that
is the thing's occluder's is never the thing's until it returns (rule 5,
on claims and discovered masks alike). An unseen thing's carried state in
tracks3d is its hypothesis (the matched one on a sighting, else the
published one), the place gate of a thing unseen over a second is widened
and its gallery of looks read on every route. After the commit the state
is told the tick's sightings (with depth and pose for its extents) and
judges the rest on a tick with a pose and a scale; the tracks it ends are
ended. The physics part (C-8's PhysicsState) observes each sighting,
restarts a thing seen again and gives a seen thing's forecast; an unseen
one's is its carrier's forecast displacement or its own coasting. The
message's `visibility`, `moves_with` ("on" a supporter, "in" an encloser),
`place` while unseen, `forecast` and `forecast_sd` come from these.
`state="p4"` keeps the skeleton's rules for reproducing runs made before.
`fixed_scale` takes a pose already in metres (odometry) without the
parallax scale; with it, `depth_rescale` runs the parallax fit the other
way, finding the depth source's metres per true metre against the metric
pose and dividing the depth by it (`DepthRescale`, C-5's route P);
`births` hands a reader's own detections in as new tracks;
`fork` continues a copy of the whole state with other parts.

**Pose and scale.** The pose source publishes a camera-to-world pose in its
own units (a monocular tracker's are scale-free). The scale part puts it in
metres from metric depth by parallax (the causal-scale study's E2, here on
the heavy path's frames: for a pair of heavy frames a few frames apart, the
scale g that makes the tracker's relative pose carry the earlier frame's
depth onto the measured optical flow; the running median of the accepted
pairs). Until a first pair is accepted there is no scale, and no thing is
lifted and nothing fused (counted); the study found E2 right to its depth
model's 6-14% only where the tracker is steady and the camera moves, and
this does not improve it.

**The message** is contract `c0-2` (`percept/system/message.py`, proposed
in docs/phase-c-bars.md and frozen at Gate C0; C-1 published the draft
`c1-draft-1`), one JSON-ready dict a frame, every message checked against
it in the tests. What the skeleton fills: `ego` (the pose source's status
mapped to ok, lost or none; `c2w` in metres once the scale is known, else
the tracker's units; `delta`; `scale`; `pose_age_s`); per thing `id`,
`kind` (person or thing, from what discovered it), `place` and `place_sd`
(world, carried to `t`), `velocity` and `velocity_sd` (metres a second,
from the track's filter), `extent` (radius), `visibility` (seen; hidden --
expected but not seen at the last heavy frame; or gone -- tracks3d's
unknown), `since_seen_s`, and `forecast` at +0.1, +0.3 and +1.0 s at
constant velocity; `map`'s size and fused frames; `state_frame` and its
age. Everything else is its part's null until that part is built: a
thing's `extent_sd`, `moves_with` (C-5), `forecast_sd`, `properties`
(C-8), `self_moved` and `changed` (C-6), `self_propelled` (C-9) and
`surprise` (C-10); the picture's `self_moved` (C-6), `change` (C-6, C-7),
`surprise` (C-10) and `look_next` (later).

Parts are passed in (duck-typed; `percept/system/loop_parts.py` holds the
integrated ones, tests use fakes):

- pose: `pose(j) -> (status, c2w or None, from_frame)`, `charged_ms(j)`:
  the pose source's cost for frame j when it is charged rather than timed
  here (a causal log replayed), else None;
- depth: `depth(rgb) -> (H, W) metres`;
- seg: `encode(rgb)`, `boxes(xyxy (n, 4)) -> (masks (n, H, W) bool,
  scores (n,))`, `points((n, 2)) -> (masks, scores)`, `looks(masks) -> (n, d)`;
- people (optional): `people(rgb) -> boxes (n, 4)`.

Every GPU part's time is taken with the device synchronised (`sync`).

**Memory is bounded by design, not by the recording's length** (a
real-time system runs for hours; C-1c's fault, 6 November): the loop holds
the tracks (at most `max_tracks`, each with a bounded history: tracks3d),
the scale's buffer of recent heavy frames and its accepted values as counts
of distinct values (the parallax search returns one of a fixed grid's), the
frames of only the ticks a live track still refers to, the kinds of only the
live tracks, and the map -- which grows with the space seen, not with time.
Each frame's record (`row`: costs and counts) goes to `row_sink` when one is
given and is not kept; without one it is kept in `rows`, for short offline
runs and tests. `held()` says how much of each the loop holds. The
segmenter's device memory is bounded in its part (loop_parts.Sam2Prompted).
"""

from __future__ import annotations

import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from percept.system import hidden as HD
from percept.system.map3d import Map3D
from percept.system.message import MESSAGE_VERSION, STATUS
from percept.system.physics_state import PhysicsState
from percept.system.tracks3d import Detection3, Tracks3D
HORIZONS_S = (0.1, 0.3, 1.0)
G0 = 9.81
AGENCY_S = 4.0                    # AGENT-1's history: a track's sightings over the last this many seconds
PARTS = ("pose", "predict", "publish", "depth", "scale", "seg_encode", "seg_prompted", "people", "seg_discover",
         "looks", "lift", "tracks", "map", "hidden", "physics")
FAST = ("pose", "predict", "publish")


@dataclass
class Settings:
    """The loop's settings; every one declared, none fitted."""
    rate_hz: float = 30.0                 # the camera's frame rate
    heavy_every: int = 2                  # the heavy path on every 2nd frame: 15 a second at 30
    keyframe_every: int = 15              # discovery on every 15th heavy frame: once a second at 15
    max_prompts: int = 48                 # tracks prompted a heavy frame, nearest first
    prompt_grow: float = 1.5              # a predicted box's growth for the place's uncertainty
    prompt_refine: bool = True            # each prompted mask decoded again in its own bounding box (`refine`)
    size_n: int = 20                      # a prompt's box sized from the median extent of this many sightings
    prompt_point: bool = True             # a track whose prompts all failed asked again: the box and a point at
                                          #   its projected place (repair after C-5's freeze, `_second_chance`)
    prompt_score: float = 0.5             # a prompted mask kept from this predicted quality
    grid: tuple = (12, 9)                 # discovery's point prompts across and down
    discover_score: float = 0.80          # a discovered mask kept from this predicted quality
    min_area: float = 0.0005              # a mask's share of the picture, least and most
    max_area: float = 0.25
    covered: float = 0.5                  # a discovered mask dropped when this share lies under masks already made
    person_score: float = 0.5
    min_depth_px: int = 20                # a mask lifted only with this many pixels of depth
    depth_sd_rel: float = 0.05            # a detection's place sd: this share of its range, and
    place_sd_floor: float = 0.03          #   at least this many metres
    accel_mps2: float = 3.0               # tracks3d's white acceleration, metres a second squared
    speed_sd0_mps: float = 1.0            # a newborn track's speed spread
    max_tracks: int = 64
    same_iou: float = 0.6                 # two prompted masks this alike are one thing
    odd_look_ticks: int = 3               # a refused claim keeps discovery off its place while its track was seen this recently
    voxel: float = 0.05                   # map3d's voxel, metres
    fuse_every: int = 1                   # map fusion on every heavy frame
    scale_offsets: tuple = (3, 6, 9, 12)  # frames between a scale pair's two frames (the study's, at 12 the largest)
    scale_gate_px: float = 0.5            # a pair accepted when translation improves the flow's median error by this
    scale_min_px: int = 800
    scale_max_px: int = 6000
    fixed_scale: float | None = None      # a pose already metric (odometry): the scale fixed, parallax not run
    depth_rescale: bool = False           # with fixed_scale: the parallax fit run the other way gives the depth
                                          #   source's metres per true metre, and the depth is divided by it
    depth_rescale_pairs: int = 12         #   (DepthRescale) 1 until this many pairs are accepted,
    depth_rescale_step: float = 0.005     #   then toward their running median by at most this in log a frame
    look_width: float = 0.1               # tracks3d's look kernel (C-5's L fits it once, on calibration scenes)
    state: str = "hidden"                 # "hidden": C-5's state (hidden.py) the authority for the unseen;
                                          #   "p4": the skeleton's P4 rules, for reproducing runs made before it
    hidden: HD.Settings = field(default_factory=HD.Settings)   # the state's constants and arms


@dataclass
class Clock:
    """Each part's wall time per frame, milliseconds, the device synchronised
    before and after a part marked GPU."""
    sync: object = None
    frame: dict = field(default_factory=dict)

    @contextmanager
    def part(self, name: str, gpu: bool = False):
        if gpu and self.sync:
            self.sync()
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if gpu and self.sync:
                self.sync()
            self.frame[name] = self.frame.get(name, 0.0) + 1000 * (time.perf_counter() - t0)


# -- geometry ------------------------------------------------------------------------------------------

def project(K: np.ndarray, w2c: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points (n, 3) -> pixels (n, 2) and depths (n,)."""
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = K[0, 0] * Xc[:, 0] / zs + K[0, 2]
    v = K[1, 1] * Xc[:, 1] / zs + K[1, 2]
    return np.stack([u, v], 1), z


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """Two masks' IoU on every fourth pixel (as the claims' own test)."""
    a, b = a[::4, ::4], b[::4, ::4]
    u = int((a | b).sum())
    return float((a & b).sum() / u) if u else 0.0


def rigid(c2w) -> np.ndarray:
    """A pose with its rotation block made the nearest rotation (a source
    that logs a similarity carries its scale there); the translation is
    kept in the source's units. Exact for a pose that is already rigid."""
    M = np.array(c2w, float)
    R = M[:3, :3]
    if np.abs(R.T @ R - np.eye(3)).max() > 1e-6 or abs(np.linalg.det(R) - 1) > 1e-6:
        U, _, Vt = np.linalg.svd(R)
        D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
        M[:3, :3] = U @ D @ Vt
    M[3] = (0.0, 0.0, 0.0, 1.0)
    return M


def metric(c2w: np.ndarray, g: float) -> np.ndarray:
    """A pose in the tracker's units carried to metres: its translation times g."""
    M = np.array(c2w, float)
    M[:3, 3] *= g
    return M


def prompt_box(K, w2c, place, radius, size, grow) -> np.ndarray | None:
    """A predicted place and extent as a box in the picture, or None out of view."""
    W, H = size
    uv, z = project(K, w2c, np.asarray(place, float)[None])
    z = float(z[0])
    if z < 0.1:
        return None
    r = grow * K[0, 0] * max(float(radius), 0.05) / z
    u, v = uv[0]
    box = np.array([u - r, v - r, u + r, v + r])
    if box[2] < 0 or box[3] < 0 or box[0] >= W or box[1] >= H:
        return None
    return np.clip(box, 0, [W - 1, H - 1, W - 1, H - 1])


def refine(seg, masks: np.ndarray, scores: np.ndarray, size) -> tuple[np.ndarray, np.ndarray]:
    """Each non-empty prompted mask decoded again with its own bounding box
    as the prompt, so that a mask's size follows the thing's, not the box's
    (a repair after C-5's freeze, tests/test_loop_prompt_size.py). SAM 2.1's
    image predictor returns a mask that grows with its box -- on a 485-pixel
    ball, boxes 1.0, 1.5, 2.0 and 3.0 times its radius gave 511, 586, 726
    and 4732 pixels -- and the predicted box is sized from the track's
    radius, which comes from the masks: without this the radius grew each
    tick until the mask was the floor. An empty mask is kept as it was."""
    W, H = size
    masks, scores = np.asarray(masks, bool), np.asarray(scores, float)
    idx = [i for i in range(len(masks)) if masks[i].any()]
    if not idx:
        return masks, scores
    boxes = []
    for i in idx:
        v, u = np.nonzero(masks[i])
        boxes.append([u.min(), v.min(), min(u.max() + 1, W - 1), min(v.max() + 1, H - 1)])
    m2, s2 = seg.boxes(np.asarray(boxes, float))
    masks, scores = masks.copy(), scores.copy()
    for n, i in enumerate(idx):
        masks[i], scores[i] = m2[n], s2[n]
    return masks, scores


def lift(mask: np.ndarray, depth: np.ndarray, K: np.ndarray, c2w_m: np.ndarray, s: Settings):
    """A mask and metric depth -> (place, cov, radius) in the world, or None:
    the median of the mask's back-projected points over the pixels with depth
    between the mask's own 25th and 75th percentiles of range (so a mask that
    spills onto the background does not drag the place), its extent from the
    mask's area at that range."""
    v, u = np.nonzero(mask & (depth > 0))
    if len(v) < s.min_depth_px:
        return None
    d = depth[v, u]
    lo, hi = np.percentile(d, [25, 75])
    keep = (d >= lo) & (d <= hi)
    v, u, d = v[keep], u[keep], d[keep]
    if len(v) < 3:
        return None
    Xc = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * d, (v + 0.5 - K[1, 2]) / K[1, 1] * d, d], 1)
    pc = np.median(Xc, 0)
    rng = float(np.linalg.norm(pc))
    radius = 0.5 * np.sqrt(mask.sum() / np.pi) * 2 / K[0, 0] * pc[2]
    place = c2w_m[:3, :3] @ pc + c2w_m[:3, 3]
    sd = max(s.place_sd_floor, s.depth_sd_rel * rng)
    return place, np.eye(3) * sd ** 2, float(radius)


# -- the scale (the causal-scale study's E2, on the heavy frames) ------------------------------------------

class ParallaxScale:
    """Metres a unit of the tracker's translation, by parallax between heavy
    frames (module docstring). `observe(j, grey, depth, c2w)` takes a heavy
    frame (grey at half resolution, metric depth at full, the tracker's pose
    or None) and returns the running estimate or None. The accepted values
    are kept as counts of each distinct value: a pair's scale is a point of
    the search's grid (at most 61 x 21 values), so the median over every
    pair accepted is held in bounded memory, exactly."""

    def __init__(self, K: np.ndarray, s: Settings):
        self.K, self.s = np.asarray(K, float), s
        self.Kh = self.K.copy()
        self.Kh[:2] *= 0.5
        self.buf: list = []
        self.counts: Counter = Counter()             # log g -> pairs accepted at that value
        self.accepted = 0
        self.pairs = 0

    @property
    def g(self) -> float | None:
        """The median of every accepted pair's log g (as np.median: the mean
        of the middle two when their number is even), carried to g."""
        if not self.accepted:
            return None
        vals = sorted(self.counts)
        cum = np.cumsum([self.counts[v] for v in vals])
        n = self.accepted
        lo = vals[int(np.searchsorted(cum, (n - 1) // 2, side="right"))]
        hi = vals[int(np.searchsorted(cum, n // 2, side="right"))]
        return float(np.exp((lo + hi) / 2 if lo != hi else lo))

    def observe(self, j: int, grey: np.ndarray, depth: np.ndarray, c2w) -> float | None:
        import cv2
        if c2w is not None:
            for (i, gi, di, ci) in self.buf:
                if j - i in self.s.scale_offsets:
                    g = self._pair(gi, di, ci, grey, c2w)
                    self.pairs += 1
                    if g is not None:
                        self.counts[float(np.log(g))] += 1
                        self.accepted += 1
            dh = cv2.resize(depth.astype(np.float32), (grey.shape[1], grey.shape[0]), interpolation=cv2.INTER_NEAREST)
            self.buf.append((j, grey, dh, np.asarray(c2w, float)))
            self.buf = [b for b in self.buf if j - b[0] < max(self.s.scale_offsets)]
        return self.g

    def _pair(self, gi, di, ci, gk, ck) -> float | None:
        import cv2
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        fw = dis.calc(gi, gk, None)
        bw = dis.calc(gk, gi, None)
        H, W = gi.shape
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        xb = np.clip(np.rint(x + fw[..., 0]), 0, W - 1).astype(int)
        yb = np.clip(np.rint(y + fw[..., 1]), 0, H - 1).astype(int)
        fb = np.hypot(fw[..., 0] + bw[yb, xb, 0], fw[..., 1] + bw[yb, xb, 1])
        ok = (fb < 1.0) & (di >= 0.3)
        idx = np.flatnonzero(ok)
        if len(idx) < self.s.scale_min_px:
            return None
        if len(idx) > self.s.scale_max_px:
            idx = np.random.default_rng(0).choice(idx, self.s.scale_max_px, replace=False)
        yy, xx = np.unravel_index(idx, (H, W))
        d = di[yy, xx]
        K = self.Kh
        Xi = np.stack([(xx + 0.5 - K[0, 2]) / K[0, 0] * d, (yy + 0.5 - K[1, 2]) / K[1, 1] * d, d], 1)
        T = np.linalg.inv(ck) @ ci                      # camera i -> camera k, translation in the tracker's units
        R, t = T[:3, :3], T[:3, 3]
        RX = Xi @ R.T
        meas = np.stack([xx + fw[yy, xx, 0], yy + fw[yy, xx, 1]], 1)

        def err(g):
            Xk = RX + g * t
            z = np.maximum(Xk[:, 2], 1e-6)
            p = np.stack([K[0, 0] * Xk[:, 0] / z + K[0, 2] - 0.5, K[1, 1] * Xk[:, 1] / z + K[1, 2] - 0.5], 1)
            return float(np.median(np.linalg.norm(p - meas, axis=1)))

        grid = np.geomspace(0.05, 20.0, 61)
        e = np.array([err(g) for g in grid])
        k = int(np.argmin(e))
        if k == 0 or k == len(grid) - 1 or err(0.0) - e[k] < self.s.scale_gate_px:
            return None
        fine = np.geomspace(grid[k - 1], grid[k + 1], 21)
        return float(fine[int(np.argmin([err(g) for g in fine]))])


class DepthRescale:
    """The depth source's scale against a pose already in metres (C-5, a
    repair after the freeze, docs/hidden-state.md: route P). The projection
    is unchanged when depth and translation scale together, so the parallax
    fit (`ParallaxScale`) run on the source's depth and the metric pose
    gives the source's metres per true metre on this camera and scene; the
    loop divides the depth by `d`. `d` is 1 (the depth as given) until
    `depth_rescale_pairs` pairs are accepted, then moves toward their
    running median by at most `depth_rescale_step` in log a heavy frame, so
    that the change alone does not set a still thing coasting. Causal:
    frame j's `d` uses pairs whose later frame is at most j. Where the
    camera only turns no pair passes the translation gate and `d` stays 1."""

    def __init__(self, K: np.ndarray, s: Settings):
        self.s = s
        self.par = ParallaxScale(K, s)
        self.d = 1.0

    def observe(self, j: int, grey: np.ndarray, depth: np.ndarray, c2w_metric) -> float:
        g = self.par.observe(j, grey, depth, c2w_metric)
        if g is not None and self.par.accepted >= self.s.depth_rescale_pairs:
            step = float(np.clip(np.log(g) - np.log(self.d), -self.s.depth_rescale_step, self.s.depth_rescale_step))
            self.d = float(np.exp(np.log(self.d) + step))
        return self.d


# -- the loop ---------------------------------------------------------------------------------------------

class Loop:
    """One causal loop (module docstring). `K` and `size` (width, height):
    the camera's pinhole intrinsics and picture."""

    def __init__(self, K: np.ndarray, size: tuple[int, int], pose, depth, seg, people=None,
                 settings: Settings | None = None, sync=None, row_sink=None, agency=None, down=None):
        self.s = s = settings or Settings()
        self.K, self.size = np.asarray(K, float), (int(size[0]), int(size[1]))
        self.pose_src, self.depth_src, self.seg, self.people = pose, depth, seg, people
        # AGENT-1 (C-9): `agency(t, places, others, extent, down) -> p or None` (percept/system/agency.py's
        # self_propelled), fed each live track's sightings over the last AGENCY_S seconds; None leaves the
        # field null. `down` is the world's down in the map's frame, if known.
        self.agency, self.down = agency, down
        self.sighted: dict[int, list] = {}           # track -> [(t, place)] over the last AGENCY_S (bounded)
        self.agency_p: dict[int, float | None] = {}  # track -> its last reading, carried between heavy frames
        self.clock = Clock(sync=sync)
        heavy_hz = s.rate_hz / s.heavy_every
        self.heavy_hz = heavy_hz
        if s.state not in ("hidden", "p4"):
            raise ValueError(f"state {s.state!r}: 'hidden' or 'p4'")
        self.hide = s.state == "hidden"
        self.tracks = Tracks3D(accel_sd=s.accel_mps2 / heavy_hz ** 2, speed_sd0=s.speed_sd0_mps / heavy_hz,
                               max_tracks=s.max_tracks, look_width=s.look_width, takeover=not self.hide)
        # C-5's state and C-8's physics (module docstring, "The hidden-thing state"); "up" is the world's
        # -down where the world's down is told, as gravity is.
        hs = s.hidden
        if hs.up is None and down is not None:
            from dataclasses import replace
            hs = replace(hs, up=tuple(-np.asarray(down, float)))
        self.hidden = HD.HiddenState(hs)
        self.physics = PhysicsState(gravity=None if down is None else G0 * np.asarray(down, float) /
                                    np.linalg.norm(down), rate_hz=heavy_hz)
        self.matched: dict[int, int] = {}            # this tick's: track -> the hypothesis its accepted claim matched
        self.claim_log: list = []                    # this tick's claims, when `diag` is set (C-5's L)
        self.injected: list = []                     # the last heavy frame's handed-in births' track ids
        self.map = Map3D(self.K, self.size, voxel=s.voxel)
        self.scale = ParallaxScale(self.K, s)
        self.depth_div = DepthRescale(self.K, s) if (s.depth_rescale and s.fixed_scale is not None) else None
        self.kind: dict[int, str] = {}
        self.k = -1                                  # heavy ticks so far (tracks3d's and map3d's tick)
        self.tick_frame: dict[int, int] = {}         # heavy tick -> its frame
        self.last_c2w = None
        self.state_frame = None
        self.counts = {"frames": 0, "heavy": 0, "keyframes": 0, "no_scale": 0, "no_pose": 0, "prompts": 0,
                       "prompted_kept": 0, "discovered": 0, "people": 0, "lifted": 0, "unlifted": 0, "fused": 0,
                       "prompt_paired_own": 0, "prompt_paired_other": 0, "prompt_refused": 0, "prompt_shared": 0,
                       "prompt_excluded": 0, "prompt_second": 0, "prompt_point": 0, "prompt_point_kept": 0,
                       "discovered_excluded": 0, "ended": 0}
        self.row_sink = row_sink                     # each frame's costs and counts go here when given,
        self.rows: list[dict] = []                   #   else are kept here (short offline runs, tests)
        self.diag = None                             # a diagnostic's hook: each heavy tick's association, when set
        self.near_refused: list = []                 # this tick's refused prompted masks at their prompter's place
        self.sizes: dict[int, list] = {}             # track -> its last `size_n` sightings' extents (the prompt's box)

    def fork(self, pose, depth, seg, people=None, row_sink=None) -> "Loop":
        """A copy of the loop's whole carried state -- tracks, the hidden-thing
        state, physics, map, scale, counts -- driven by the given parts from
        here on (a twin that is identical up to a frame continues from the
        other's state there: C-5's C-3 reader). The parts, the row sink and
        the diagnostic hook are not copied."""
        import copy
        parts = ("pose_src", "depth_src", "seg", "people", "agency", "row_sink", "diag", "clock")
        keep = {k: self.__dict__[k] for k in parts}
        judge = self.hidden.on_judge
        try:
            for k in parts:
                self.__dict__[k] = None
            self.hidden.on_judge = None
            new = copy.deepcopy(self)
        finally:
            self.__dict__.update(keep)
            self.hidden.on_judge = judge
        new.pose_src, new.depth_src, new.seg, new.people = pose, depth, seg, people
        new.agency, new.row_sink, new.diag = keep["agency"], row_sink, None
        new.clock = Clock(sync=keep["clock"].sync)
        return new

    def held(self) -> dict:
        """How much the loop holds, item by item (module docstring)."""
        return {"rows": len(self.rows), "tick_frame": len(self.tick_frame), "kind": len(self.kind),
                "tracks": len(self.tracks.tracks), "scale_values": len(self.scale.counts),
                "scale_buf": len(self.scale.buf), "map_blocks": int(self.map.n),
                "hidden_things": len(self.hidden.things), "physics_things": len(self.physics.things),
                "sizes": len(self.sizes)}

    # -- AGENT-1 (C-9): each thing's probability of moving itself, from its sightings
    def _self_propelled(self, things: list[dict], heavy: bool) -> None:
        """Fill `self_propelled` from each live track's sightings over the last
        AGENCY_S seconds (a sighting is a heavy tick that saw it; the history
        is bounded and dropped with the track), read on heavy frames and
        carried between them."""
        live = self.tracks.tracks
        for i in [i for i in self.sighted if i not in live]:
            del self.sighted[i]
        if heavy:
            t_now = self.tick_frame.get(self.tracks.t, 0) / self.s.rate_hz
            for i, tr in live.items():
                h = self.sighted.setdefault(i, [])
                if tr.last_t == self.tracks.t and tr.known and (not h or h[-1][0] < t_now):
                    h.append((t_now, np.asarray(tr.place, float).copy()))
                while h and h[0][0] < t_now - AGENCY_S:
                    h.pop(0)
            self.agency_p = {}
            for i, tr in live.items():
                h = self.sighted.get(i, [])
                if len(h) < 3:
                    self.agency_p[i] = None
                    continue
                others = [([a for a, _ in self.sighted[o]], [b for _, b in self.sighted[o]],
                           max(float(live[o].radius), 0.0)) for o in live if o != i and len(self.sighted.get(o, [])) >= 1]
                self.agency_p[i] = self.agency([a for a, _ in h], [b for _, b in h], others,
                                               max(float(tr.radius), 0.0), self.down)
        for th in things:
            th["self_propelled"] = self.agency_p.get(th["id"])

    # -- the fast path's prediction
    def _now(self, tr, t: float, now: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """A track's place and velocity (metres, metres a second) at time t:
        a seen track carried from its last commit at constant velocity; with
        the hidden-thing state, an unseen one at its published hypothesis
        (H1: its carrier's place now plus the offset; H0: coasting to its
        limit, else held; gone: its last place), `now` being every track's
        `TrackNow` at t (`_fast_now`)."""
        v = tr.velocity * self.heavy_hz
        if self.hide and self.hidden.visibility(tr.id) != "seen":
            p, v = self.hidden.published(tr.id, t, now)
            return np.asarray(p, float), np.asarray(v, float)
        if tr.held or not tr.known:
            v = np.zeros(3)
        t_commit = self.tick_frame.get(self.tracks.t, 0) / self.s.rate_hz
        return tr.place + v * max(t - t_commit, 0.0), v

    def _prompt_box(self, tr, place, w2c) -> np.ndarray | None:
        """A track's prompt box at a predicted place (module docstring,
        "Prompting from the state"): the place projected, and about it the
        thing's extent to the left, above, to the right and below -- each the
        median over its last `size_n` sightings of its mask's bounding box
        beyond the projected detection, in metres at the detection's depth,
        at least 0.05 m -- grown by `prompt_grow`; tracks3d's radius on every
        side where it has none; None out of view or nearer than 0.1 m. Two
        repairs after C-5's freeze: the median over many sightings
        (tests/test_loop_prompt_size.py: a box sized from the last few masks
        widened after a mask that spilled onto the floor, the wider box
        spilled further, and the thing was lost in plain view), and the box
        following the thing's shape, not a square of its equal-area radius
        (tests/test_loop_prompt_shape.py: a tall post's mask stayed cut to
        the square, and things behind its uncut part were judged gone)."""
        s, K, (W, H) = self.s, self.K, self.size
        uv, z = project(K, w2c, np.asarray(place, float)[None])
        z = float(z[0])
        if z < 0.1:
            return None
        h = self.sizes.get(tr.id)
        ext = np.median(np.asarray(h, float), 0) if h else np.full(4, float(tr.radius))
        e = s.prompt_grow * K[0, 0] * np.maximum(ext, 0.05) / z
        u, v = uv[0]
        box = np.array([u - e[0], v - e[1], u + e[2], v + e[3]])
        if box[2] < 0 or box[3] < 0 or box[0] >= W or box[1] >= H:
            return None
        return np.clip(box, 0, [W - 1, H - 1, W - 1, H - 1])

    def _extent_of(self, mask: np.ndarray, place, w2c) -> tuple | None:
        """A sighting's extent for its prompt box: its mask's bounding box
        beyond the projected detection to the left, above, to the right and
        below, in metres at the detection's depth (`_prompt_box`)."""
        uv, z = project(self.K, w2c, np.asarray(place, float)[None])
        z = float(z[0])
        if z < 0.1 or not mask.any():
            return None
        rows, cols = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
        u, v = uv[0]
        f = z / self.K[0, 0]
        return (max(u - cols[0], 0.0) * f, max(v - rows[0], 0.0) * f, max(cols[-1] + 1 - u, 0.0) * f,
                max(rows[-1] + 1 - v, 0.0) * f)

    def _track_now(self, tr, place, cov, vel) -> HD.TrackNow:
        """What the hidden-thing state reads of a track: the given place,
        covariance and velocity (m/s), its radius, its last detection's place
        sd and its last sightings in seconds."""
        recent = [(self.tick_frame[k] / self.s.rate_hz, np.asarray(p, float)) for k, p in tr.places
                  if k in self.tick_frame]
        return HD.TrackNow(place=np.asarray(place, float), cov=np.asarray(cov, float)[:3, :3],
                           vel=np.asarray(vel, float), radius=max(float(tr.radius), 0.0),
                           sd=float(np.sqrt(max(np.mean(np.diag(tr.last_cov)), 0.0))), recent=recent)

    def _fast_now(self, t: float) -> dict:
        """Every live track's `TrackNow` at t: a seen one carried at constant
        velocity from its last commit, an unseen one at its filter's place
        (the state answers for it through its hypotheses)."""
        t_commit = self.tick_frame.get(self.tracks.t, 0) / self.s.rate_hz
        out = {}
        for tid, tr in self.tracks.tracks.items():
            v = tr.velocity * self.heavy_hz
            p = tr.place + v * max(t - t_commit, 0.0) if self.hidden.visibility(tid) == "seen" else tr.place
            out[tid] = self._track_now(tr, p, tr.cov, v)
        return out

    def _moves_with(self, tid: int) -> dict | None:
        car = self.hidden.moves_with(tid)
        if car is None or car not in self.tracks.tracks:
            return None
        c = self.hidden.things[tid].cands.get(car)
        return {"id": int(car), "relation": "on" if c is None or c.supports else "in"}

    def _forecast(self, tid: int, t: float, place, vel, now: dict, memo: dict, depth: int = 0):
        """The forecast fields (module docstring, "The hidden-thing state"):
        a seen thing's from the physics part (C-8); a carried one's its
        carrier's forecast displacement (along the floor for an encloser)
        added to its place; an own-motion one's its coasting carried to each
        horizon within its limit, else its place; a gone one's its place.
        Returns (forecast, forecast_sd or None, properties)."""
        if tid in memo:
            return memo[tid]
        ph = self.physics.things.get(tid)
        props = {} if ph is None else self.physics.properties_of(ph)
        vis = self.hidden.visibility(tid)
        place = np.asarray(place, float)
        if vis == "seen" and ph is not None and len(ph.t):
            f = self.physics.forecast(tid, t)
            out = ({h: [round(float(x), 4) for x in v] for h, v in f["forecast"].items()},
                   {h: [round(max(float(x), 0.0), 4) for x in v] for h, v in f["forecast_sd"].items()},
                   f["properties"])
        elif vis == "seen":
            out = ({str(h): (place + np.asarray(vel) * h).round(4).tolist() for h in HORIZONS_S}, None, props)
        elif vis == "hidden":
            th = self.hidden.things[tid]
            car = th.carrier
            if car is not None and car in self.tracks.tracks and depth < 8:
                memo[tid] = ({str(h): place.round(4).tolist() for h in HORIZONS_S}, None, props)   # a cycle holds
                ctr = self.tracks.tracks[car]
                cp, cv = self._now(ctr, t, now)
                cf, csd, _ = self._forecast(car, t, cp, cv, now, memo, depth + 1)
                c = th.cands.get(car)
                fl = (lambda d: d) if c is None else (lambda d: self.hidden._floor(d, c.supports))
                out = ({h: (place + fl(np.asarray(v, float) - cp)).round(4).tolist() for h, v in cf.items()}, csd, props)
            else:
                own = [h for h in th.hyps if h.kind == "own"]
                if own:
                    p0, _ = self.hidden._own(own[0], t)
                    out = ({str(h): (place + self.hidden._own(own[0], t + h)[0] - p0).round(4).tolist()
                            for h in HORIZONS_S}, None, props)
                else:
                    out = ({str(h): place.round(4).tolist() for h in HORIZONS_S}, None, props)
        else:
            out = ({str(h): place.round(4).tolist() for h in HORIZONS_S}, None, props)
        memo[tid] = out
        return out

    def _g(self) -> float | None:
        return self.scale.g if self.s.fixed_scale is None else float(self.s.fixed_scale)

    def step(self, j: int, rgb: np.ndarray, births: list | None = None) -> dict:
        """One frame: its message. `births` (masks, on a heavy frame): things a reader hands in to be born as
        new tracks this frame (its first-sight prompts); their track ids, or None where a mask could not be
        lifted, are left in `injected` in the same order."""
        s = self.s
        t = j / s.rate_hz
        self.clock.frame = {}
        heavy = j % s.heavy_every == 0
        with self.clock.part("pose"):
            status, c2w, from_frame = self.pose_src.pose(j)
        charged = self.pose_src.charged_ms(j)
        if charged is not None:
            self.clock.frame["pose"] = charged
        g = self._g()
        row = {"frame": j, "heavy": heavy, "n_prompts": 0, "n_masks": 0, "n_discovered": 0, "keyframe": False}
        if heavy:
            self._heavy(j, rgb, status, c2w, row, births)
            g = self._g()
        with self.clock.part("predict"):
            things = []
            now = self._fast_now(t) if self.hide else None
            placed = {tr.id: self._now(tr, t, now) for tr in self.tracks.tracks.values()}
            memo: dict = {}
            for tr in self.tracks.tracks.values():
                p, v = placed[tr.id]
                dP = np.clip(np.diag(tr.P), 0, None)
                sd = np.sqrt(dP[:3])
                vsd = (np.sqrt(dP[3:6]) * self.heavy_hz).round(4).tolist() if dP.size >= 6 else None
                last_t = self.tick_frame.get(tr.last_t, 0) / s.rate_hz
                if self.hide:
                    vis = self.hidden.visibility(tr.id)
                    fc, fsd, props = self._forecast(tr.id, t, p, v, now, memo)
                    mw = self._moves_with(tr.id)
                else:
                    vis = "gone" if not tr.known else ("seen" if tr.last_t == self.tracks.t else "hidden")
                    fc, fsd, props = {str(h): (p + v * h).round(4).tolist() for h in HORIZONS_S}, None, {}
                    mw = None
                things.append({"id": tr.id, "kind": self.kind.get(tr.id, "thing"), "place": p.round(4).tolist(),
                               "place_sd": sd.round(4).tolist(), "velocity": v.round(4).tolist(),
                               "velocity_sd": vsd, "extent": round(max(float(tr.radius), 0.0), 4),
                               "extent_sd": None, "visibility": vis,
                               "since_seen_s": round(max(t - last_t, 0.0), 3), "moves_with": mw,
                               "forecast": fc, "forecast_sd": fsd, "properties": props, "self_moved": None,
                               "self_propelled": None, "changed": None, "surprise": None})
        with self.clock.part("publish"):
            if self.agency is not None:
                self._self_propelled(things, heavy)
            raw = None if c2w is None else rigid(c2w)
            Mc = None if raw is None else (metric(raw, g) if g else raw)
            delta = None                                          # at the current scale (message.py, "Scale and resets")
            if raw is not None and self.last_c2w is not None:
                prev = metric(self.last_c2w, g) if g else self.last_c2w
                delta = (np.linalg.inv(prev) @ Mc).round(6).tolist()
            self.last_c2w = raw                                   # kept in the pose source's units
            st = status if status in STATUS else "lost"           # a source's own word for not tracking
            if st == "ok" and Mc is None:
                st = "none"
            msg = {"version": MESSAGE_VERSION, "frame": j, "t": round(t, 4),
                   "camera": {"K": self.K.round(6).tolist(), "size": [self.size[0], self.size[1]]},
                   "ego": {"status": st, "world": 0, "c2w": None if Mc is None else Mc.round(6).tolist(),
                           "c2w_sd": None, "delta": delta,
                           "scale": g, "pose_age_s": None if from_frame is None else round((j - from_frame) / s.rate_hz, 4)},
                   "things": things, "self_moved": None,
                   "map": {"blocks": int(self.map.n), "fused": self.counts["fused"]}, "change": None,
                   "surprise": None, "look_next": None,
                   "state_frame": self.state_frame,
                   "state_age_s": None if self.state_frame is None else round((j - self.state_frame) / s.rate_hz, 4)}
        self.counts["frames"] += 1
        row.update({"ms": {k: round(v, 3) for k, v in self.clock.frame.items()},
                    "n_tracks": len(self.tracks.tracks), "n_known": len(self.tracks.known_tracks()),
                    "scale": g, "pose_status": status})
        if self.row_sink is not None:
            self.row_sink(row)
        else:
            self.rows.append(row)
        return msg

    # -- identity: the claims of prompted masks
    def _check_claims(self, claimed: list, pred: dict, k: int, alt: dict | None = None) -> list:
        """The prompted masks that are their prompter's (module docstring,
        "Identity"). `claimed`: (detection, prompter, kind, mask[, hypothesis])
        for each lifted prompted mask, the hypothesis 0 (the prediction in
        `pred`: the filter's, or an unseen thing's published one) or 1 (its
        other live hypothesis, in `alt`). A claim passes when its detection
        passes the prompter's place and look gates, costed against the
        hypothesis that prompted it (tracks3d.claim_costs); a mask that fails
        is nobody's this tick -- not a birth, not another track's. With the
        hidden-thing state, a claim whose mask is its prompter's occluder's
        passing mask (IoU at least `same_iou`) is refused (rule 5), and a
        track keeps its least costly passing claim. Passing masks that are
        one thing keep only the least costly claim, the others' tracks unseen
        this tick. Returns the accepted claims as given."""
        s = self.s
        self.near_refused = []
        self.claim_log = []
        if not claimed:
            return []
        hyp = [c[4] if len(c) > 4 else 0 for c in claimed]
        dets = [c[0] for c in claimed]
        costs, near = np.full(len(claimed), np.inf), np.zeros(len(claimed), bool)
        for h, ph in ((0, pred), (1, alt or {})):
            idx = [i for i in range(len(claimed)) if hyp[i] == h]
            if idx:
                c_, n_ = self.tracks.claim_costs(ph, dets, [(i, claimed[i][1]) for i in idx])
                costs[idx], near[idx] = c_, n_
        passed = np.isfinite(costs)
        excluded = np.zeros(len(claimed), bool)
        if self.hide:                     # rule 5: the occluder's mask is never the thing's until its return
            for i in range(len(claimed)):
                o = self.hidden.occluder(claimed[i][1])
                if o is None or not passed[i]:
                    continue
                for m in range(len(claimed)):
                    if m != i and claimed[m][1] == o and passed[m] and _iou(claimed[i][3], claimed[m][3]) >= s.same_iou:
                        excluded[i] = True
                        break
            self.counts["prompt_excluded"] += int(excluded.sum())
        ok = [i for i in range(len(claimed)) if passed[i] and not excluded[i]]
        best = {}                         # a track with two hypotheses keeps its least costly passing claim
        for i in sorted(ok, key=lambda i: costs[i]):
            best.setdefault(claimed[i][1], i)
        self.counts["prompt_second"] += len(ok) - len(best)
        ok = sorted(best.values())
        self.counts["prompt_refused"] += int((~passed).sum())
        trs = self.tracks.tracks
        self.near_refused = [claimed[i][3] for i in range(len(claimed)) if not np.isfinite(costs[i]) and near[i]
                             and claimed[i][1] in trs and trs[claimed[i][1]].known
                             and k - trs[claimed[i][1]].last_t <= s.odd_look_ticks]
        keep = []
        if ok:
            small = np.stack([claimed[i][3][::4, ::4].reshape(-1) for i in ok]).astype(np.float32)
            inter = small @ small.T
            area = small.sum(1)
            union = area[:, None] + area[None, :] - inter
            iou = np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)
            for n in sorted(range(len(ok)), key=lambda n: costs[ok[n]]):
                if any(iou[n, m] >= s.same_iou for m in keep):
                    self.counts["prompt_shared"] += 1
                    continue
                keep.append(n)
        accepted = {ok[n] for n in keep}
        if self.diag is not None:         # C-5's L: every claim, its distances and its outcome
            for h, ph in ((0, pred), (1, alt or {})):
                for i in [i for i in range(len(claimed)) if hyp[i] == h and claimed[i][1] in ph]:
                    tid = claimed[i][1]
                    d2, _, c = self.tracks._costs({tid: ph[tid]}, [dets[i]])
                    self.claim_log.append({"i": i, "tid": tid, "hyp": h, "d2": float(d2[0, 0]),
                                           "look": float(c[0, 0]) * self.tracks.look_width,
                                           "place_ok": bool(d2[0, 0] <= self.tracks.jump_sd ** 2),
                                           "look_ok": bool(c[0, 0] <= self.tracks.look_gate),
                                           "excluded": bool(excluded[i]), "accepted": i in accepted})
        return [claimed[i] for i in sorted(accepted)]

    def _second_chance(self, claimed: list, cand: list, pred: dict, alt: dict, w2c: np.ndarray, size,
                       lift_all) -> list:
        """A track none of whose prompts gave a passing claim asked again:
        each of its prompts' boxes with one positive point at that
        prediction's projected place (clipped into the box). A repair after
        C-5's freeze (docs/hidden-state.md, "Repairs after the freeze";
        tests/test_loop_prompt_point.py): on calibration scene 33000000 a
        still ball in plain view, its box about 1.2 times the width that
        worked (the box is grown from its masks, which take its shadow),
        was answered with the floor on 19-22 of 25 shifts of the box by up
        to 6 pixels, frames 3-9, and judged gone; the same box with a point
        at the projected place gave the ball on every one of them. Asked
        only where the box failed, so it changes nothing where the box
        works; a mask it gives passes the same gates (place, look, rule 5)
        as any claim, so a point on another thing, on a cover or on the
        room is refused as a box's answer there would be. Returns the new
        claims, lifted."""
        s = self.s
        ok_tracks = set()
        for h, ph in ((0, pred), (1, alt or {})):
            idx = [i for i, c in enumerate(claimed) if (c[4] if len(c) > 4 else 0) == h and c[1] in ph]
            if idx:
                c_, _ = self.tracks.claim_costs(ph, [claimed[i][0] for i in idx], [(n, claimed[i][1])
                                                                                    for n, i in enumerate(idx)])
                ok_tracks |= {claimed[i][1] for n, i in enumerate(idx) if np.isfinite(c_[n])}
        W, H = size
        boxes, pts, who = [], [], []
        for _, tid, h, bx in cand:
            if tid in ok_tracks:
                continue
            ph = pred if h == 0 else alt
            uv, z = project(self.K, w2c, np.asarray(ph[tid][0][:3], float)[None])
            if float(z[0]) < 0.1:
                continue
            u, v = np.clip(uv[0], [bx[0], bx[1]], [bx[2], bx[3]])
            boxes.append(bx), pts.append((u, v)), who.append((tid, h))
        if not boxes:
            return []
        self.counts["prompt_point"] += len(boxes)
        with self.clock.part("seg_prompted", gpu=True):
            m, sc = self.seg.box_points(np.asarray(boxes, float), np.asarray(pts, float))
            if s.prompt_refine:
                m, sc = refine(self.seg, m, sc, (W, H))
        keep = [n for n in range(len(who)) if sc[n] >= s.prompt_score and m[n].any()]
        if not keep:
            return []
        with self.clock.part("looks", gpu=True):
            lk = self.seg.looks(np.stack([m[n] for n in keep]))
        return lift_all([m[n] for n in keep], lk, [who[n][0] for n in keep],
                        [self.kind.get(who[n][0], "thing") for n in keep], [who[n][1] for n in keep])

    def _as_pred(self, hyp: tuple, base: tuple) -> tuple:
        """A hypothesis (kind, place, cov, velocity m/s) as tracks3d's carried
        state: its place and velocity (a tick's), its place covariance, the
        filter's velocity covariance, no cross terms."""
        _kind, place, cov, vel = hyp
        x = np.concatenate([np.asarray(place, float), np.asarray(vel, float) / self.heavy_hz])
        P = np.array(base[1], float, copy=True)
        P[:3, :3] = np.asarray(cov, float)
        P[:3, 3:] = 0.0
        P[3:, :3] = 0.0
        return x, P, False

    # -- the heavy path
    def _heavy(self, j: int, rgb: np.ndarray, status: str, c2w, row: dict, births=None) -> None:
        import cv2
        s, K, (W, H) = self.s, self.K, self.size
        self.k += 1
        k = self.k
        self.injected = [None] * len(births or [])
        self.tick_frame[k] = j
        self.counts["heavy"] += 1
        with self.clock.part("depth", gpu=True):
            depth = np.asarray(self.depth_src.depth(rgb), float)
        with self.clock.part("scale"):
            if s.fixed_scale is None:
                grey = cv2.cvtColor(cv2.resize(rgb, (W // 2, H // 2), interpolation=cv2.INTER_AREA),
                                    cv2.COLOR_RGB2GRAY)
                g = self.scale.observe(j, grey, depth, c2w if status == "ok" else None)
            else:
                g = float(s.fixed_scale)
                if self.depth_div is not None:      # the depth source's scale against the metric pose
                    grey = cv2.cvtColor(cv2.resize(rgb, (W // 2, H // 2), interpolation=cv2.INTER_AREA),
                                        cv2.COLOR_RGB2GRAY)
                    ok = status == "ok" and c2w is not None
                    depth = depth / self.depth_div.observe(j, grey, depth, metric(c2w, g) if ok else None)
                    row["depth_div"] = self.depth_div.d
        with self.clock.part("seg_encode", gpu=True):
            self.seg.encode(rgb)
        ok_pose = status == "ok" and c2w is not None
        lifting = ok_pose and bool(g)
        Mc = metric(c2w, g) if lifting else None
        H_, W_ = H, W

        def lift_all(ms, looks, srcs, kinds_, hyps_=None):
            out = []
            with self.clock.part("lift"):
                for n, (mi, li, si, ki) in enumerate(zip(ms, looks, srcs, kinds_)):
                    if not lifting:
                        continue
                    got = lift(mi, depth, K, Mc, s)
                    if got is None:
                        self.counts["unlifted"] += 1
                        continue
                    place, cov, radius = got
                    out.append((Detection3(place=place, cov=cov, radius=radius, look=np.asarray(li, float)),
                                si, ki, mi, 0 if hyps_ is None else hyps_[n]))
                    self.counts["lifted"] += 1
            return out

        # The state's predictions: the filter's for a seen track; with the hidden-thing state, every live
        # hypothesis of an unseen one (module docstring, "The hidden-thing state"), the published one first.
        t_s = j / s.rate_hz
        pred, alt = {}, {}
        if self.tracks.tracks:
            pred = self.tracks.carry(k)
            if self.hide:
                with self.clock.part("hidden"):
                    now_p = {tid: self._track_now(self.tracks.tracks[tid], x[:3], P[:3, :3], x[3:6] * self.heavy_hz)
                             for tid, (x, P, _h) in pred.items()}
                    hyps = self.hidden.predict(t_s, now_p)
                    self.tracks.gate_var = self.hidden.gate_var(t_s, now_p)
                    for tid, tr in self.tracks.tracks.items():
                        tr.gallery = self.hidden.gallery_of(tid)
                    for tid, hl in hyps.items():
                        base = pred[tid]
                        pred[tid] = self._as_pred(hl[0], base)
                        if len(hl) > 1:
                            alt[tid] = self._as_pred(hl[1], base)
        unseen = set(alt) | {tid for tid in pred if self.hide and self.hidden.visibility(tid) != "seen"}
        # Prompts at the places the state predicts; each mask claims the track (and hypothesis) that prompted it.
        pm, ps, psrc, pkind, phyp = [], [], [], [], []
        with self.clock.part("seg_prompted", gpu=True):
            if lifting and self.tracks.tracks:
                w2c = np.linalg.inv(Mc)
                cand = []
                for h, ph in ((0, pred), (1, alt)):
                    for tid, (x, P, _held) in ph.items():
                        tr = self.tracks.tracks[tid]
                        bx = self._prompt_box(tr, x[:3], w2c)
                        if bx is not None:
                            cand.append((float(np.linalg.norm(x[:3] - Mc[:3, 3])), tid, h, bx))
                cand.sort(key=lambda c: (c[0], c[1], c[2]))
                cand = cand[:s.max_prompts]
                if cand:
                    m, sc = self.seg.boxes(np.stack([c[3] for c in cand]))
                    if s.prompt_refine:
                        m, sc = refine(self.seg, m, sc, (W, H))
                    for (_, tid, h, _), mi, si in zip(cand, m, sc):
                        if si >= s.prompt_score and mi.any():
                            pm.append(mi), ps.append(float(si)), psrc.append(tid), phyp.append(h)
                            pkind.append(self.kind.get(tid, "thing"))
                row["n_prompts"] = len(cand)
                self.counts["prompts"] += len(cand)
                self.counts["prompted_kept"] += len(pm)
        with self.clock.part("looks", gpu=True):
            plooks = self.seg.looks(np.stack(pm)) if pm else np.zeros((0, 1))
        claimed = lift_all(pm, plooks, psrc, pkind, phyp)
        n_first = len(claimed)
        if lifting and self.tracks.tracks and s.prompt_point and getattr(self.seg, "box_points", None) is not None:
            claimed += self._second_chance(claimed, cand, pred, alt, w2c, (W, H), lift_all)
        accepted = self._check_claims(claimed, pred, k, alt)
        self.counts["prompt_point_kept"] += sum(1 for c in accepted if any(c is x for x in claimed[n_first:]))
        self.matched = {c[1]: c[4] for c in accepted}
        cover = np.zeros((H_, W_), bool)
        for mi in [c[3] for c in accepted] + self.near_refused:
            cover |= mi
        # Births handed in from outside (a reader's first-sight prompts): each born as a new track, never
        # associated with one, and discovery kept off it.
        inj, inj_n = [], []
        if births:
            bm = [np.asarray(b, bool) for b in births]
            with self.clock.part("looks", gpu=True):
                blooks = self.seg.looks(np.stack(bm))
            for n, b in enumerate(bm):
                got = lift_all([b], blooks[n:n + 1], [None], ["thing"])
                if got:
                    inj += got
                    inj_n.append(n)
                cover |= b

        # Discovery on keyframes, and whenever nothing is known: only what no accepted claim covers.
        dm, dsc, dkind = [], [], []
        key = (k % s.keyframe_every == 0) or not self.tracks.known_tracks()
        if key:
            row["keyframe"] = True
            self.counts["keyframes"] += 1
            area = W * H
            if self.people is not None:
                with self.clock.part("people", gpu=True):
                    pb = np.asarray(self.people.people(rgb), float).reshape(-1, 4)
                with self.clock.part("seg_discover", gpu=True):
                    if len(pb):
                        m, sc = self.seg.boxes(pb)
                        for mi, si in zip(m, sc):
                            if mi.any() and (cover[mi].mean() < s.covered):
                                dm.append(mi), dsc.append(float(si)), dkind.append("person")
                                cover |= mi
                                self.counts["people"] += 1
            with self.clock.part("seg_discover", gpu=True):
                gx, gy = s.grid
                xs = (np.arange(gx) + 0.5) * W / gx
                ys = (np.arange(gy) + 0.5) * H / gy
                pts = np.array([(x, y) for y in ys for x in xs])
                pts = pts[~cover[pts[:, 1].astype(int), pts[:, 0].astype(int)]]
                if len(pts):
                    m, sc = self.seg.points(pts)
                    order = np.argsort(-np.asarray(sc))
                    for i in order:
                        mi, si = m[i], float(sc[i])
                        a = mi.sum() / area
                        if si < s.discover_score or a < s.min_area or a > s.max_area:
                            continue
                        if cover[mi].mean() >= s.covered:
                            continue
                        dm.append(mi), dsc.append(si), dkind.append("thing")
                        cover |= mi
                        row["n_discovered"] += 1
                        self.counts["discovered"] += 1
        with self.clock.part("looks", gpu=True):
            dlooks = self.seg.looks(np.stack(dm)) if dm else np.zeros((0, 1))
        found = lift_all(dm, dlooks, [None] * len(dm), dkind)
        row["n_masks"] = len(pm) + len(dm)

        # Associate and commit: accepted claims as given, discovered masks associated with the
        # tracks left, and born only where none takes them.
        used = accepted + found + inj
        n_inj0 = len(accepted) + len(found)
        dets = [u[0] for u in used]
        det_src = [u[1] for u in used]
        det_kind = [u[2] for u in used]
        person = np.zeros((H_, W_), bool)
        for u in used:
            if u[2] == "person":
                person |= u[3]
        if not lifting:
            self.counts["no_pose" if not ok_pose else "no_scale"] += 1
        with self.clock.part("map"):
            if lifting and k % s.fuse_every == 0:
                self.map.integrate(k, depth, Mc, mover=person)
                self.counts["fused"] += 1
        with self.clock.part("tracks"):
            nid = self.tracks.next_id

            def free(places, radii):
                return np.array([bool(self.map.observed_free(p[None], k, float(r))[0]) for p, r in zip(places, radii)])

            before = {tid: (tr.look.copy(), tr.last_t, tr.known) for tid, tr in self.tracks.tracks.items()}
            assigned = {i: det_src[i] for i in range(len(accepted))}
            may_birth = list(range(len(accepted), len(used)))

            def prediction(tr, t0, t1):
                """An unseen thing's carried state is its hypothesis: the one its accepted claim matched, else
                its published one (rule 4); a seen one's is the filter's."""
                if tr.id not in unseen:
                    return None
                ph = alt if self.matched.get(tr.id) == 1 and tr.id in alt else pred
                return ph[tr.id][:2]

            forbid = {}
            if self.hide and len(used) > len(accepted):
                # rule 5 on discovered masks: the occluder's mask -- one alike its accepted mask, or one that
                # passes the occluder's own gates -- is never the thing's until its return
                found_i = list(range(len(accepted), n_inj0))
                acc_mask = {u[1]: u[3] for u in accepted}
                for tid in sorted(unseen):
                    o = self.hidden.occluder(tid)
                    if o is None or o not in pred:
                        continue
                    c_, _ = self.tracks.claim_costs(pred, dets, [(i, o) for i in found_i])
                    bad = {i for i, ci in zip(found_i, c_) if np.isfinite(ci)
                           or (o in acc_mask and _iou(used[i][3], acc_mask[o]) >= s.same_iou)}
                    if bad:
                        forbid[tid] = bad
                        self.counts["discovered_excluded"] += len(bad)
            if inj:
                for tid in self.tracks.tracks:
                    forbid[tid] = set(forbid.get(tid, set())) | set(range(n_inj0, len(used)))
            assoc = None
            if self.diag is not None and len(used) > len(accepted):
                pa = self.tracks.carry(k, prediction=prediction if self.hide else None)
                d2a, _, ca = self.tracks._costs(pa, dets[len(accepted):])
                assoc = {"ids": list(pa), "d2": d2a, "look": ca * self.tracks.look_width}
            ev = self.tracks.step(dets, observed_free=free if (self.map.n and not self.hide) else None, t=k,
                                  assigned=assigned, may_birth=may_birth,
                                  prediction=prediction if self.hide else None, forbid=forbid or None)
            for i, tid in ev.pairs.items():
                if det_src[i] is not None:
                    self.counts["prompt_paired_own" if det_src[i] == tid else "prompt_paired_other"] += 1
            born = [i for i in may_birth if i not in ev.pairs]
            for n, i in enumerate(born):
                self.kind[nid + n] = det_kind[i]
                if i >= n_inj0:
                    self.injected[inj_n[i - n_inj0]] = nid + n
            w2c_m = np.linalg.inv(Mc) if lifting else None
            for i, tid in list(ev.pairs.items()) + [(i, nid + n) for n, i in enumerate(born)]:
                e = self._extent_of(used[i][3], dets[i].place, w2c_m) if lifting else None
                if e is not None:
                    h = self.sizes.setdefault(tid, [])
                    h.append(e)
                    del h[:-s.size_n]
        ended = []
        if self.hide:
            ended = self._update_hidden(t_s, ev, born, nid, used, dets, depth if lifting else None, Mc,
                                        (K, np.linalg.inv(Mc), (W, H)) if lifting else None)
        if self.diag is not None:
            self.diag({"k": k, "frame": j, "t": t_s, "g": g, "dets": dets, "src": det_src, "kind": det_kind, "ev": ev,
                       "before": before, "masks": [u[3] for u in used], "det_mask": list(range(len(used))),
                       "claimed": [(c[1], c[3]) for c in claimed], "claims": self.claim_log, "n_accepted": len(accepted),
                       "n_found": len(found), "n_injected": len(inj),
                       "assoc": assoc, "born": {nid + n: i for n, i in enumerate(born)}, "ended": ended,
                       "forbid": forbid, "look_width": self.tracks.look_width,
                       "jump_sd": self.tracks.jump_sd, "look_gate": self.tracks.look_gate})
        # only what the live tracks still refer to is kept (module docstring)
        live = self.tracks.tracks
        self.kind = {tid: v for tid, v in self.kind.items() if tid in live}
        self.sizes = {tid: v for tid, v in self.sizes.items() if tid in live}
        ticks = {self.tracks.t} | {tr.last_t for tr in live.values()} | {q for tr in live.values() for q, _ in tr.places}
        self.tick_frame = {t: f for t, f in self.tick_frame.items() if t in ticks}
        self.state_frame = j

    def _update_hidden(self, t_s, ev, born, nid, used, dets, depth, Mc, cam) -> list:
        """The hidden-thing state's tick after tracks3d's commit, and the
        physics part's: every track paired or born this tick is seen (its
        mask, look and detection, and what lifting its view needs); the state
        judges the rest when the tick has a pose and a scale; the tracks it
        ends are ended in tracks3d; the physics part observes each sighting,
        restarts a thing seen again, and forgets a track that is no longer
        live. Returns the tracks ended."""
        live = self.tracks.tracks
        with self.clock.part("hidden"):
            seen = {}
            for i, tid in list(ev.pairs.items()) + [(i, nid + n) for n, i in enumerate(born)]:
                if tid in live:
                    d = dets[i]
                    seen[tid] = HD.Sighting(mask=used[i][3], look=np.asarray(d.look, float),
                                            place=np.asarray(d.place, float), radius=float(d.radius),
                                            sd=float(np.sqrt(np.mean(np.diag(d.cov)))), depth=depth, c2w=Mc)
            now_c = {tid: self._track_now(tr, tr.place, tr.cov, tr.velocity * self.heavy_hz) for tid, tr in live.items()}
            ended = self.hidden.update(t_s, now_c, seen, cam, depth=depth)
            for tid in ended:
                self.tracks.end(tid)
                self.counts["ended"] += 1
        with self.clock.part("physics"):
            for tid in self.hidden.returned:
                self.physics.restart(tid)
            for tid, sg in seen.items():
                ph = self.physics.things.get(tid)
                if ph is None or not ph.t or t_s > ph.t[-1]:
                    self.physics.observe(tid, t_s, sg.place, extent=sg.radius)
            for tid in [i for i in self.physics.things if i not in self.tracks.tracks]:
                self.physics.forget(tid)
        return ended


# -- real time from the measured costs ---------------------------------------------------------------------

def timeline(rows: list[dict], rate_hz: float, pose_every: int = 1) -> dict:
    """What the loop would do in real time on the device its costs were
    measured on, three workers side by side -- the pose source (fed every
    `pose_every`-th frame, charged its measured cost), the fast path
    (prediction and publishing), the heavy path (one job at a time, taking
    the newest frame when it frees, at the measured cost of the heavy frame
    nearest) -- with no contention between them (on one card they would
    contend: `demand` says by how much). Returns the two latencies of the
    outline's section 7: frame to message (the fast path's own time, and the
    age of the pose it publishes) and frame to the state reflecting it (the
    heavy path's landing time minus the frame's arrival), with the heavy
    rate reached."""
    n = len(rows)
    arr = np.arange(n) / rate_hz
    fast = np.array([sum(r["ms"].get(p, 0.0) for p in ("predict", "publish")) for r in rows]) / 1000
    heavy_rows = [r for r in rows if r["heavy"]]
    hj = np.array([r["frame"] for r in heavy_rows])
    hcost = np.array([sum(v for p, v in r["ms"].items() if p not in FAST) for r in heavy_rows]) / 1000
    pose_c = np.array([r["ms"].get("pose", 0.0) for r in rows]) / 1000
    # the pose worker: fed frames in order, each waiting for the worker; a frame's pose is the newest landed
    land_pose, free_at = np.full(n, np.inf), 0.0
    for j in range(0, n, pose_every):
        start = max(arr[j], free_at)
        free_at = start + pose_c[j]
        land_pose[j] = free_at
    # the fast path: one frame after another
    out, free_at = np.zeros(n), 0.0
    pose_age = np.full(n, np.nan)
    landed_frames = np.flatnonzero(np.isfinite(land_pose))
    for j in range(n):
        start = max(arr[j], free_at)
        free_at = start + fast[j]
        out[j] = free_at
        ok = landed_frames[land_pose[landed_frames] <= out[j]]
        if len(ok):
            pose_age[j] = out[j] - arr[ok.max()]
    # the heavy path: one job at a time, taking the newest frame arrived when it frees
    lands, free_at, last = [], 0.0, -1
    while hj.size:
        newest = min(int(np.floor(free_at * rate_hz + 1e-9)), n - 1)
        if newest <= last:
            newest = last + 1
            if newest >= n:
                break
            free_at = arr[newest]
        c = hcost[int(np.argmin(np.abs(hj - newest)))]
        free_at = max(free_at, arr[newest]) + c
        lands.append((newest, free_at))
        last = newest
        if newest >= n - 1:
            break
    lj = np.array([x[0] for x in lands])
    lt = np.array([x[1] for x in lands])
    state_lat = []
    for jj in range(n):
        later = np.flatnonzero(lj >= jj)
        if len(later):
            state_lat.append(lt[later].min() - arr[jj])
    span = n / rate_hz
    demand = {p: sum(r["ms"].get(p, 0.0) for r in rows) / 1000 / span for p in PARTS}

    def q(x):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        return None if not len(x) else {"median_ms": round(1000 * float(np.median(x)), 1),
                                        "p95_ms": round(1000 * float(np.percentile(x, 95)), 1)}

    return {"frame_to_message": q(out - arr), "pose_age_at_message": q(pose_age),
            "frame_to_state": q(state_lat), "heavy_rate_hz": round(len(lands) / span, 2),
            "demand_s_per_s": {k: round(v, 4) for k, v in demand.items()},
            "demand_total_s_per_s": round(sum(demand.values()), 3)}
