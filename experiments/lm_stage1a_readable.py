"""Stage 1a's readable query frame (docs/lm-stage1a.md, Q2, "The readable query frame").

Set on 20 November 2026 after model qualification and before any panel item was read. The common rule's query -- the
first frame, a second or more after the last sighting, with the old place at least half in the image -- caught the place
as it entered at the frame's edge, often a box of about 10 pixels in a 384-pixel panel, and no model (Haiku, Sonnet,
Opus) committed on most of ADT's decidable strips (runs/lm_stage1a/panel/run_log.md). The query is now the first such
frame on which the old place is **readable**:

- **R1, whole and well inside**: every point of the old place in front of the camera and inside the image (a box's grid;
  for a point cloud, `CLOUD_NEED` of its points, its box taken between the `CLOUD_PCT` percentiles), and that box at
  least `MARGIN` of the frame's short side from every edge;
- **R2, large enough**: the box's shorter side at least `MIN_SIDE` pixels at a 512-pixel long side;
- **R3, sharp**: the whole frame's variance of the Laplacian (grey, at a 512-pixel long side) at least `SHARP_FRAC` of the
  video's own median -- the whole frame, never the place, whose texture changes with the thing's presence;
- **R4, not covered**: at most `COVER_MAX` of the old place's sample pixels show depth nearer than its nearest point by a
  margin (`abs_m` with rendered depth; `COVER_REL_EST` of the depth with an estimated one). A thing still at its place
  shows its own surface at or behind its nearest point and a thing gone shows what lay behind, so neither reads as cover:
  the test is blind to the label. A thing moved to a spot in front of its old place would read as cover (a known limit).

Every test uses geometry and image quality only, never the label. An event with no readable frame has no query and
yields nothing (the yield's definition). The strip adds one panel: an enlarged square crop of the query frame around the
old place (`crop_window`), cut from the full-resolution frame where it exists.

**The readable last sighting** (the design's second revision, 20 November 2026, decided after the panel):
the strip's first panel is the latest sighting before the absence on which the thing is readable by the same kind of
tests -- its visible mask whole and well inside the frame and large enough (`mask_geometric`), the frame sharp, nothing
nearer across it (`sighting_uncovered`) -- found by `last_readable`. On ADT the thing's box grid takes the mask's place.
"""
from __future__ import annotations

import numpy as np

REF_LONG = 512             # the long side at which the pixel bars are set
MARGIN = 0.05              # R1: of the frame's short side, from every edge
MIN_SIDE = 16              # R2: px at a 512 long side
SHARP_FRAC = 0.5           # R3: of the video's median whole-frame Laplacian variance
COVER_MAX = 0.25           # R4: share of the place's sample pixels covered by something nearer
COVER_ABS_M = 0.05         # R4 on rendered depth: nearer than the place's nearest point by 5 cm
COVER_REL_EST = 0.15       # R4 on estimated depth: nearer by 15% (m4's agreement bar is 10%)
CLOUD_NEED, CLOUD_PCT = 0.95, (2.0, 98.0)
CROP_K, CROP_MIN, CROP_MAX = 3.0, 48, 256       # the crop: 3 x the box's longer side, 48-256 px at a 512 long side


def _scale(w: int, h: int) -> float:
    return max(w, h) / REF_LONG


def place_box(uv: np.ndarray, front: np.ndarray, pct=(0.0, 100.0)):
    """(u0, v0, u1, v1) of the in-front points, between the given percentiles, or None."""
    p = np.asarray(uv, float)[np.asarray(front, bool)]
    if len(p) == 0:
        return None
    lo, hi = np.percentile(p, pct[0], 0), np.percentile(p, pct[1], 0)
    return float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])


def geometric(uv, front, w: int, h: int, need: float = 1.0, pct=(0.0, 100.0)) -> tuple[bool, str | None]:
    """R1 and R2 on the old place's projected points `uv` (n, 2) in the frame's pixels, `front` (n,) in front."""
    uv = np.asarray(uv, float)
    front = np.asarray(front, bool)
    inside = front & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    if len(uv) == 0 or inside.mean() < need:
        return False, "at or past the frame's edge"
    b = place_box(uv, inside, pct)
    m = MARGIN * min(w, h)
    if b[0] < m or b[1] < m or b[2] > w - m or b[3] > h - m:
        return False, "within the edge band"
    if min(b[2] - b[0], b[3] - b[1]) < MIN_SIDE * _scale(w, h):
        return False, "too small"
    return True, None


def geometric_grid(uv, front, w: int, h: int) -> np.ndarray:
    """R1 and R2 for a box's grid on many frames at once: uv (n, k, 2), front (n, k) -> (n,) bool, as `geometric` with
    every point needed."""
    uv = np.asarray(uv, float)
    front = np.asarray(front, bool)
    inside = front & (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
    lo, hi = uv.min(1), uv.max(1)
    m = MARGIN * min(w, h)
    band = (lo[:, 0] >= m) & (lo[:, 1] >= m) & (hi[:, 0] <= w - m) & (hi[:, 1] <= h - m)
    size = np.minimum(hi[:, 0] - lo[:, 0], hi[:, 1] - lo[:, 1]) >= MIN_SIDE * _scale(w, h)
    return inside.all(1) & band & size


def sharpness(grey: np.ndarray) -> float:
    """The whole frame's variance of the Laplacian, at a 512-pixel long side."""
    import cv2
    g = np.asarray(grey)
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
    s = REF_LONG / max(g.shape[:2])
    if abs(s - 1) > 1e-6:
        g = cv2.resize(g, (int(round(g.shape[1] * s)), int(round(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(g.astype(np.float64), cv2.CV_64F).var())


def sharp_ok(s: float, ref: float) -> bool:
    return bool(s >= SHARP_FRAC * ref)


def covered_share(obs, near: float, abs_m: float, rel: float) -> float:
    """Share of the valid observed depths (finite, positive) nearer than `near` by more than max(abs_m, rel * near)."""
    o = np.asarray(obs, float)
    o = o[np.isfinite(o) & (o > 0)]
    if len(o) == 0:
        return 0.0
    return float(np.mean(o < near - max(abs_m, rel * near)))


def uncovered(obs, near: float, abs_m: float, rel: float) -> bool:
    return covered_share(obs, near, abs_m, rel) <= COVER_MAX


def crop_window(box, w: int, h: int) -> tuple[int, int, int]:
    """A square (x0, y0, side) in the frame's pixels: CROP_K x the box's longer side within [CROP_MIN, CROP_MAX] (at a
    512 long side), centred on the box and shifted to lie inside the frame."""
    sc = _scale(w, h)
    u0, v0, u1, v1 = box
    side = CROP_K * max(u1 - u0, v1 - v0)
    side = int(round(min(max(side, CROP_MIN * sc), CROP_MAX * sc, min(w, h))))
    cx, cy = (u0 + u1) / 2, (v0 + v1) / 2
    x0 = int(round(min(max(cx - side / 2, 0), w - side)))
    y0 = int(round(min(max(cy - side / 2, 0), h - side)))
    return x0, y0, side


# -- the readable last sighting (the design's second revision, 20 November 2026; docs/lm-stage1a.md, Q2, "The readable
# last sighting"). The strip's first panel is the last sighting before the absence on which the thing itself is readable,
# by the same kind of tests: R1-R2 on its visible mask, R3 on the whole frame, R4 on what lies around it. Every test reads
# a frame before the absence, where the thing is present whatever its label, so none can respond to the label.

SPECK = 0.05               # R1 on a mask: connected parts under this share of the mask's area are ignored (stray pixels)
RING_FRAC, RING_MIN = 0.15, 3   # R4 on a sighting: the ring around the mask, 15% of its box's shorter side, at least 3 px


def mask_geometric(mask: np.ndarray, w: int, h: int) -> tuple[bool, str | None]:
    """R1 and R2 on a sighting's visible mask (h, w): the box of its parts (specks under SPECK of its area dropped) at
    least MARGIN of the frame's short side from every edge, its shorter side at least MIN_SIDE px at a 512 long side. A
    thing cut by the frame's edge has its mask at the edge, so it fails R1."""
    import cv2
    m = np.asarray(mask, bool)
    if not m.any():
        return False, "no mask"
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= SPECK * m.sum()]
    xs0 = [stats[i, cv2.CC_STAT_LEFT] for i in keep]
    ys0 = [stats[i, cv2.CC_STAT_TOP] for i in keep]
    xs1 = [stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH] for i in keep]
    ys1 = [stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] for i in keep]
    u0, v0, u1, v1 = min(xs0), min(ys0), max(xs1), max(ys1)          # pixel edges: [u0, u1)
    mg = MARGIN * min(w, h)
    if u0 < mg or v0 < mg or u1 > w - mg or v1 > h - mg:
        return False, "at the frame's edge or within the edge band"
    if min(u1 - u0, v1 - v0) < MIN_SIDE * _scale(w, h):
        return False, "too small"
    return True, None


def ring_width(mask: np.ndarray) -> int:
    v, u = np.nonzero(mask)
    return max(RING_MIN, int(round(RING_FRAC * min(u.max() - u.min() + 1, v.max() - v.min() + 1))))


def ring(mask: np.ndarray) -> np.ndarray:
    """The band of pixels around a mask, `ring_width` wide, outside it (cut by the frame)."""
    import cv2
    w = ring_width(mask)
    grown = cv2.dilate(np.asarray(mask, np.uint8), np.ones((2 * w + 1, 2 * w + 1), np.uint8)) > 0
    return grown & ~np.asarray(mask, bool)


def sighting_uncovered(mask: np.ndarray, depth: np.ndarray, rel: float = COVER_REL_EST, abs_m: float = 0.0) -> bool:
    """R4 on a sighting: at most COVER_MAX of the valid depths in the ring around the visible mask are nearer than the
    mask's own 5th-percentile depth by more than max(abs_m, rel x it). Something across the thing (a hand, a nearer
    object) leaves its mask and lies beside what stays visible, nearer; the thing's support and the background lie at or
    behind its near surface. Missing depth counts as uncovered."""
    D = np.asarray(depth, float)
    m = np.asarray(mask, bool)
    own = D[m]
    own = own[np.isfinite(own) & (own > 0)]
    if len(own) == 0:
        return True
    return uncovered(D[ring(m)], float(np.percentile(own, 5)), abs_m=abs_m, rel=rel)


def last_readable(frames, geo, sharp, unc):
    """The latest frame of `frames` (in time order, all at or before the last sighting) passing geo, sharp and unc, the
    later tests run only where the earlier pass: `first_readable` searched backwards. Returns (frame or None, failures)."""
    return first_readable(list(frames)[::-1], geo, sharp, unc)


def first_readable(frames, geo, sharp, unc, max_tests: int | None = None):
    """The first frame of `frames` passing geo (R1-R2), then sharp (R3), then unc (R4), each a callable on a frame;
    the later tests run only where the earlier pass. Returns (frame or None, failures by test)."""
    tried = {"geometry": 0, "sharp": 0, "covered": 0}
    n = 0
    for f in frames:
        if not geo(f):
            tried["geometry"] += 1
            continue
        n += 1
        if max_tests is not None and n > max_tests:
            break
        if not sharp(f):
            tried["sharp"] += 1
            continue
        if not unc(f):
            tried["covered"] += 1
            continue
        return f, tried
    return None, tried
