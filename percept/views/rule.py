"""The hidden-or-gone rule of the memory of views (docs/memory-of-views.md, section 2): from the remembered view's
region and a two-view reconstruction, is there free space where the thing was?

The remembered region's mask is lifted to a place, a radius and a contour in space with the remembered view's
depth; the hull of that contour is projected into the current view (the footprint); and at each of nine margins the
rule reads **the free share**: the part of the footprint whose depth in the current view lies beyond the
remembered place by more than the margin, a x the thing's radius + b x 5% of the place's depth, for a in (0, 0.5,
1) and b in (0, 1, 2). A thing still at its place and covered shows a surface in front of the place; a thing taken
away shows what was behind it. `call` says gone when the share at the calibrated margin reaches the calibrated
threshold.

This is study G's `look` (experiments/revisit_geometry.py) with route 8's `lift` and `free_shares`
(experiments/support_real.py), on the hidden-thing geometry of `percept/system/hidden.py`; the study function's
truth argument (the thing's true centre, for a diagnostic) is not taken here. Held to the study function by
tests/test_views_golden.py.

Depth is multiplied by the calibration's scale before anything is read (`depth * float32(scale)`, as the studies
did); the cameras are the reconstruction's own, whether they were given to the model as priors or estimated by it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from percept.system import hidden as HD
from percept.system import loop as LP

AB_GRID = tuple((a, b) for a in (0.0, 0.5, 1.0) for b in (0.0, 1.0, 2.0))   # the margins: a radii + b x 5% of depth
NAB = len(AB_GRID)
NEAR = 0.1            # metres: the hull is cut at this distance in front of the current camera
STATUS = ("ok", "no depth", "no lift", "no extent", "no footprint")


@dataclass
class Evidence:
    """What the rule read for one query. `status` is "ok" when a footprint was read; otherwise why not, and the
    rule's call is then the fixed "not gone"."""
    status: str
    has_foot: bool
    u_ab: np.ndarray               # (9,) the free share at each margin of AB_GRID
    n_foot: int = 0                # the footprint's pixels in the current view
    cons: float = float("nan")     # the footprint's median (depth - place depth) / place depth
    place: np.ndarray | None = None    # the remembered place, in the reconstruction's frame
    radius: float = float("nan")

    def record(self) -> dict:
        return {"status": self.status, "has_footprint": bool(self.has_foot), "footprint_px": int(self.n_foot),
                "free_share": [None if not np.isfinite(x) else float(x) for x in self.u_ab],
                "depth_residual": None if not np.isfinite(self.cons) else float(self.cons)}


def lift(mask, depth, K, c2w):
    """A mask and metric depth as a place, a radius and a view of its contour in space; None when the mask has too
    few pixels with depth or no usable contour."""
    got = LP.lift(mask, depth, K, c2w, LP.Settings())
    if got is None:
        return None
    place, cov, radius = got
    V = HD.view_from_mask(mask, depth, K, c2w, place, radius, float(cov[0, 0]) ** 0.5, HD.Settings())
    return None if V is None else (place, radius, V)


def free_shares(E, K, w2c, size, D, place, radius) -> np.ndarray:
    """The footprint's free share at every margin of AB_GRID, normalised as `hidden.absent` normalises it."""
    Em = HD.raster(E, size)
    n_img = int(Em.sum())
    if not n_img:
        return np.zeros(NAB)
    z = float(HD._to_camera(K, w2c, np.asarray(place, float)[None])[1][0])
    Dv = np.where(np.isfinite(D), D, -np.inf)[Em]
    out = []
    for a, b in AB_GRID:
        free = Dv > z + a * float(radius) + b * 0.05 * z
        out.append(E.front * free.sum() / max(E.area, n_img))
    return np.asarray(out)


def evidence(mask, depth_remembered, K_remembered, c2w_remembered, depth_current, K_current, c2w_current,
             size: tuple) -> Evidence:
    """Lift the mask in the remembered view, find its footprint in the current view and read the free shares
    there. `size` is the current view's (width, height); depths are metric (already scaled)."""
    if depth_remembered is None or depth_current is None:
        return Evidence("no depth", False, np.full(NAB, np.nan))
    got = lift(mask, depth_remembered, K_remembered, c2w_remembered)
    if got is None:
        return Evidence("no lift", False, np.zeros(NAB))
    place, radius, V = got
    w2c = np.linalg.inv(c2w_current)
    E = HD.hull_extent(V, place, K_current, w2c, near=NEAR)
    if E is None:
        return Evidence("no extent", False, np.zeros(NAB), place=place, radius=radius)
    foot = HD.raster(E, size)
    n = int(foot.sum())
    if not foot.any():
        return Evidence("no footprint", False, np.zeros(NAB), n, place=place, radius=radius)
    u = free_shares(E, K_current, w2c, size, depth_current, place, radius)
    zp = float(HD._to_camera(K_current, w2c, np.asarray(place, float)[None])[1][0])
    dv = depth_current[foot]
    dv = dv[np.isfinite(dv) & (dv > 0)]
    cons = float(np.median((dv - zp) / zp)) if len(dv) and zp > 0 else float("nan")
    return Evidence("ok", True, u, n, cons, place, radius)


def from_reconstruction(mask, recon, scale: float) -> Evidence:
    """The rule on a two-view reconstruction (`percept.views.twoview.Reconstruction`): view 0 remembered, view 1
    current, each depth multiplied by `scale`."""
    s = np.float32(scale)
    d0, d1 = recon.depth
    d0 = None if d0 is None else np.asarray(d0, np.float32) * s
    d1 = None if d1 is None else np.asarray(d1, np.float32) * s
    return evidence(mask, d0, recon.K[0], recon.c2w[0], d1, recon.K[1], recon.c2w[1], recon.size)


def call(ev: Evidence, margin_index: int, threshold: float) -> bool:
    """Gone when there is a footprint and its free share at the margin reaches the threshold."""
    u = ev.u_ab[int(margin_index)]
    return bool(ev.has_foot and np.isfinite(u) and u >= threshold)
