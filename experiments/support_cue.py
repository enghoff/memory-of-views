"""Route 8's support cue (docs/route-support-absence.md): what a remembered
thing's footprint shows in the current frame, read from that frame alone.

The footprint is the region where the thing would appear at its remembered
place (the caller projects it: route 8 uses the depth rule's own hull,
`percept.system.hidden.hull_extent` + `raster`, of the thing's stored view
at its remembered place under the current pose). The *ring* is the band of
pixels around it (`ring`). Two parts read the frame there:

- **Flatness** (`flatness`), from a relative inverse-depth map `rel` (the
  affine-invariant output of a relative depth model, `a / Z + b` with unknown
  a > 0 and b, Z the z-depth). A plane in the scene is linear in inverse
  depth over pixel coordinates -- n . X = c with X = Z K^-1 (u, v, 1) gives
  1 / Z = n . K^-1 (u, v, 1) / c -- and an affine map keeps it linear, so the
  support's plane is fitted to the ring in `rel` directly, robustly (Tukey's
  biweight, iterated from least squares), and the footprint's residuals
  from it are read in the plane's own units: F is the median footprint
  residual divided by the plane's change across the footprint (its gradient
  magnitude times the footprint's extent along the gradient). F is unchanged
  by the map's scale and shift. About 0 when the support continues through
  the footprint (the thing is gone); about 0.5 for an upright thing standing
  there (its surface sits at its base's depth, so its residual grows from 0
  at its base to the plane's change across it at its top); larger for a cover
  nearer than the thing. Positive residuals are nearer (inverse depth grows
  toward the eye). The ring's plane is read as the support only if it is
  nearer toward the image's down (a surface below the eye, facing up); a
  cover that fills the ring is not, and the part abstains there.
- **Appearance** (`appearance`), from the frame: DINOv2 ViT-S/14 with
  registers (the project's pinned checkpoint, `change_flags.flags`'s
  encoder) on a square crop three times the footprint's size about its
  centre, resized to 224; A is the mean, over the footprint's patches, of the
  best cosine similarity to a patch of the ring. High when the support's look
  continues through the footprint.

`combined` is the logistic score of the two, with coefficients fitted on
calibration folds by the study and committed (`experiments/
support_absence_coef.json` once written). Everything here is CPU numpy but
the encoder, and reads only the current frame and the footprint it is given.
"""

from __future__ import annotations

import numpy as np

RING_IN = 2                      # px: the ring starts beyond this dilation (a depth map's blurred edge)
RING_MIN = 8                     # px: the ring's least outer dilation
RING_K = 0.5                     #   else this times sqrt(the footprint's area)
TUKEY_C = 4.685
IRLS_ITERS = 10
N_RING_MIN = 30                  # ring pixels needed to fit the plane
N_FOOT_MIN = 10                  # footprint pixels needed to read it
SLOPE_MIN = 2.0                  # the plane's change across the footprint, in the ring's residual sd: below, abstain
SUPPORT_COS = float(np.cos(np.radians(45)))   # a support's gradient lies within 45 degrees of the image's down
CROP_K = 3.0                     # the appearance crop: this times the footprint's larger side
CROP_MIN = 16                    # px: the least footprint side the crop is built on
SIDE = 224
GRID = 16


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    import cv2
    r = int(r)
    if r <= 0:
        return np.asarray(mask, bool).copy()
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(np.asarray(mask, np.uint8), k).astype(bool)


def ring(foot: np.ndarray) -> np.ndarray:
    """The band around `foot` (H, W) bool: inside its dilation by
    max(RING_MIN, RING_K sqrt(area)) px and outside its dilation by RING_IN px."""
    foot = np.asarray(foot, bool)
    n = int(foot.sum())
    if not n:
        return np.zeros_like(foot)
    r_out = max(RING_MIN, int(round(RING_K * np.sqrt(n))))
    return _dilate(foot, r_out) & ~_dilate(foot, RING_IN)


def fit_plane(u: np.ndarray, v: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """d ~ alpha u + beta v + gamma, robustly: least squares, then Tukey's
    biweight (c = 4.685 of the residuals' MAD-based sd) re-weighted
    IRLS_ITERS times. Returns (alpha, beta, gamma), the inliers' residual
    sd (the MAD-based scale at the end), and the final weights."""
    A = np.stack([u, v, np.ones_like(u)], 1).astype(float)
    d = np.asarray(d, float)
    w = np.ones(len(d))
    coef = np.linalg.lstsq(A, d, rcond=None)[0]
    tiny = 1e-12 * (float(np.ptp(d)) + 1e-30)
    sd = 0.0
    for _ in range(IRLS_ITERS):
        r = d - A @ coef
        sd = 1.4826 * float(np.median(np.abs(r - np.median(r))))
        if sd <= tiny:
            w = (np.abs(r) <= max(tiny, 1e-9 * (np.abs(d).max() + 1e-30))).astype(float)
            if w.sum() >= 3:
                coef = np.linalg.lstsq(A[w > 0], d[w > 0], rcond=None)[0]
            sd = 0.0
            break
        x = r / (TUKEY_C * sd)
        w = np.where(np.abs(x) < 1, (1 - x * x) ** 2, 0.0)
        if (w > 0).sum() < 3:
            break
        sw = np.sqrt(w)
        coef = np.linalg.lstsq(A * sw[:, None], d * sw, rcond=None)[0]
    return coef, float(sd), w


def flatness(rel: np.ndarray, foot: np.ndarray, ring_mask: np.ndarray | None = None,
             down: tuple[float, float] = (0.0, 1.0)) -> dict:
    """The flatness part (module docstring) of relative inverse depth `rel`
    (H, W) at footprint `foot` (H, W) bool, the ring `ring_mask` (default
    `ring(foot)`), `down` the image direction (du, dv) of the world's down
    at the footprint (default straight down the image, an upright camera):
    {"F": float or None, "n_foot", "n_ring", "ok", "why", "slope" (the
    plane's change across the footprint in the ring's residual sd),
    "resid_sd", "grad_down" (the cosine between the plane's gradient and
    `down`)}. F is None (abstain) when the ring or the footprint has too few
    finite pixels ("few"); when the ring's plane is not a support ("not
    support"): a surface below the eye and facing up is nearer toward the
    image's down, so its inverse-depth gradient must lie within 45 degrees of
    `down` -- a cover facing the camera that fills the ring has a flat or
    upward gradient and is not read as the support continuing; or when the
    plane's change across the footprint is under SLOPE_MIN of the ring's
    residual sd ("faint": too rough or too faint a slope to read)."""
    rel = np.asarray(rel, float)
    foot = np.asarray(foot, bool) & np.isfinite(rel)
    rg = (ring(foot) if ring_mask is None else np.asarray(ring_mask, bool)) & np.isfinite(rel) & ~foot
    out = {"F": None, "n_foot": int(foot.sum()), "n_ring": int(rg.sum()), "ok": False, "why": "few",
           "slope": None, "resid_sd": None, "grad_down": None}
    if out["n_ring"] < N_RING_MIN or out["n_foot"] < N_FOOT_MIN:
        return out
    vr, ur = np.nonzero(rg)
    coef, sd, _ = fit_plane(ur + 0.5, vr + 0.5, rel[vr, ur])
    vf, uf = np.nonzero(foot)
    g = float(np.hypot(coef[0], coef[1]))
    dn = np.asarray(down, float)
    dn = dn / max(float(np.hypot(*dn)), 1e-12)
    out["grad_down"] = float((coef[0] * dn[0] + coef[1] * dn[1]) / g) if g > 0 else 0.0
    if g <= 0 or out["grad_down"] < SUPPORT_COS:
        out["why"] = "not support"
        return out
    t = ((uf + 0.5) * coef[0] + (vf + 0.5) * coef[1]) / g          # footprint pixels along the gradient
    extent = float(np.ptp(t)) + 1.0                                  # in pixels, a single row counting one
    change = g * extent
    out["slope"] = change / sd if sd > 0 else float("inf")
    out["resid_sd"] = sd
    if out["slope"] < SLOPE_MIN:
        out["why"] = "faint"
        return out
    r = rel[vf, uf] - (coef[0] * (uf + 0.5) + coef[1] * (vf + 0.5) + coef[2])
    out["F"] = float(np.median(r) / change)
    out["ok"], out["why"] = True, None
    return out


# -- appearance --------------------------------------------------------------------------------------------------

def crop_square(foot: np.ndarray) -> tuple[int, int, int] | None:
    """(x, y, side) of the appearance crop: CROP_K times the footprint's
    larger side (at least CROP_MIN), centred on its bounding box."""
    ys, xs = np.nonzero(foot)
    if not len(ys):
        return None
    side = int(round(CROP_K * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, CROP_MIN)))
    cx, cy = 0.5 * (xs.min() + xs.max() + 1), 0.5 * (ys.min() + ys.max() + 1)
    return int(round(cx - side / 2)), int(round(cy - side / 2)), side


def patch_shares(mask: np.ndarray, sq: tuple[int, int, int]) -> np.ndarray:
    """(GRID, GRID): each patch's share of `mask` inside the crop `sq`
    (out-of-image parts count as outside the mask)."""
    from experiments.change_flags import flags as FL
    m = FL.crop(np.asarray(mask, bool), sq)                          # (224, 224) float, area-resampled
    return m.reshape(GRID, SIDE // GRID, GRID, SIDE // GRID).mean((1, 3))


def appearance_from_tokens(tok: np.ndarray, foot_share: np.ndarray, ring_share: np.ndarray) -> dict:
    """A from one crop's tokens (GRID, GRID, D): footprint patches are those
    at least half inside the footprint (else the one most inside), ring
    patches those at least half in the ring and touching no footprint
    pixel. A is the mean over footprint patches of the best cosine
    similarity to a ring patch; None with no ring patch."""
    t = np.asarray(tok, float).reshape(-1, tok.shape[-1])
    t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    fs, rs = np.asarray(foot_share).ravel(), np.asarray(ring_share).ravel()
    fi = np.nonzero(fs >= 0.5)[0]
    if not len(fi):
        fi = np.array([int(np.argmax(fs))]) if fs.max() > 0 else np.zeros(0, int)
    ri = np.nonzero((rs >= 0.5) & (fs == 0))[0]
    out = {"A": None, "n_foot_patches": int(len(fi)), "n_ring_patches": int(len(ri))}
    if not len(fi) or not len(ri):
        return out
    sim = t[fi] @ t[ri].T
    out["A"] = float(sim.max(1).mean())
    return out


def appearance_inputs(rgb: np.ndarray, foot: np.ndarray, ring_mask: np.ndarray | None = None):
    """(crop (224, 224, 3) uint8, footprint shares, ring shares) for the
    encoder, or None with no footprint."""
    from experiments.change_flags import flags as FL
    foot = np.asarray(foot, bool)
    sq = crop_square(foot)
    if sq is None:
        return None
    rg = ring(foot) if ring_mask is None else np.asarray(ring_mask, bool)
    return FL.crop(np.asarray(rgb), sq), patch_shares(foot, sq), patch_shares(rg & ~foot, sq)


def appearance(rgb: np.ndarray, foot: np.ndarray, ring_mask: np.ndarray | None, encoder) -> dict:
    """A for one footprint; `encoder.tokens((N, 224, 224, 3) uint8) -> (N, 16, 16, D)`
    (`change_flags.flags`' DINOv2 encoder)."""
    got = appearance_inputs(rgb, foot, ring_mask)
    if got is None:
        return {"A": None, "n_foot_patches": 0, "n_ring_patches": 0}
    crop, fs, rs = got
    return appearance_from_tokens(encoder.tokens(crop[None])[0], fs, rs)


# -- the combination ---------------------------------------------------------------------------------------------

def features(F: float | None, A: float | None) -> np.ndarray:
    """The logistic model's inputs: (-F, A, F missing, A missing), a missing
    value entered as 0 with its flag set."""
    return np.array([0.0 if F is None else -float(F), 0.0 if A is None else float(A),
                     float(F is None), float(A is None)])


def combined(F: float | None, A: float | None, coef: dict) -> float:
    """The probability the footprint shows its support continuing (gone):
    logistic of `features` with coef {"w": [4], "b": float, "mean": [4],
    "scale": [4]} (inputs standardised by the fit's mean and scale)."""
    x = (features(F, A) - np.asarray(coef["mean"], float)) / np.asarray(coef["scale"], float)
    z = float(np.dot(np.asarray(coef["w"], float), x) + float(coef["b"]))
    return float(1.0 / (1.0 + np.exp(-z)))
