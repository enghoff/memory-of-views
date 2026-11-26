"""The 3D static map: a stage 3 successor to P3, the floor map, that keeps
what does not move in three dimensions (docs/stage3-map3d.md). It leaves
P3 (`state.FloorMap`) and the B2 system untouched.

**What it consumes.** Each frame: a camera pose in the map's frame (4x4
camera-to-world, OpenCV axes: x right, y down, z forward) with its
uncertainty, or None when the pose source is lost; a depth image in the
map's units (metres on real video, floor units in the own world) for the
square picture whose intrinsics the map was built with, 0 or non-finite
where there is no depth; and a per-pixel *mover* input, a mask or a
probability that the pixel shows something moving. It does not estimate
pose or depth: those come from a declared source (DROID-W in the map
part's design, docs/stage3-space-part.md; truth or a depth camera in the
controls).

**What it keeps.** A sparse voxel map: blocks of BLOCK^3 voxels, allocated
only where some ray has passed, reached through a dense index of blocks
over the explored extent (the index costs a few bytes a block-sized cell of
the extent; the voxels dominate). Each voxel holds a truncated signed
distance (TSDF, in units of the truncation, positive in front of a surface),
its weight, and the last tick it was *observed free*.

**Fusion, static only** (`integrate`). Every allocated voxel in the frame's
view is projected to the pixel under its centre, and the pixel's axial depth
minus the voxel's is its signed distance -- KinectFusion's projective rule
over the voxels already allocated, so free space is carved wherever it is
seen, not only near the surface:
- a pixel judged static (mover probability below MOVER_P) updates the voxels
  from the eye to TRUNC behind its surface -- the surface band with weight
  1 - p, the space in front of it (signed distance beyond TRUNC) towards
  +1 with weight 1;
- a pixel judged a mover updates only the space in front of the mover,
  beyond TRUNC, towards +1: the ray did pass through it, but the mover's
  surface and what stands behind it are never fused;
- each weight is scaled by the pose's and the depth's uncertainty at the
  voxel, VOXEL^2 / (VOXEL^2 + s^2 + s_d^2), s = s_t + depth * s_r, s_d the
  pixel's depth deviation, and the running weight is capped at WEIGHT_MAX,
  so that a static thing moved or removed is carved away: its surface band
  in a view or two, half-way in five, its inside in eight views of the
  space it left (at WEIGHT_MAX = 10, the TSDF decays towards +1 by 10/11 a
  carving view). The views are fused frames -- keyframes in the map part's
  design -- so the latency in ticks is that times the keyframe spacing.

**Observed free, conservatively.** A voxel is observed free at tick t when
its centre lies in front of the *nearest* depth over the pixels its extent
can cover (a minimum filter at the smallest of FREE_RADII pixels that holds
the voxel's projected half-diagonal; a voxel nearer than that is refused) by
more than its half-diagonal, one voxel and two pose deviations, where
each pixel's depth is first brought nearer by two of its own deviations
(the nearest *plausible* surface, so that a long depth is not taken for
free space; Fable's M1); a window
that meets a pixel without depth or the picture's border is refused. Movers'
depths count here: they block. This is P3's free rule carried to depth: the
cell's whole projection in the picture, and nothing nearer over it.

**Readouts, pure.** `render(c2w)`: axial depth at a query pose by marching
each pixel's centre ray in voxel steps to the first positive-to-negative
crossing of observed voxels (any weight: a voxel seen once renders,
however uncertain the pose that saw it; Fable's M2), refined by
trilinear interpolation; 0 where it finds none (SPACE-1's empty pixel, as
`references/space_tsdf.py` answers). Compiled by default (numba,
`map3d_render.py`); the vectorised numpy marcher is kept as the reference
(`backend="numpy"`), and the two agree to rounding (tests/test_map3d_render.py). `last_free(points)` and
`observed_free(points, t, radius)`: the tracks' query, as P3's free cells
answer P4's -- whether every voxel a ball of `radius` about each point
covers was observed free at tick t or later (the map keeps the latest tick
only, as P3 does). `floor_slice(...)`: the floor map as a degenerate case,
for a world with z up -- a cell is occupied where an observed voxel in a
height band above it is inside a surface, and free since the least of its
band's free ticks. `stats()`: memory and per-frame cost.

**Not done here:** pose estimation, depth estimation, relocalisation, loop
closure (a pose source's correction after fusion is not propagated into the
voxels), change flags per region, and colour. The world's up axis matters
only to `floor_slice`.
"""

from __future__ import annotations

import time

import numpy as np
from scipy import ndimage

BLOCK = 8                        # voxels a block side
VOXEL_BYTES = 12                 # TSDF (float32), weight (float32), last free tick (int32)
VOXEL = 0.05                     # map units a voxel (P3's cell in the own world)
TRUNC_VOXELS = 3.0               # the truncation, in voxels
DEPTH_MAX = 8.0                  # map units: depth beyond is not fused, rendered or carved
WEIGHT_MAX = 10.0                # the running weight's cap: a removed thing's band clears in 1-2 views, its inside in 8
MOVER_P = 0.5                    # mover probability from which a pixel's surface is not fused
NEAR = 0.05                      # map units: nothing nearer the eye is fused or called free
FREE_RADII = (1, 2, 4, 8, 16, 32)   # pixels: the minimum filters the free test chooses from
ALLOC_STRIDE = 4                 # pixels: the ray grid that allocates blocks
INDEX_PAD = 4                    # blocks: the index's growth margin


def _pose_sd(pose_cov) -> tuple[float, float]:
    """(translation sd, rotation sd in radians) from None, a pair, or a 6x6
    covariance (translation first) -- each the largest axis's."""
    if pose_cov is None:
        return 0.0, 0.0
    c = np.asarray(pose_cov, float)
    if c.shape == (2,):
        return float(c[0]), float(c[1])
    if c.shape == (6, 6):
        return (float(np.sqrt(max(np.linalg.eigvalsh(c[:3, :3]).max(), 0.0))),
                float(np.sqrt(max(np.linalg.eigvalsh(c[3:, 3:]).max(), 0.0))))
    raise ValueError(f"pose_cov must be None, (sd_t, sd_r) or 6x6, not {c.shape}")


def _wh(size) -> tuple[int, int]:
    """A picture's (width, height) from a side (square) or a (width, height) pair."""
    if np.ndim(size) == 0:
        return int(size), int(size)
    w, h = size
    return int(w), int(h)


class Map3D:
    """The 3D static map (module docstring). `K` and `size`: the picture's
    intrinsics and its side in pixels (the 224-pixel frame's), or its
    (width, height) for a picture that is not square (C-1: the camera's own
    640 x 480), by default the depth's and the render's; `origin`: where the voxel lattice
    starts, so that it can be aligned with another grid (P3's cells)."""

    def __init__(self, K: np.ndarray, size: int, voxel: float = VOXEL, trunc_voxels: float = TRUNC_VOXELS,
                 depth_max: float = DEPTH_MAX, origin=(0.0, 0.0, 0.0), weight_max: float = WEIGHT_MAX,
                 render_backend: str = "numba"):
        self.K = np.asarray(K, float)
        self.size = int(size) if np.ndim(size) == 0 else tuple(int(x) for x in size)
        self.W, self.H = _wh(size)
        self.voxel = float(voxel)
        self.trunc = float(trunc_voxels) * self.voxel
        self.depth_max = float(depth_max)
        self.origin = np.asarray(origin, float)
        self.weight_max = float(weight_max)
        self.render_backend = render_backend                       # "numba" (compiled) or "numpy" (the reference)
        self.half = self.voxel * np.sqrt(3) / 2                  # a voxel's half-diagonal
        l = np.arange(BLOCK ** 3)
        self._local = np.stack([l // BLOCK ** 2, (l // BLOCK) % BLOCK, l % BLOCK], -1)   # flat -> (i, j, k)
        self.reset()

    # ------------------------------------------------------------------ storage

    def reset(self) -> None:
        """Empty the map (a cut)."""
        self.n = 0
        self.tsdf = np.zeros((0, BLOCK ** 3), np.float32)
        self.weight = np.zeros((0, BLOCK ** 3), np.float32)
        self.free_at = np.zeros((0, BLOCK ** 3), np.int32)
        self.bcoord = np.zeros((0, 3), np.int64)
        self.grid = np.full((0, 0, 0), -1, np.int32)             # block coordinates -> block index, or -1
        self.glo = np.zeros(3, np.int64)                          # the block coordinates of grid[0, 0, 0]
        self.counts = {"frames": 0, "frames_lost": 0, "frames_empty": 0, "voxels_updated": 0,
                       "voxels_freed": 0, "rays_rendered": 0, "render_samples": 0}
        self.times = {"integrate": [], "render": []}

    _STATE = ("tsdf", "weight", "free_at", "bcoord", "grid", "glo")

    def snapshot(self) -> dict:
        """A copy of the map's state (for COND-0's deep copy and the like):
        the voxels in use, the block index and the counts."""
        out = {k: getattr(self, k)[:self.n].copy() if k in ("tsdf", "weight", "free_at", "bcoord")
               else getattr(self, k).copy() for k in self._STATE}
        out["n"] = self.n
        out["counts"] = dict(self.counts)
        return out

    def restore(self, snap: dict) -> None:
        """Put back a state taken by `snapshot` (the snapshot stays usable)."""
        for k in self._STATE:
            setattr(self, k, snap[k].copy())
        self.n = int(snap["n"])
        self.counts = dict(snap["counts"])

    def _grow_index(self, lo: np.ndarray, hi: np.ndarray) -> None:
        if self.grid.size:
            old_lo, old_hi = self.glo, self.glo + np.array(self.grid.shape) - 1
            if (lo >= old_lo).all() and (hi <= old_hi).all():
                return
            new_lo = np.where(lo < old_lo, lo - INDEX_PAD, old_lo)
            new_hi = np.where(hi > old_hi, hi + INDEX_PAD, old_hi)
        else:
            new_lo, new_hi = lo - INDEX_PAD, hi + INDEX_PAD
        grid = np.full(tuple(new_hi - new_lo + 1), -1, np.int32)
        if self.grid.size:
            a = self.glo - new_lo
            grid[a[0]:a[0] + self.grid.shape[0], a[1]:a[1] + self.grid.shape[1], a[2]:a[2] + self.grid.shape[2]] = self.grid
        self.grid, self.glo = grid, new_lo

    def _allocate(self, bk: np.ndarray) -> None:
        """Make sure the blocks (m, 3), unique, exist."""
        if not len(bk):
            return
        self._grow_index(bk.min(0), bk.max(0))
        rel = bk - self.glo
        new = bk[self.grid[rel[:, 0], rel[:, 1], rel[:, 2]] < 0]
        if not len(new):
            return
        need = self.n + len(new)
        if need > len(self.tsdf):
            cap = max(need, 2 * len(self.tsdf), 64)
            for name, fill in (("tsdf", 0), ("weight", 0), ("free_at", -1)):
                a = getattr(self, name)
                b = np.full((cap, BLOCK ** 3), fill, a.dtype)
                b[:self.n] = a[:self.n]
                setattr(self, name, b)
            b = np.zeros((cap, 3), np.int64)
            b[:self.n] = self.bcoord[:self.n]
            self.bcoord = b
        ids = np.arange(self.n, need, dtype=np.int32)
        self.bcoord[ids] = new
        r = new - self.glo
        self.grid[r[:, 0], r[:, 1], r[:, 2]] = ids
        self.n = need

    def _voxels_of(self, pts: np.ndarray) -> np.ndarray:
        return np.floor((np.asarray(pts, float) - self.origin) / self.voxel).astype(np.int64)

    def _lookup(self, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Global voxel coordinates (..., 3) -> (block index or -1, flat
        local index)."""
        b = g >> 3 if BLOCK == 8 else np.floor_divide(g, BLOCK)
        l = g - b * BLOCK
        flat = (l[..., 0] * BLOCK + l[..., 1]) * BLOCK + l[..., 2]
        if not self.grid.size:
            return np.full(g.shape[:-1], -1, np.int32), flat
        r = b - self.glo
        shape = np.array(self.grid.shape)
        ok = ((r >= 0) & (r < shape)).all(-1)
        rc = np.where(ok[..., None], r, 0)
        blk = np.where(ok, self.grid[rc[..., 0], rc[..., 1], rc[..., 2]], -1)
        return blk, flat

    def _sample(self, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TSDF and weight at voxels (..., 3); weight 0 where unallocated."""
        blk, flat = self._lookup(g)
        if not self.n:
            return np.ones(blk.shape), np.zeros(blk.shape)
        has = blk >= 0
        bi = np.where(has, blk, 0)
        t = np.where(has, self.tsdf[bi, flat], 1.0)
        w = np.where(has, self.weight[bi, flat], 0.0)
        return t, w

    def _trilinear(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """TSDF at points (n, 3) by trilinear interpolation, and whether all
        eight voxels about each point are observed."""
        f = (np.asarray(pts, float) - self.origin) / self.voxel - 0.5
        g0 = np.floor(f).astype(np.int64)
        a = f - g0
        val = np.zeros(len(pts))
        ok = np.ones(len(pts), bool)
        for c in range(8):
            o = np.array([(c >> 2) & 1, (c >> 1) & 1, c & 1])
            t, w = self._sample(g0 + o)
            wt = np.prod(np.where(o == 1, a, 1 - a), -1)
            val += wt * t
            ok &= w > 0
        return val, ok

    # ------------------------------------------------------------------ fusion

    def _rays(self, K: np.ndarray, size, stride: int = 1, start: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        W, H = _wh(size)
        j, i = np.mgrid[start:H:stride, start:W:stride]
        d = np.stack([(i + 0.5 - K[0, 2]) / K[0, 0], (j + 0.5 - K[1, 2]) / K[1, 1], np.ones(i.shape)], -1)
        return d.reshape(-1, 3), j.ravel(), i.ravel()

    def integrate(self, t: int, depth: np.ndarray, c2w: np.ndarray | None, mover=None, pose_cov=None,
                  depth_sd=None) -> dict:
        """Fuse one frame at tick `t` (module docstring). `mover`: None, a
        boolean mask or a probability per pixel; `pose_cov`: None (exact), a
        pair (translation sd, rotation sd in radians) or a 6x6 covariance;
        `depth_sd`: None (exact), a scalar or a per-pixel standard deviation
        of the depth, in map units. Returns the frame's counts."""
        t0 = time.perf_counter()
        if c2w is None:
            self.counts["frames_lost"] += 1
            return {"lost": True}
        c2w = np.asarray(c2w, float)
        R, o = c2w[:3, :3], c2w[:3, 3]
        depth = np.asarray(depth, float)
        D = np.where(np.isfinite(depth) & (depth > NEAR) & (depth <= self.depth_max), depth, 0.0)
        if not (D > 0).any():
            self.counts["frames_empty"] += 1
            return {"empty": True}
        if mover is None:
            pm = np.zeros(D.shape)
        else:
            pm = np.clip(np.asarray(mover, float), 0.0, 1.0)
        sd_t, sd_r = _pose_sd(pose_cov)
        if depth_sd is None:
            Dsd = np.zeros(D.shape)
        else:
            Dsd = np.broadcast_to(np.maximum(np.nan_to_num(np.asarray(depth_sd, float), nan=0.0), 0.0), D.shape)
        K, vox = self.K, self.voxel
        Wp, Hp = self.W, self.H

        # Allocate the blocks the rays pass through, eye to a truncation behind each surface.
        d, jj, ii = self._rays(K, (Wp, Hp), ALLOC_STRIDE, ALLOC_STRIDE // 2)
        dd = D[jj, ii]
        keep = dd > 0
        if not keep.any():                      # depth only between the grid's samples: nothing to allocate
            self.counts["frames_empty"] += 1
            return {"empty": True}
        d, dd = d[keep] @ R.T, dd[keep]
        step = BLOCK * vox / 2 / np.linalg.norm(d, axis=1).max()
        s = np.arange(NEAR, dd.max() + self.trunc + step, step)
        pts = o + d[:, None, :] * s[None, :, None]
        pts = pts[s[None, :] <= (dd + self.trunc)[:, None]]
        bk = np.unique(self._voxels_of(pts) // BLOCK, axis=0)
        self._allocate(bk)

        # The allocated blocks that can meet the view.
        rb = BLOCK * vox * np.sqrt(3) / 2
        cen = self.origin + (self.bcoord[:self.n] + 0.5) * BLOCK * vox
        pc = (cen - o) @ R
        z = pc[:, 2]
        zs = np.maximum(z, 1e-6)
        u, v = K[0, 0] * pc[:, 0] / zs + K[0, 2], K[1, 1] * pc[:, 1] / zs + K[1, 2]
        grow = K[0, 0] * rb / zs
        near = z <= rb
        cand = (z > -rb) & (z - rb <= self.depth_max) & (
            near | ((u >= -grow) & (u <= Wp + grow) & (v >= -grow) & (v <= Hp + grow)))
        idx = np.flatnonzero(cand)

        # Every voxel of those blocks, projected.
        P = self.origin + (self.bcoord[idx][:, None, :] * BLOCK + self._local[None] + 0.5) * vox
        pc = (P - o) @ R
        z = pc[..., 2]
        zs = np.maximum(z, 1e-6)
        u, v = K[0, 0] * pc[..., 0] / zs + K[0, 2], K[1, 1] * pc[..., 1] / zs + K[1, 2]
        inside = (z > NEAR) & (u >= 0) & (u < Wp) & (v >= 0) & (v < Hp)
        pu = np.clip(np.floor(u), 0, Wp - 1).astype(int)
        pv = np.clip(np.floor(v), 0, Hp - 1).astype(int)
        Dv = np.where(inside, D[pv, pu], 0.0)
        p = pm[pv, pu]
        sdf = Dv - z
        sig = sd_t + sd_r * z
        wpose = vox ** 2 / (vox ** 2 + sig ** 2 + Dsd[pv, pu] ** 2)
        seen = inside & (Dv > 0)
        static = p < MOVER_P
        front = sdf > self.trunc
        upd = seen & ((static & (sdf >= -self.trunc)) | (~static & front))
        obs = np.clip(sdf / self.trunc, -1.0, 1.0)
        w = wpose * np.where(front, 1.0, 1.0 - p)

        T, W = self.tsdf[idx], self.weight[idx]
        Wn = W + w
        Tn = (T * W + obs * w) / np.where(Wn > 0, Wn, 1.0)
        self.tsdf[idx] = np.where(upd, Tn, T).astype(np.float32)
        self.weight[idx] = np.where(upd, np.minimum(Wn, self.weight_max), W).astype(np.float32)

        # Observed free: in front of the nearest depth the voxel's extent can cover, by the margin.
        # Each depth brought nearer by two of its deviations first: the nearest plausible surface.
        Dz = np.where(D > 0, np.maximum(D - 2 * Dsd, 1e-6), 0.0).astype(np.float32)
        rpx = K[0, 0] * self.half / zs
        level = np.searchsorted(np.array(FREE_RADII), rpx)          # the smallest radius holding it
        Dm = np.zeros(z.shape)
        for k, r in enumerate(FREE_RADII):
            sel = inside & (level == k)
            if sel.any():
                mf = ndimage.minimum_filter(Dz, size=2 * r + 1, mode="constant", cval=0.0)
                Dm[sel] = mf[pv[sel], pu[sel]]
        free = inside & (Dm > 0) & (Dm - z > self.half + vox + 2 * sig)
        fa = self.free_at[idx]
        self.free_at[idx] = np.where(free, t, fa)

        nu, nf = int(upd.sum()), int(free.sum())
        self.counts["frames"] += 1
        self.counts["voxels_updated"] += nu
        self.counts["voxels_freed"] += nf
        self.times["integrate"].append(time.perf_counter() - t0)
        return {"blocks_in_view": len(idx), "voxels_updated": nu, "voxels_free": nf}

    # ------------------------------------------------------------------ readouts (pure)

    def render(self, c2w: np.ndarray, K: np.ndarray | None = None, size: int | None = None,
               backend: str | None = None) -> np.ndarray:
        """Axial depth (size, size) of the static map at a camera-to-world
        pose; 0 where no observed surface is met within DEPTH_MAX.
        `backend`: "numba" (the compiled marcher, map3d_render.py) or
        "numpy" (the reference); None takes the map's `render_backend`."""
        return self.render_hits(c2w, K, size, backend)[0]

    def render_hits(self, c2w: np.ndarray, K: np.ndarray | None = None, size: int | None = None,
                    backend: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """`render`, with the voxel each pixel's crossing was found at: the
        global voxel coordinates (size, size, 3) of the first negative
        sample of the first crossing, -1s where the ray found none (a
        crossing whose refined depth falls outside (NEAR, DEPTH_MAX] keeps
        its voxel and renders 0)."""
        t0 = time.perf_counter()
        backend = self.render_backend if backend is None else backend
        if backend not in ("numba", "numpy"):
            raise ValueError(f"backend must be 'numba' or 'numpy', not {backend!r}")
        K = self.K if K is None else np.asarray(K, float)
        Wr, Hr = _wh(self.size if size is None else size)
        n = Wr * Hr
        out = np.zeros(n)
        hit = np.full((n, 3), -1, np.int64)
        if not self.n:
            self.times["render"].append(time.perf_counter() - t0)
            return out.reshape(Hr, Wr), hit.reshape(Hr, Wr, 3)
        o, d, step, s0, act, n_steps = self._render_rays(c2w, K, (Wr, Hr))
        if backend == "numpy":
            samples = self._march_numpy(o, d, step, s0, act, n_steps, out, hit)
        else:
            from percept.system import map3d_render
            per_ray = np.zeros(n, np.int64)
            map3d_render.march(o, np.ascontiguousarray(d), step, s0, n_steps.astype(np.int64),
                               act.astype(np.int64), self.origin, self.voxel, self.grid, self.glo,
                               self.tsdf, self.weight, NEAR, self.depth_max, out, hit, per_ray)
            samples = int(per_ray.sum())
        out = np.where((out > NEAR) & (out <= self.depth_max), out, 0.0)
        self.counts["rays_rendered"] += n
        self.counts["render_samples"] += samples
        self.times["render"].append(time.perf_counter() - t0)
        return out.reshape(Hr, Wr), hit.reshape(Hr, Wr, 3)

    def _render_rays(self, c2w, K, S):
        """The rays both renderers march: the eye, each pixel's world
        direction (forward component 1), its axial voxel step, its start in
        the index's extent (a slab test, clipped to [NEAR, DEPTH_MAX]), the
        rays that enter it and how many samples each takes. Arrays of n = W x H
        except n_steps, which follows `act`... expanded to n here."""
        c2w = np.asarray(c2w, float)
        d, _, _ = self._rays(K, S)
        d = d @ c2w[:3, :3].T
        o = c2w[:3, 3].copy()
        vox = self.voxel
        step = vox / np.linalg.norm(d, axis=1)              # axial steps of a voxel along each ray
        lo = self.origin + self.glo * BLOCK * vox
        hi = lo + np.array(self.grid.shape) * BLOCK * vox
        with np.errstate(divide="ignore", invalid="ignore"):
            t1, t2 = (lo - o) / d, (hi - o) / d
        tin = np.nanmax(np.where(np.isnan(t1), -np.inf, np.minimum(t1, t2)), 1)
        tout = np.nanmin(np.where(np.isnan(t1), np.inf, np.maximum(t1, t2)), 1)
        s0 = np.maximum(tin, NEAR)
        s1 = np.minimum(tout, self.depth_max)
        act = np.flatnonzero(s1 > s0)
        n_steps = np.zeros(len(d), np.int64)
        n_steps[act] = np.ceil((s1[act] - s0[act]) / step[act]).astype(int) + 1
        return o, d, step, s0, act, n_steps

    def _march_numpy(self, o, d, step, s0, act, n_steps_all, out, hit) -> int:
        """The reference marcher, vectorised over rays in chunks of CH
        samples; fills `out` and `hit` in place and returns the samples
        taken."""
        n_steps = n_steps_all[act]
        prev_t = np.ones(len(act))
        prev_ok = np.zeros(len(act), bool)
        k0, CH = 0, 16
        samples = 0
        while len(act):
            ks = k0 + np.arange(CH)
            s = s0[act, None] + ks[None, :] * step[act, None]          # (na, CH)
            within = ks[None, :] < n_steps[:, None]
            pts = o + d[act, None, :] * s[..., None]
            g = self._voxels_of(pts)
            tv, wv = self._sample(g)
            ok = (wv > 0) & within
            samples += int(within.sum())
            T = np.concatenate([prev_t[:, None], tv], 1)
            O = np.concatenate([prev_ok[:, None], ok], 1)
            cross = O[:, :-1] & O[:, 1:] & (T[:, :-1] > 0) & (T[:, 1:] < 0)
            found = cross.any(1)
            if found.any():
                h = np.flatnonzero(found)
                j = cross[h].argmax(1)                               # the first crossing: between j-1 and j
                sa = s0[act[h]] + (k0 + j - 1) * step[act[h]]
                out[act[h]] = self._refine(o, d[act[h]], sa, step[act[h]], T[h, j], T[h, j + 1])
                hit[act[h]] = g[h, j]
            done = found | ~within[:, -1]
            prev_t, prev_ok = tv[:, -1], ok[:, -1]
            keep = ~done
            act, n_steps, prev_t, prev_ok = act[keep], n_steps[keep], prev_t[keep], prev_ok[keep]
            k0 += CH
        return samples

    def _refine(self, o, d, sa, step, ta, tb) -> np.ndarray:
        """The crossing between axial depths sa and sa + step on rays d:
        trilinear values at four points across it, the first + to - change
        interpolated; the nearest voxels' values where none is found."""
        out = sa + step * ta / (ta - tb)
        ss = sa[:, None] + step[:, None] * np.array([-1.0, 0.0, 1.0, 2.0])[None]
        val, ok = self._trilinear((o + d[:, None, :] * ss[..., None]).reshape(-1, 3))
        val, ok = val.reshape(ss.shape), ok.reshape(ss.shape)
        c = ok[:, :-1] & ok[:, 1:] & (val[:, :-1] > 0) & (val[:, 1:] <= 0)
        has = c.any(1)
        j = c.argmax(1)
        r = np.arange(len(sa))
        va, vb = val[r, j], val[r, j + 1]
        tri = ss[r, j] + step * va / np.where(va - vb > 0, va - vb, 1.0)
        return np.where(has, tri, out)

    def last_free(self, pts: np.ndarray) -> np.ndarray:
        """The last tick each point's voxel was observed free, -1 if never."""
        pts = np.asarray(pts, float)
        blk, flat = self._lookup(self._voxels_of(pts))
        if not self.n:
            return np.full(blk.shape, -1, np.int64)
        has = blk >= 0
        return np.where(has, self.free_at[np.where(has, blk, 0), flat], -1).astype(np.int64)

    def observed_free(self, pts: np.ndarray, t: int, radius: float = 0.0) -> np.ndarray:
        """Whether each point (n, 3) -- with a ball of `radius` about it, the
        voxels it covers sampled a voxel apart -- was observed free at tick
        `t` or later."""
        pts = np.asarray(pts, float).reshape(-1, 3)
        if radius <= 0:
            return self.last_free(pts) >= t
        r = int(np.ceil(radius / self.voxel))
        g = np.stack(np.meshgrid(*[np.arange(-r, r + 1)] * 3, indexing="ij"), -1).reshape(-1, 3) * self.voxel
        g = g[np.linalg.norm(g, axis=1) <= radius]
        lf = self.last_free((pts[:, None, :] + g[None]).reshape(-1, 3)).reshape(len(pts), len(g))
        return (lf >= t).all(1)

    def floor_slice(self, origin_xy, cell: float, shape: tuple, z_lo: float, z_hi: float
                    ) -> tuple[np.ndarray, np.ndarray]:
        """The floor map read from the 3D map, world z up: cells of `cell`
        from `origin_xy`, `shape` cells; each cell's voxel centres with
        heights in [z_lo, z_hi] (sampled a voxel apart across the cell).
        Returns (occupied: an observed voxel of the band lies inside a
        surface; free_at: the least last-free tick over the band, -1 if any
        was never observed free)."""
        n = max(1, int(round(cell / self.voxel)))
        sub = (np.arange(n) + 0.5) * cell / n
        gz0 = int(np.ceil((z_lo - self.origin[2]) / self.voxel - 0.5))
        gz1 = int(np.floor((z_hi - self.origin[2]) / self.voxel - 0.5))
        zs = self.origin[2] + (np.arange(gz0, gz1 + 1) + 0.5) * self.voxel
        occ = np.zeros(shape, bool)
        free = np.full(shape, np.iinfo(np.int64).max, np.int64)
        I, J = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
        for a in sub:
            for b in sub:
                for z in zs:
                    p = np.stack([origin_xy[0] + I * cell + a, origin_xy[1] + J * cell + b, np.full(I.shape, z)], -1)
                    g = self._voxels_of(p)
                    tv, wv = self._sample(g)
                    occ |= (wv > 0) & (tv < 0)
                    free = np.minimum(free, self.last_free(p.reshape(-1, 3)).reshape(shape))
        return occ, np.where(free == np.iinfo(np.int64).max, -1, free)

    def stats(self) -> dict:
        """Memory (the voxels in use and the block index) and per-frame cost
        (wall-clock seconds, and the deterministic counts)."""
        vb = self.n * BLOCK ** 3 * VOXEL_BYTES
        ib = int(self.grid.nbytes)
        cap = len(self.tsdf) * BLOCK ** 3 * VOXEL_BYTES + self.bcoord.nbytes + ib
        ti, tr = self.times["integrate"], self.times["render"]
        return {"blocks": self.n, "voxels": self.n * BLOCK ** 3, "voxel_bytes": vb, "index_bytes": ib,
                "bytes": vb + ib, "allocated_bytes": cap,
                "integrate_s_last": ti[-1] if ti else 0.0, "integrate_s_mean": float(np.mean(ti)) if ti else 0.0,
                "render_s_last": tr[-1] if tr else 0.0, "render_s_mean": float(np.mean(tr)) if tr else 0.0,
                **self.counts}
