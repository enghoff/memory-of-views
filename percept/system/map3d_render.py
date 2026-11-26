"""The compiled ray marcher for the 3D static map (`map3d.Map3D.render`;
docs/stage3-map3d.md, "The compiled renderer").

`Map3D.render` marches each pixel's centre ray in voxel steps to the first
positive-to-negative crossing of observed voxels and refines it trilinearly.
`Map3D._render_numpy` does that in vectorised numpy, chunk by chunk, and is
kept as the reference; this module does the same per ray in numba, one ray
per parallel iteration, stopping at the ray's first crossing instead of at
the end of its chunk.

**What is shared, what is compiled.** The rays, their directions in the
world, their axial step and their stretch inside the block index (the slab
test) are computed by the same numpy code for both renderers and handed to
the kernel, so the two start from bit-identical inputs. The kernel compiles
only the march, the voxel lookup, the crossing test and `_refine`'s
trilinear refinement, written as the same arithmetic in the same order as
the numpy reference (no fastmath), so that the depths agree to rounding and
the voxels each ray samples and stops at are the same. The tests
(tests/test_map3d_render.py) hold that to a stated tolerance.

**Why numba.** It installs from PyPI as a wheel with no compiler, the
project already depends on it (numba==0.68.0 in requirements.txt; the
scorer's and the physics references' kernels use it), and the kernel stays
in Python beside the reference it must match. A C++ extension or Cython
would need a build step on every machine (the desktop's Windows included);
Open3D's ray casting renders its own TSDF, not this map's observed-voxel
rule.
"""

from __future__ import annotations

import numba as nb
import numpy as np

CH = 16                 # the numpy reference's chunk, for its sample count only


@nb.njit(cache=True, inline="always")
def _lookup(gx, gy, gz, grid, glo0, glo1, glo2, tsdf, weight):
    """(TSDF, weight, block index) at a global voxel; (1, 0, -1) where the
    voxel is outside the index or its block is unallocated -- as
    `Map3D._sample` answers."""
    bx, by, bz = gx >> 3, gy >> 3, gz >> 3
    lx, ly, lz = gx - bx * 8, gy - by * 8, gz - bz * 8
    flat = (lx * 8 + ly) * 8 + lz
    rx, ry, rz = bx - glo0, by - glo1, bz - glo2
    if rx < 0 or ry < 0 or rz < 0 or rx >= grid.shape[0] or ry >= grid.shape[1] or rz >= grid.shape[2]:
        return 1.0, 0.0, -1
    b = grid[rx, ry, rz]
    if b < 0:
        return 1.0, 0.0, -1
    return np.float64(tsdf[b, flat]), np.float64(weight[b, flat]), b


@nb.njit(cache=True, inline="always")
def _voxel(o, d, s, org, vox):
    """The global voxel holding o + d s (`Map3D._voxels_of`)."""
    gx = np.int64(np.floor(((o[0] + d[0] * s) - org[0]) / vox))
    gy = np.int64(np.floor(((o[1] + d[1] * s) - org[1]) / vox))
    gz = np.int64(np.floor(((o[2] + d[2] * s) - org[2]) / vox))
    return gx, gy, gz


@nb.njit(cache=True)
def _trilinear(px, py, pz, org, vox, grid, glo, tsdf, weight):
    """TSDF at a point by trilinear interpolation, and whether all eight
    voxels about it are observed (`Map3D._trilinear`, one point)."""
    fx = (px - org[0]) / vox - 0.5
    fy = (py - org[1]) / vox - 0.5
    fz = (pz - org[2]) / vox - 0.5
    g0x, g0y, g0z = np.floor(fx), np.floor(fy), np.floor(fz)
    ax, ay, az = fx - g0x, fy - g0y, fz - g0z
    ix, iy, iz = np.int64(g0x), np.int64(g0y), np.int64(g0z)
    val = 0.0
    ok = True
    for c in range(8):
        ox, oy, oz = (c >> 2) & 1, (c >> 1) & 1, c & 1
        t, w, _ = _lookup(ix + ox, iy + oy, iz + oz, grid, glo[0], glo[1], glo[2], tsdf, weight)
        wx = ax if ox == 1 else 1 - ax
        wy = ay if oy == 1 else 1 - ay
        wz = az if oz == 1 else 1 - az
        val += (wx * wy * wz) * t
        ok = ok and (w > 0)
    return val, ok


@nb.njit(cache=True, parallel=True)
def march(o, d, step, s0, n_steps, act, org, vox, grid, glo, tsdf, weight, near, depth_max,
          out, hit_vox, samples):
    """March the active rays `act` (indices into d, step, s0, n_steps; the
    numpy reference's after its slab test). Writes each ray's depth (0 where
    it meets no crossing, or the refined depth falls outside (near,
    depth_max]), the global voxel of the first negative sample of its
    crossing (-1s where none), and the samples the numpy reference would
    have counted for it."""
    mult = np.array([-1.0, 0.0, 1.0, 2.0])
    for a in nb.prange(act.shape[0]):
        r = act[a]
        dr = d[r]
        st = step[r]
        sr = s0[r]
        ns = n_steps[r]
        prev_t = 1.0
        prev_ok = False
        found = -1
        ta = 0.0
        tb = 0.0
        for k in range(ns):
            s = sr + k * st
            gx, gy, gz = _voxel(o, dr, s, org, vox)
            t, w, _ = _lookup(gx, gy, gz, grid, glo[0], glo[1], glo[2], tsdf, weight)
            ok = w > 0
            if prev_ok and ok and prev_t > 0 and t < 0:
                found = k
                ta, tb = prev_t, t
                hit_vox[r, 0], hit_vox[r, 1], hit_vox[r, 2] = gx, gy, gz
                break
            prev_t, prev_ok = t, ok
        if found < 0:
            samples[r] = ns
            continue
        samples[r] = min(ns, (found // CH + 1) * CH)
        # `Map3D._refine`: the crossing between sa and sa + step.
        sa = sr + (found - 1) * st
        if found >= CH:
            # The reference carries its samples as float32 after its first
            # chunk of CH, so there ta - tb is rounded in float32; mirrored.
            den0 = np.float64(np.float32(ta) - np.float32(tb))
        else:
            den0 = ta - tb
        res = sa + st * ta / den0
        vals = np.empty(4)
        oks = np.empty(4, np.bool_)
        ss = np.empty(4)
        for q in range(4):
            ss[q] = sa + st * mult[q]
            vals[q], oks[q] = _trilinear(o[0] + dr[0] * ss[q], o[1] + dr[1] * ss[q], o[2] + dr[2] * ss[q],
                                         org, vox, grid, glo, tsdf, weight)
        for j in range(3):
            if oks[j] and oks[j + 1] and vals[j] > 0 and vals[j + 1] <= 0:
                va, vb = vals[j], vals[j + 1]
                den = va - vb if va - vb > 0 else 1.0
                res = ss[j] + st * va / den
                break
        if res > near and res <= depth_max:
            out[r] = res
