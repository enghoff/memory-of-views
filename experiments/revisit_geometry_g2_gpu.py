"""Study G2 (docs/study-g2-clean-model.md): the GPU stage. MapAnything (Meta, arXiv 2509.13414), a
multi-view metric reconstruction model whose Apache-2.0 checkpoint lists no Aria Digital Twin (ADT)
data in its training, on the frames study G read (route 8's rectified ADT development frames), and
on route 1's simulated scenes for the stage beside the reading (`revisit_geometry_g2_sim.py`).

**The inference contract** (the design's, checked against MapAnything's code at `MA_COMMIT`):
  - inputs: each 512 x 512 frame as RGB, resized by MapAnything's own `preprocess_inputs` to 518 x 518
    (bicubic; its fixed mapping for a square image, a multiple of the 14-pixel patch); the project's
    intrinsics (pixel centres at index + 0.5) handed over in OpenCV's convention (centres at integer
    index) and scaled with the resize by the same code (`k_model` states the result and the wrapper
    refuses a difference); poses as ADT's camera-to-world in OpenCV's axes with the metric flag set,
    the first view (the stored frame L) the reference.
  - passes: `main` the (L, t) pair with intrinsics and poses (arm G1M); `solo` each view alone with
    its intrinsics only (G1M-solo: one view's own pose would be the identity at a zero baseline, which
    MapAnything encodes as the logarithm of a zero translation norm, an input outside its training,
    so the view is given what the pair's view is given besides the relative pose: its intrinsics);
    `own` the pair with no camera input at all, read in the model's own poses and intrinsics
    (G1M-own). The non-commercial checkpoint runs `main` and `solo`.
  - outputs: each view's camera-Z depth (`depth_z`, the z of `pts3d_cam`, with the model's predicted
    metric factor already applied: used as it comes, never scaled again here); masking off
    (`apply_mask=False`, `mask_edges=False`, no confidence mask), so only non-finite or non-positive
    pixels are invalid; they are carried as NaN (no depth) and their share recorded; each map is
    resized from 518 back to 512 bilinearly (`back_to_size`), as DA3's were.
  - precision as chosen by the speed and precision check (`speed`; fp32 means no autocast).

Per sequence and checkpoint, `<out>/<ckpt>/<seq>/m.npz` (float16 maps), DONE written last; a
sequence done is skipped on a rerun. Model snapshots are pinned (`REVISION`) and recorded.

    python experiments/revisit_geometry_g2_gpu.py run <frames_root> <out_root> --ckpt apache [--precision fp32]
    python experiments/revisit_geometry_g2_gpu.py speed <frames_dir> <out.json> [--precision fp32]
    python experiments/revisit_geometry_g2_gpu.py diag <frames_dir> <out.json>   (rendered-depth input, shuffled poses)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

MA_COMMIT = "3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9"     # github.com/facebookresearch/map-anything
CKPT = {"apache": "facebook/map-anything-apache", "nc": "facebook/map-anything"}
REVISION = {"facebook/map-anything-apache": "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a",
            "facebook/map-anything": "a1d87e9086706fb9974f3be5a3e3a0ca5401c5aa"}
PASSES = {"apache": ("main", "solo", "own"), "nc": ("main", "solo")}
SIZE = 512                                  # the harness's frames (support_real.SIZE)
PROC = 518                                  # MapAnything's size for a square image
PRECISIONS = ("fp32", "bf16")
K_TOL = 1e-4                                # pixels: MapAnything's own intrinsics transform against `k_model`


# -- the contract's pure parts (tested without the model) ---------------------------------------------------------

def k_model(K, n_in: int = SIZE, n_out: int = PROC) -> np.ndarray:
    """The project's intrinsics for an n_in image (pixel centres at index + 0.5) as MapAnything's
    preprocessing gives them for the image resized to n_out: focal and principal point scaled by
    n_out / n_in in the centres-at-half convention, then moved to OpenCV's (centres at index)."""
    Km = np.array(K, float)
    Km[:2, :] *= n_out / n_in
    Km[0, 2] -= 0.5
    Km[1, 2] -= 0.5
    return Km


def k_project(Km, n_model: int = PROC, n_out: int = SIZE) -> np.ndarray:
    """`k_model`'s inverse: MapAnything's intrinsics at n_model as the project's at n_out."""
    K = np.array(Km, float)
    K[0, 2] += 0.5
    K[1, 2] += 0.5
    K[:2, :] *= n_out / n_model
    return K


def back_to_size(d, n: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    """(V, h, w) depth maps at the model's size, resized to n x n bilinearly (half-pixel centres, as
    DA3's maps were) with invalid pixels (non-finite or not positive) kept out: depth times validity
    and validity are resized alike and divided, so an all-valid map is plain bilinear (to rounding);
    a pixel whose resized validity is under one half is NaN. Returns (maps, each view's share of
    invalid pixels at the model's size)."""
    import torch
    d = np.asarray(d, np.float32)
    ok = np.isfinite(d) & (d > 0)
    x = torch.as_tensor(np.where(ok, d, 0.0).astype(np.float32))[:, None]
    w = torch.as_tensor(ok.astype(np.float32))[:, None]
    xs = torch.nn.functional.interpolate(x, size=(n, n), mode="bilinear", align_corners=False)[:, 0].numpy()
    ws = torch.nn.functional.interpolate(w, size=(n, n), mode="bilinear", align_corners=False)[:, 0].numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(ws >= 0.5, xs / np.maximum(ws, 1e-6), np.nan)
    return out.astype(np.float32), 1.0 - ok.reshape(len(d), -1).mean(1)


def _np(x) -> np.ndarray:
    return x.detach().float().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def adapt(preds: list, n: int = SIZE) -> dict:
    """MapAnything's per-view outputs (`infer`'s dicts, a batch of one) as the harness reads them:
    each view's camera-Z depth at n x n (NaN where invalid) and its share of invalid pixels, the
    predicted camera-to-world poses (OpenCV axes, in the frame of view 0, metres at the model's own
    scale) and intrinsics at n in the project's convention, and the predicted metric factor."""
    dz = np.stack([_np(p["depth_z"])[0, ..., 0] for p in preds])
    h, w = dz.shape[-2:]
    if h != w:
        raise ValueError(f"model maps {h} x {w}: the contract is square")
    depth, bad = back_to_size(dz, n)
    return {"depth": depth.astype(np.float16), "invalid": bad,
            "c2w": np.stack([_np(p["camera_poses"])[0] for p in preds]).astype(float),
            "K": np.stack([k_project(_np(p["intrinsics"])[0], h, n) for p in preds]),
            "metric": float(_np(preds[0]["metric_scaling_factor"]).ravel()[0])}


# -- the model -----------------------------------------------------------------------------------------------

class MapAnythingModel:
    """One pinned checkpoint through MapAnything's own `preprocess_inputs` and `infer`, under the
    contract above."""

    def __init__(self, ckpt: str, dev: str, precision: str = "fp32"):
        import subprocess

        import mapanything
        import torch
        from huggingface_hub import HfApi
        from mapanything.models import MapAnything
        if precision not in PRECISIONS:
            raise SystemExit(f"precision {precision} not one of {PRECISIONS}")
        repo = CKPT[ckpt]
        self.torch, self.dev, self.precision, self.ckpt = torch, dev, precision, ckpt
        self.model = MapAnything.from_pretrained(repo, revision=REVISION[repo]).to(dev).eval()
        info = HfApi().model_info(repo, revision=REVISION[repo])
        src = Path(mapanything.__file__).resolve().parents[1]
        code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True, text=True).stdout.strip()
        self.ident = {"ckpt": ckpt, "repo": repo, "commit": info.sha, "code": code,
                      "card": torch.cuda.get_device_name(0) if dev == "cuda" else dev, "torch": torch.__version__,
                      "precision": precision, "proc": PROC, "masks": "off"}
        if info.sha != REVISION[repo]:
            raise SystemExit(f"{repo}: {info.sha}, pinned {REVISION[repo]}")
        if code != MA_COMMIT:
            raise SystemExit(f"MapAnything's code at {code}, pinned {MA_COMMIT}")

    def views(self, imgs: list, K=None, c2w=None, depth=None) -> list:
        """The views as MapAnything's preprocessing makes them, the intrinsics checked against `k_model`."""
        from mapanything.utils.image import preprocess_inputs
        torch = self.torch
        raw = []
        for k, im in enumerate(imgs):
            v = {"img": np.ascontiguousarray(im)}
            if K is not None:
                v["intrinsics"] = k_model(K, SIZE, SIZE).astype(np.float32)
            if c2w is not None:
                v["camera_poses"] = np.asarray(c2w[k], np.float32)
                v["is_metric_scale"] = torch.tensor([True])
            if depth is not None:
                v["depth_z"] = np.asarray(depth[k], np.float32)
            raw.append(v)
        pv = preprocess_inputs(raw)
        for v in pv:
            if tuple(v["img"].shape[-2:]) != (PROC, PROC):
                raise SystemExit(f"preprocessing gave {tuple(v['img'].shape[-2:])}, the contract is {PROC}")
            if K is not None and not np.allclose(_np(v["intrinsics"])[0], k_model(K, SIZE, PROC), atol=K_TOL):
                raise SystemExit(f"MapAnything's intrinsics {_np(v['intrinsics'])[0].tolist()} are not k_model's")
        return pv

    def run(self, imgs: list, K=None, c2w=None, depth=None) -> dict:
        """One forward over `imgs` (one or two RGB frames): with K, the intrinsics; with c2w, the
        poses; with `depth` (a diagnostic only), each view's camera-Z depth as input too."""
        pv = self.views(imgs, K, c2w, depth)
        own = K is None and c2w is None
        preds = self.model.infer(pv, memory_efficient_inference=False, use_amp=self.precision != "fp32",
                                 amp_dtype="bf16", apply_mask=False, mask_edges=False, apply_confidence_mask=False,
                                 ignore_calibration_inputs=own, ignore_pose_inputs=c2w is None,
                                 ignore_depth_inputs=depth is None)
        return adapt(preds)


# -- one sequence ----------------------------------------------------------------------------------------------

def needs(S, rows: list) -> tuple[list, list]:
    """A sequence's distinct (L, t) pairs and the distinct frames its rows lift at or read."""
    pairs = sorted({(int(S.rows[i]["L"]), int(S.rows[i]["t"])) for i in rows})
    return pairs, sorted({f for p in pairs for f in p})


def run_seq(frames_dir: Path, out: Path, model: MapAnythingModel, limit: int | None = None) -> dict:
    import revisit_geometry_gpu as GG
    import support_real as SR
    t0 = time.time()
    S = SR.Seq(frames_dir, None)
    z = np.load(frames_dir / "frames.npz")
    rows = GG.eligible_rows(S)
    if limit:
        rows = rows[:limit]
    pairs, frames = needs(S, rows)
    c2w = {f: S.c2w[S.pos[f]] for f in frames}
    cache: dict = {}

    def img(f):
        if f not in cache:
            if len(cache) > 400:
                cache.clear()
            cache[f] = GG.rgb_of(S, z, f)
        return cache[f]

    res: dict = {"rows": np.array(rows, np.int64), "p_L": np.array([p[0] for p in pairs], np.int64),
                 "p_t": np.array([p[1] for p in pairs], np.int64), "solo_f": np.array(frames, np.int64)}
    passes = PASSES[model.ckpt]
    secs = {}
    if "solo" in passes:
        t1 = time.time()
        d = np.zeros((len(frames), SIZE, SIZE), np.float16)
        bad, ms = np.zeros(len(frames)), np.zeros(len(frames))
        for n, f in enumerate(frames):
            o = model.run([img(f)], S.K)
            d[n], bad[n], ms[n] = o["depth"][0], o["invalid"][0], o["metric"]
        res |= {"solo_d": d, "solo_bad": bad, "solo_ms": ms}
        secs["solo"] = time.time() - t1
    for kind in ("main", "own"):
        if kind not in passes:
            continue
        t1 = time.time()
        dL = np.zeros((len(pairs), SIZE, SIZE), np.float16)
        dt = np.zeros_like(dL)
        bad, ms = np.zeros((len(pairs), 2)), np.zeros(len(pairs))
        cw, Kp = np.zeros((len(pairs), 2, 4, 4)), np.zeros((len(pairs), 2, 3, 3))
        for n, (L, t) in enumerate(pairs):
            o = model.run([img(L), img(t)], S.K, [c2w[L], c2w[t]]) if kind == "main" else model.run([img(L), img(t)])
            dL[n], dt[n], bad[n], ms[n], cw[n], Kp[n] = o["depth"][0], o["depth"][1], o["invalid"], o["metric"], o["c2w"], o["K"]
        res |= {f"{kind}_dL": dL, f"{kind}_dt": dt, f"{kind}_bad": bad, f"{kind}_ms": ms}
        if kind == "own":
            res |= {"own_c2w": cw, "own_K": Kp}
        secs[kind] = time.time() - t1
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "m.tmp.npz", **res, ident=np.array(json.dumps(model.ident | {"passes": list(passes)})))
    (out / "m.tmp.npz").replace(out / "m.npz")
    rec = {"rows": len(rows), "pairs": len(pairs), "solo": len(frames), "seconds": round(time.time() - t0, 1),
           "pass_seconds": {k: round(v, 1) for k, v in secs.items()}}
    (out / "DONE").write_text(json.dumps(rec))
    return rec


# -- the speed and precision check, and the diagnostics ------------------------------------------------------

def _first_rows(frames_dir: Path, n: int):
    import revisit_geometry_gpu as GG
    import support_real as SR
    S = SR.Seq(frames_dir, None)
    z = np.load(frames_dir / "frames.npz")
    pairs, _ = needs(S, GG.eligible_rows(S))
    return S, z, pairs[:n]


def cmd_speed(a) -> None:
    """Seconds a forward and the card's peak memory: one pair (intrinsics and poses) and one view
    (intrinsics) on `n` pairs of a development sequence, each timed alone after a warm-up."""
    import revisit_geometry_gpu as GG
    import torch
    S, z, pairs = _first_rows(Path(a.frames_dir), a.n)
    rec = {"precision": a.precision, "ckpt": a.ckpt}
    try:
        torch.cuda.reset_peak_memory_stats()
        m = MapAnythingModel(a.ckpt, "cuda", a.precision)
        rec["weights_gb"] = torch.cuda.memory_allocated() / 1e9
        c2w = lambda f: S.c2w[S.pos[f]]   # noqa: E731
        L, t = pairs[0]
        m.run([GG.rgb_of(S, z, L), GG.rgb_of(S, z, t)], S.K, [c2w(L), c2w(t)])
        tp, ts, to = [], [], []
        for L, t in pairs:
            a_, b_ = GG.rgb_of(S, z, L), GG.rgb_of(S, z, t)
            for lst, fn in ((tp, lambda: m.run([a_, b_], S.K, [c2w(L), c2w(t)])), (ts, lambda: m.run([b_], S.K)),
                            (to, lambda: m.run([a_, b_]))):
                torch.cuda.synchronize()
                t0 = time.time()
                o = fn()
                torch.cuda.synchronize()
                lst.append(time.time() - t0)
                if not np.isfinite(np.asarray(o["depth"], np.float32)).all():
                    rec.setdefault("nonfinite", 0)
                    rec["nonfinite"] += 1
        rec |= {"ran": True, "card": m.ident["card"], "pairs": len(tp), "pair_s_median": float(np.median(tp)),
                "single_s_median": float(np.median(ts)), "own_pair_s_median": float(np.median(to)),
                "pair_s_p90": float(np.percentile(tp, 90)), "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
                "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
                "note": "wall time of preprocess_inputs + infer + adapt on 512x512 frames processed at 518, masks off; "
                        "weights loaded once; MapAnything enables TF32 matrix products on import"}
        rec["vs_strict_fp32"] = against_strict(m, S, z, pairs[:a.n_ref])
    except torch.OutOfMemoryError as e:
        rec |= {"ran": False, "why": f"out of memory: {str(e)[:300]}"}
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec), flush=True)


def against_strict(m: MapAnythingModel, S, z, pairs: list) -> dict:
    """This mode's maps against strict fp32 on the same card (no autocast, no TF32 products), on the
    given pairs and their single views: per map the median relative difference over its pixels, and
    over the lifting masks of the rows that use the pair the 95th percentile; non-finite outputs the
    reference lacks."""
    import revisit_geometry_gpu as GG
    torch = m.torch
    c2w = lambda f: S.c2w[S.pos[f]]   # noqa: E731
    runs = []
    for L, t in pairs:
        im = [GG.rgb_of(S, z, L), GG.rgb_of(S, z, t)]
        runs.append(((L, t), m.run(im, S.K, [c2w(L), c2w(t)])["depth"], [m.run([x], S.K)["depth"][0] for x in im]))
    keep = (m.precision, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    m.precision = "fp32"
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    med, p95, extra = [], [], 0
    try:
        for (L, t), pair_d, solo_d in runs:
            im = [GG.rgb_of(S, z, L), GG.rgb_of(S, z, t)]
            ref_pair = m.run(im, S.K, [c2w(L), c2w(t)])["depth"]
            ref_solo = [m.run([x], S.K)["depth"][0] for x in im]
            masks = [np.zeros((SIZE, SIZE), bool), np.zeros((SIZE, SIZE), bool)]
            for r in S.rows:
                if (int(r["L"]), int(r["t"])) == (L, t):
                    mk = S.mask(L, int(r["uid"]))
                    if mk is not None:
                        masks[0] |= mk
            for x, ref, mk in ((pair_d[0], ref_pair[0], masks[0]), (pair_d[1], ref_pair[1], None),
                               (solo_d[0], ref_solo[0], masks[0]), (solo_d[1], ref_solo[1], None)):
                x, ref = np.asarray(x, np.float32), np.asarray(ref, np.float32)
                med.append(float(np.median(rel(x, ref))))
                if mk is not None and mk.any():
                    p95.append(float(np.percentile(rel(x, ref, mk), 95)))
                extra += int(np.sum(~np.isfinite(x) & np.isfinite(ref)))
    finally:
        m.precision, torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = keep
    return {"pairs": len(runs), "maps": len(med), "median_rel_diff_max": max(med), "median_rel_diff_median": float(np.median(med)),
            "mask_p95_rel_diff_max": max(p95) if p95 else None, "new_nonfinite_pixels": extra}


def rel(x, ref, m=None) -> np.ndarray:
    """|x - ref| / ref over pixels where both are finite and ref > 0.05 (within mask m if given)."""
    ok = np.isfinite(x) & np.isfinite(ref) & (ref > 0.05)
    if m is not None:
        ok &= m
    return np.abs(x[ok] - ref[ok]) / ref[ok]


def cmd_diag(a) -> None:
    """Diagnostics only, deciding nothing: on n pairs, (1) the model given rendered depth besides
    intrinsics and poses, its output against the rendered depth; (2) the model given another pair's
    relative pose (the next pair's, from the same sequence), its output against the correct-pose
    output and against rendered depth."""
    import revisit_geometry_gpu as GG
    S, z, pairs = _first_rows(Path(a.frames_dir), a.n + 1)
    m = MapAnythingModel(a.ckpt, a.device, a.precision)
    c2w = lambda f: S.c2w[S.pos[f]]   # noqa: E731
    out = {"cond_vs_rendered": [], "plain_vs_rendered": [], "shuffled_vs_plain": [], "shuffled_vs_rendered": []}
    for k, (L, t) in enumerate(pairs[:-1]):
        im = [GG.rgb_of(S, z, L), GG.rgb_of(S, z, t)]
        gt = np.stack([S.gt(L), S.gt(t)])
        plain = m.run(im, S.K, [c2w(L), c2w(t)])["depth"].astype(np.float32)
        cond = m.run(im, S.K, [c2w(L), c2w(t)], depth=gt)["depth"].astype(np.float32)
        L2, t2 = pairs[k + 1]
        rel_pose = c2w(L) @ np.linalg.inv(c2w(L2)) @ c2w(t2)     # the next pair's relative pose, put at L
        shuf = m.run(im, S.K, [c2w(L), rel_pose])["depth"].astype(np.float32)
        out["cond_vs_rendered"].append(float(np.median(rel(cond, gt))))
        out["plain_vs_rendered"].append(float(np.median(rel(plain, gt))))
        out["shuffled_vs_plain"].append(float(np.median(rel(shuf, plain))))
        out["shuffled_vs_rendered"].append(float(np.median(rel(shuf, gt))))
    rec = {k: {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "n": len(v)} for k, v in out.items()}
    rec["ident"] = m.ident
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="every pass of one checkpoint on every sequence")
    r.add_argument("frames_root")
    r.add_argument("out_root")
    r.add_argument("--ckpt", choices=sorted(CKPT), required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--precision", default="fp32", choices=PRECISIONS)
    r.add_argument("--limit", type=int, default=None, help="rows a sequence (a smoke test)")
    r.add_argument("--only", default="", help="sequences, comma-separated")
    for name in ("speed", "diag"):
        s = sub.add_parser(name)
        s.add_argument("frames_dir")
        s.add_argument("out")
        s.add_argument("--ckpt", choices=sorted(CKPT), default="apache")
        s.add_argument("--precision", default="fp32", choices=PRECISIONS)
        s.add_argument("--device", default="cuda")
        s.add_argument("--n", type=int, default=30 if name == "speed" else 50)
        s.add_argument("--n-ref", dest="n_ref", type=int, default=10, help="pairs set against strict fp32 (speed)")
    a = ap.parse_args()
    if a.cmd == "speed":
        cmd_speed(a)
        return
    if a.cmd == "diag":
        cmd_diag(a)
        return
    root, out = Path(a.frames_root), Path(a.out_root) / a.ckpt
    seqs = sorted(q.parent.name for q in root.glob("*/frames.npz"))
    if a.only:
        seqs = [s for s in seqs if s in a.only.split(",")]
    model = MapAnythingModel(a.ckpt, a.device, a.precision)
    print(f"{len(seqs)} sequences; {json.dumps(model.ident)}", flush=True)
    t0 = time.time()
    for k, seq in enumerate(seqs):
        if (out / seq / "DONE").exists():
            continue
        rec = run_seq(root / seq, out / seq, model, a.limit)
        print(f"{k + 1}/{len(seqs)} {seq}: {json.dumps(rec)} total {time.time() - t0:.0f} s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
