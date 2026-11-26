"""Study G, route 10's first study (docs/study-g-revisit-geometry.md): the GPU stage, on one rented
pod. Depth Anything 3 (DA3, the nested giant-large 1.1 checkpoint: any-view geometry scaled to
metres by its own metric branch) on route 8's rectified Aria Digital Twin development frames, in
the passes each arm needs, and a floor segmenter for the floor-anchored arm.

Material: route 8's extraction units (`support_real_extract.py`: frames.npz, units.json, one folder
a sequence) and its Depth Anything V2 maps (`support_real_depth.py`: depth.npz). Development share
only.

The rows read are route 8's eligible rows (`support_real.Table.eligible`: resting on a support,
a lifting mask of at least 25 pixels, the old box half inside the rectified frame at the test
frame). Passes, per sequence, each one forward of the model on its own (the nested model fits one
metric scale over everything in a forward, so items are never batched together):

  solo      each frame an eligible row lifts at or reads, alone, with its own pose and the true
            intrinsics as the camera input -- one view's pose normalises to the identity, so the token
            carries the intrinsics only, as G1's does beside the relative pose (G1-solo)
  main      each eligible row's (stored frame L, test frame t), together, with the true intrinsics
            and ADT's poses as the model's camera input (G1; its pose-scaled form G1-ps)
  own       the same pairs with no camera input: the model's own poses and intrinsics (G1-own)
  reg       removed and covered rows' pairs with L's pose perturbed by 2 degrees and 5 cm
            (the registration break)
  corr      removed and covered rows with L replaced by the nearest kept frame of the sequence
            that sees none of the old box (the correspondence break)
  change    visible rows (the thing at rest and seen at t) with the thing painted out of t
            (`inpaint_box`) beside the unchanged pair, read with solo and main; Depth Anything V2
            is run on the painted frames for G0 and G2 (the change-preservation break)
  floor     SegFormer-B5 (ADE20K) on every kept frame: the floor and rug classes (G2)

Every depth map is resized from the model's 504 x 504 back to 512 x 512 (bilinear) and saved as
float16 in `<out>/<seq>/g.npz`, with DONE written last; a sequence done is skipped on a rerun.
Model snapshots are pinned (`REVISION`) and recorded.

    python experiments/revisit_geometry_gpu.py run <frames_root> <da2_root> <out_root> [--device cuda] [--limit N]
    python experiments/revisit_geometry_gpu.py paint <frames_root> <g_root> <out_root>   (the painted frames' floor)
    python experiments/revisit_geometry_gpu.py timing <frames_dir> <out>                 (one question's cost)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import support_real as SR  # noqa: E402

DA3 = os.environ.get("STUDYG_DA3", "depth-anything/DA3NESTED-GIANT-LARGE-1.1")   # the override is for smoke tests only
SEG = "nvidia/segformer-b5-finetuned-ade-640-640"
REVISION = {"depth-anything/DA3NESTED-GIANT-LARGE-1.1": "b2359bdf726fb44ef62acca04d629dcf158053e7",   # the GPU stage gpu-2, 19 November
            SEG: "739f5d4692954e4a185eac280dec1ba5a7d52f1d"}
REVISION.setdefault(DA3, None)            # a smoke test's other checkpoint is not pinned
SIZE = SR.SIZE
PROC = 504                               # DA3's processing size (multiple of its 14-pixel patch)
FLOOR_NAMES = ("floor", "rug")           # ADE20K classes counted as the floor (a rug lies on it)
PERTURB_DEG, PERTURB_M = 2.0, 0.05       # the registration break
KIND = {"main": 0, "reg": 1, "corr": 2, "change": 3, "own": 5}


# -- what each sequence needs --------------------------------------------------------------------------------

def eligible_rows(S: SR.Seq) -> list[int]:
    out = []
    for i, r in enumerate(S.rows):
        if not (r.get("support") or {}).get("on"):
            continue
        m = S.mask(int(r["L"]), int(r["uid"]))
        if m is None or int(m.sum()) < SR.P_MIN:
            continue
        _, in_pin = SR.box_foot(S.K, S.c2w[S.pos[int(r["t"])]], np.array(r["box_aabb"]), np.array(r["box_R"]),
                                np.array(r["box_t"]))
        if in_pin < SR.IN_PIN:
            continue
        out.append(i)
    return out


def perturbed(c2w: np.ndarray, key: str) -> np.ndarray:
    """c2w moved by PERTURB_DEG about a random axis and PERTURB_M in a random direction, in the
    camera's own frame; the draw is fixed by `key`."""
    import cv2
    rng = np.random.default_rng(int(hashlib.sha1(key.encode()).hexdigest()[:8], 16))
    ax = rng.normal(size=3)
    ax /= np.linalg.norm(ax)
    tr = rng.normal(size=3)
    tr /= np.linalg.norm(tr)
    D = np.eye(4)
    D[:3, :3] = cv2.Rodrigues(ax * np.radians(PERTURB_DEG))[0]
    D[:3, 3] = tr * PERTURB_M
    return np.asarray(c2w, float) @ D


def blind_frame(S: SR.Seq, r: dict) -> int | None:
    """The kept frame nearest in time to L (earlier on a tie) on which no point of the old box's
    grid projects into the rectified frame: a stored view that does not see the place."""
    L = int(r["L"])
    box = (np.array(r["box_aabb"]), np.array(r["box_R"]), np.array(r["box_t"]))
    best = None
    for f in sorted(S.idx, key=lambda f: (abs(f - L), f)):
        if f == L:
            continue
        _, share = SR.box_foot(S.K, S.c2w[S.pos[f]], *box)
        if share == 0.0:
            best = f
            break
    return best


def inpaint_box(rgb: np.ndarray, S: SR.Seq, r: dict, f: int) -> np.ndarray:
    """The frame with the old box's hull (grown by 7 pixels) painted out (OpenCV's Telea fill)."""
    import cv2
    m, _ = SR.box_foot(S.K, S.c2w[S.pos[f]], np.array(r["box_aabb"]), np.array(r["box_R"]), np.array(r["box_t"]))
    m = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    return cv2.inpaint(np.ascontiguousarray(rgb), m, 5, cv2.INPAINT_TELEA)


def rgb_of(S: SR.Seq, z, f: int) -> np.ndarray:
    import cv2
    off = z["rgb_off"]
    n = S.pos[f]
    return cv2.cvtColor(cv2.imdecode(z["rgb"][off[n]:off[n + 1]], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


# -- the models ----------------------------------------------------------------------------------------------

class DA3Model:
    """DA3 through its own API's steps (`DepthAnything3.inference`), stopping before the API's
    alignment so that both scales are kept: the nested model's metric scale (one per forward, over
    the views in it) and, where poses went in, the Umeyama scale that would put the depth at the
    poses' scale (the API's `align_to_input_ext_scale`)."""

    def __init__(self, dev: str):
        import torch
        from depth_anything_3.api import DepthAnything3
        from huggingface_hub import HfApi
        self.torch, self.dev = torch, dev
        self.model = DepthAnything3.from_pretrained(DA3, revision=REVISION[DA3]).to(dev).eval()
        info = HfApi().model_info(DA3, revision=REVISION[DA3])
        self.ident = {"repo": DA3, "commit": info.sha, "card": torch.cuda.get_device_name(0) if dev == "cuda" else dev,
                      "torch": torch.__version__}
        if REVISION[DA3] and info.sha != REVISION[DA3]:
            raise SystemExit(f"{DA3}: {info.sha}, pinned {REVISION[DA3]}")

    def run(self, imgs: list, K: np.ndarray, w2c: list | None = None) -> dict:
        torch, M = self.torch, self.model
        ix = np.stack([np.asarray(K, np.float32)] * len(imgs))
        ex = None if w2c is None else np.stack([np.asarray(e, np.float32) for e in w2c])
        with torch.no_grad():
            imgs_cpu, ex_p, ix_p = M._preprocess_inputs(imgs, ex, ix, PROC, "upper_bound_resize")
            x, ex_t, in_t = M._prepare_model_inputs(imgs_cpu, ex_p, ix_p)
            ex_n = M._normalize_extrinsics(ex_t.clone() if ex_t is not None else None)
            raw = M._run_model_forward(x, ex_n, in_t, [], False, False, "first")
            pred = M._convert_to_prediction(raw)
        h, w = pred.depth.shape[-2:]
        d = torch.nn.functional.interpolate(torch.as_tensor(np.asarray(pred.depth, np.float32))[:, None],
                                            size=(SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0].numpy()
        ext = np.asarray(pred.extrinsics, float)                      # (N, 3, 4) world-to-camera, predicted
        e4 = np.tile(np.eye(4), (len(imgs), 1, 1))
        e4[:, :3, :4] = ext
        Kp = np.asarray(pred.intrinsics, float).copy()                # predicted, at the processed size
        Kp[:, 0, :] *= SIZE / w
        Kp[:, 1, :] *= SIZE / h
        out = {"depth": d.astype(np.float16), "c2w": np.linalg.inv(e4), "K": Kp,
               "nested_scale": float(getattr(raw, "scale_factor", np.nan) or np.nan)}
        out["pose_scale"] = np.nan
        if ex is not None and len(imgs) == 2:
            # The API's Umeyama alignment is degenerate for two cameras (evo refuses it), so the scale
            # that puts the depth at the input poses' scale is the ratio of the two baselines, as a
            # Sim(3) fit of two centres gives: depth / pose_scale is in the input's metres.
            ein = np.tile(np.eye(4), (2, 1, 1))
            ein[:, :3, :4] = np.asarray(ex_p, float)[:, :3, :4]
            c_in = np.linalg.inv(ein)[:, :3, 3]
            c_pr = out["c2w"][:, :3, 3]
            b_in = float(np.linalg.norm(c_in[1] - c_in[0]))
            if b_in > 0.01:
                out["pose_scale"] = float(np.linalg.norm(c_pr[1] - c_pr[0]) / b_in)
            out["baseline_m"] = b_in
        return out


class Floor:
    def __init__(self, dev: str):
        import torch
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
        self.torch, self.dev = torch, dev
        self.proc = AutoImageProcessor.from_pretrained(SEG, revision=REVISION[SEG])
        self.model = SegformerForSemanticSegmentation.from_pretrained(SEG, revision=REVISION[SEG]).to(dev).eval()
        names = {int(k): v for k, v in self.model.config.id2label.items()}
        self.ids = [k for k, v in names.items() if v.split(";")[0].strip() in FLOOR_NAMES]
        if len(self.ids) != len(FLOOR_NAMES):
            raise SystemExit(f"floor classes not found: {[names[k] for k in self.ids]}")
        self.ident = {"repo": SEG, "commit": getattr(self.model.config, "_commit_hash", None),
                      "classes": [names[k] for k in self.ids]}

    def run(self, rgbs: list) -> np.ndarray:
        from PIL import Image
        torch = self.torch
        inp = self.proc(images=[Image.fromarray(x) for x in rgbs], return_tensors="pt").to(self.dev)
        with torch.no_grad():
            lg = self.model(**inp).logits
        lg = torch.nn.functional.interpolate(lg, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
        lab = lg.argmax(1).cpu().numpy()
        return np.isin(lab, self.ids)


# -- one sequence ----------------------------------------------------------------------------------------------

def run_seq(frames_dir: Path, da2_dir: Path, out: Path, da3: DA3Model, floor: Floor, da2: tuple | None,
            limit: int | None = None) -> dict:
    t0 = time.time()
    S = SR.Seq(frames_dir, None)
    z = np.load(frames_dir / "frames.npz")
    K = S.K
    rows = eligible_rows(S)
    if limit:
        rows = rows[:limit]
    lab = {i: S.rows[i]["label"] for i in rows}
    cache: dict = {}

    def img(f):
        if f not in cache:
            if len(cache) > 400:
                cache.clear()
            cache[f] = rgb_of(S, z, f)
        return cache[f]

    w2c = {f: np.linalg.inv(S.c2w[S.pos[f]]) for f in S.idx}
    res: dict = {k: [] for k in ("p_kind", "p_row", "p_L", "p_t", "p_dL", "p_dt", "p_c2w", "p_K", "p_ns", "p_ps",
                                 "p_inL")}

    def pair(kind, i, L, t, im_L, im_t, posed, c2w_L=None):
        wL = np.linalg.inv(c2w_L) if c2w_L is not None else w2c[L]
        o = da3.run([im_L, im_t], K, [wL, w2c[t]] if posed else None)
        res["p_kind"].append(KIND[kind])
        res["p_row"].append(i)
        res["p_L"].append(L)
        res["p_t"].append(t)
        res["p_dL"].append(o["depth"][0])
        res["p_dt"].append(o["depth"][1])
        res["p_c2w"].append(o["c2w"])
        res["p_K"].append(o["K"])
        res["p_ns"].append(o["nested_scale"])
        res["p_ps"].append(o["pose_scale"])
        res["p_inL"].append(np.linalg.inv(wL))

    # solo: every frame an eligible row lifts at or reads
    solo_f = sorted({int(S.rows[i]["L"]) for i in rows} | {int(S.rows[i]["t"]) for i in rows})
    corr_L = {}
    for i in rows:
        if lab[i] in ("removed", "covered"):
            b = blind_frame(S, S.rows[i])
            if b is not None:
                corr_L[i] = b
    solo_f = sorted(set(solo_f) | set(corr_L.values()))
    solo_d = np.zeros((len(solo_f), SIZE, SIZE), np.float16)
    solo_ns = np.zeros(len(solo_f))
    for n, f in enumerate(solo_f):
        o = da3.run([img(f)], K, [w2c[f]])     # its own pose: a camera token carrying the true intrinsics
        solo_d[n], solo_ns[n] = o["depth"][0], o["nested_scale"]
    t_solo = time.time() - t0
    for i in rows:
        r = S.rows[i]
        L, t = int(r["L"]), int(r["t"])
        pair("main", i, L, t, img(L), img(t), True)
        pair("own", i, L, t, img(L), img(t), False)
        if lab[i] in ("removed", "covered"):
            cL = perturbed(S.c2w[S.pos[L]], f"{S.rec['sequence']}:{i}")
            pair("reg", i, L, t, img(L), img(t), True, c2w_L=cL)
            if i in corr_L:
                pair("corr", i, corr_L[i], t, img(corr_L[i]), img(t), True)
    # change: the visible rows' test frame with the thing painted out
    ch_rows = [i for i in rows if lab[i] == "visible"]
    ch_d = np.zeros((len(ch_rows), SIZE, SIZE), np.float16)
    ch_rel = np.zeros((len(ch_rows), SIZE, SIZE), np.float16)
    ch_met = np.zeros((len(ch_rows), SIZE, SIZE), np.float16)
    for n, i in enumerate(ch_rows):
        r = S.rows[i]
        L, t = int(r["L"]), int(r["t"])
        painted = inpaint_box(img(t), S, r, t)
        ch_d[n] = da3.run([painted], K, [w2c[t]])["depth"][0]
        pair("change", i, L, t, img(L), painted, True)
        if da2 is not None:
            ch_rel[n], ch_met[n] = da2[0].run([painted])[0], da2[1].run([painted])[0]
    # floor on every kept frame
    fl = np.zeros((len(S.idx), SIZE * SIZE // 8), np.uint8)
    for s in range(0, len(S.idx), 16):
        fs = S.idx[s:s + 16]
        m = floor.run([img(f) for f in fs])
        for k, f in enumerate(fs):
            fl[s + k] = np.packbits(m[k].ravel())
    out.mkdir(parents=True, exist_ok=True)
    arr = {k: np.asarray(v) for k, v in res.items()}
    for k in ("p_dL", "p_dt"):
        arr[k] = arr[k].astype(np.float16) if len(res[k]) else np.zeros((0, SIZE, SIZE), np.float16)
    np.savez_compressed(out / "g.tmp.npz", rows=np.array(rows, np.int64), solo_f=np.array(solo_f, np.int64),
                        solo_d=solo_d, solo_ns=solo_ns, ch_rows=np.array(ch_rows, np.int64), ch_d=ch_d,
                        ch_rel=ch_rel, ch_met=ch_met, corr_rows=np.array(sorted(corr_L), np.int64),
                        corr_L=np.array([corr_L[i] for i in sorted(corr_L)], np.int64), floor_idx=np.array(S.idx),
                        floor_bits=fl, **arr,
                        ident=np.array(json.dumps({"da3": da3.ident, "floor": floor.ident,
                                                   "perturb": [PERTURB_DEG, PERTURB_M], "proc": PROC})))
    (out / "g.tmp.npz").replace(out / "g.npz")
    (out / "DONE").write_text("done")
    return {"rows": len(rows), "pairs": len(res["p_kind"]), "solo": len(solo_f), "change": len(ch_rows),
            "seconds": round(time.time() - t0), "solo_seconds": round(t_solo)}


def paint_seq(frames_dir: Path, g_dir: Path, out: Path, floor: Floor) -> dict:
    """The floor segmenter on the change break's painted frames (the same painting as `run_seq`),
    so that G2 fits its floor on the painted frame itself: <out>/<seq>/paint.npz (rows, floor_bits)."""
    S = SR.Seq(frames_dir, None)
    z = np.load(frames_dir / "frames.npz")
    rows = [int(i) for i in np.load(g_dir / "g.npz")["ch_rows"]]
    bits = np.zeros((len(rows), SIZE * SIZE // 8), np.uint8)
    imgs = []
    for i in rows:
        r = S.rows[i]
        t = int(r["t"])
        imgs.append(inpaint_box(rgb_of(S, z, t), S, r, t))
    for s in range(0, len(imgs), 16):
        m = floor.run(imgs[s:s + 16])
        for k in range(len(m)):
            bits[s + k] = np.packbits(m[k].ravel())
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "paint.npz", rows=np.array(rows, np.int64), floor_bits=bits,
                        ident=np.array(json.dumps(floor.ident)))
    (out / "DONE").write_text("done")
    return {"rows": len(rows)}


def timing(frames_dir: Path, out: Path, da3: DA3Model, n: int = 30) -> dict:
    """What one question costs on this card: DA3 on n eligible rows' (L, t) pairs with their poses,
    and on n single views, each timed alone after a warm-up, with the card's peak memory."""
    import torch
    S = SR.Seq(frames_dir, None)
    z = np.load(frames_dir / "frames.npz")
    rows = eligible_rows(S)[:n]
    w2c = {f: np.linalg.inv(S.c2w[S.pos[f]]) for f in S.idx}
    r0 = S.rows[rows[0]]
    da3.run([rgb_of(S, z, int(r0["L"])), rgb_of(S, z, int(r0["t"]))], S.K, [w2c[int(r0["L"])], w2c[int(r0["t"])]])
    torch.cuda.reset_peak_memory_stats()
    tp, ts = [], []
    for i in rows:
        r = S.rows[i]
        L, t = int(r["L"]), int(r["t"])
        a, b = rgb_of(S, z, L), rgb_of(S, z, t)
        torch.cuda.synchronize()
        t0 = time.time()
        da3.run([a, b], S.K, [w2c[L], w2c[t]])
        torch.cuda.synchronize()
        tp.append(time.time() - t0)
        t0 = time.time()
        da3.run([b], S.K, [w2c[t]])
        torch.cuda.synchronize()
        ts.append(time.time() - t0)
    rec = {"card": da3.ident["card"], "pairs": len(tp), "pair_s_median": float(np.median(tp)),
           "single_s_median": float(np.median(ts)), "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
           "note": "wall time of DepthAnything3 inference steps on 512x512 inputs processed at 504, bf16 autocast, "
                   "including the CPU-side resizing; the model's weights loaded once"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "timing.json").write_text(json.dumps(rec, indent=1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="every pass on every sequence")
    r.add_argument("frames_root")
    r.add_argument("da2_root")
    r.add_argument("out_root")
    r.add_argument("--device", default="cuda")
    r.add_argument("--limit", type=int, default=None, help="rows a sequence (a smoke test)")
    r.add_argument("--only", default="", help="sequences, comma-separated")
    r.add_argument("--no-da2", dest="no_da2", action="store_true", help="skip Depth Anything V2 on painted frames")
    p = sub.add_parser("paint", help="the floor on the change break's painted frames")
    p.add_argument("frames_root")
    p.add_argument("g_root")
    p.add_argument("out_root")
    p.add_argument("--device", default="cuda")
    t = sub.add_parser("timing", help="one question's cost on this card")
    t.add_argument("frames_dir")
    t.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "paint":
        floor = Floor(a.device)
        seqs = sorted(q.parent.name for q in Path(a.g_root).glob("*/g.npz"))
        for k, seq in enumerate(seqs):
            if (Path(a.out_root) / seq / "DONE").exists():
                continue
            rec = paint_seq(Path(a.frames_root) / seq, Path(a.g_root) / seq, Path(a.out_root) / seq, floor)
            print(f"{k + 1}/{len(seqs)} {seq}: {rec}", flush=True)
        print("finished", flush=True)
        return
    if a.cmd == "timing":
        print(json.dumps(timing(Path(a.frames_dir), Path(a.out), DA3Model("cuda"))), flush=True)
        return
    root, out = Path(a.frames_root), Path(a.out_root)
    seqs = sorted(q.parent.name for q in root.glob("*/frames.npz"))
    if a.only:
        seqs = [s for s in seqs if s in a.only.split(",")]
    print(f"{len(seqs)} sequences", flush=True)
    da3 = DA3Model(a.device)
    floor = Floor(a.device)
    da2 = None
    if not a.no_da2:
        import support_real_depth as SD
        da2 = (SD.Model(SD.REL, a.device), SD.Model(SD.MET, a.device))
    print(json.dumps({"da3": da3.ident, "floor": floor.ident}), flush=True)
    t0 = time.time()
    for k, seq in enumerate(seqs):
        if (out / seq / "DONE").exists():
            continue
        rec = run_seq(root / seq, Path(a.da2_root) / seq, out / seq, da3, floor, da2, a.limit)
        print(f"{k + 1}/{len(seqs)} {seq}: {json.dumps(rec)} total {time.time() - t0:.0f} s", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
