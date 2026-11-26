"""Route 8 on real video (docs/route-support-real.md): Depth Anything V2 large, relative and
metric-indoor, on the rectified ADT frames the extraction pass made (support_real_extract.py), on a
rented GPU or the project's own card.

The relative model is the one route 8 read (`depth-anything/Depth-Anything-V2-Large-hf`, its output
affine in inverse depth), the metric one route 1's (`...-Metric-Indoor-Large-hf`, metres, before
any scale); both through their own Hugging Face processors (resized to 518 on the short side),
float32, and bilinearly resized back to the frame's 512 x 512, saved as float16. Each sequence's
result is one unit folder, `<out>/<seq>/depth.npz` (idx, rel, met, ident) and DONE written last;
a sequence already done is skipped, so a rerun resumes.

    python support_real_depth.py <frames_root> <out_root> [--batch 16] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

REL = "depth-anything/Depth-Anything-V2-Large-hf"
MET = "depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
# the snapshots the development share was read with (gpu-1, 18 November; the relative one is route 8's own)
REVISION = {REL: "7581137eff8d4e94f6e796d3baea0e9fa79b22d2", MET: "d2fc6a93601aabb1139a3bf0ebfcb4e89c67817f"}
SIZE = 512


class Model:
    def __init__(self, repo: str, dev: str):
        import torch
        import transformers
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch, self.dev = torch, dev
        self.proc = AutoImageProcessor.from_pretrained(repo, revision=REVISION[repo])
        self.model = AutoModelForDepthEstimation.from_pretrained(repo, revision=REVISION[repo]).to(dev).eval()
        self.ident = {"repo": repo, "commit": getattr(self.model.config, "_commit_hash", None),
                      "card": torch.cuda.get_device_name(0) if dev == "cuda" else dev,
                      "torch": torch.__version__, "transformers": transformers.__version__, "dtype": "float32"}
        if self.ident["commit"] != REVISION[repo]:
            raise SystemExit(f"{repo}: loaded {self.ident['commit']}, pinned {REVISION[repo]}")

    def run(self, rgbs: list) -> np.ndarray:
        import torch.nn.functional as F
        from PIL import Image
        inp = self.proc(images=[Image.fromarray(x) for x in rgbs], return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            pd = self.model(**inp).predicted_depth
        pd = F.interpolate(pd[:, None].float(), size=(SIZE, SIZE), mode="bilinear", align_corners=False)[:, 0]
        return pd.cpu().numpy()


def frames_rgb(z) -> list:
    import cv2
    off = z["rgb_off"]
    out = []
    for n in range(len(z["idx"])):
        im = cv2.imdecode(z["rgb"][off[n]:off[n + 1]], cv2.IMREAD_COLOR)
        out.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_root")
    ap.add_argument("out_root")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    root, out = Path(a.frames_root), Path(a.out_root)
    seqs = sorted(p.parent.name for p in root.glob("*/frames.npz"))
    print(f"{len(seqs)} sequences", flush=True)
    rel, met = Model(REL, a.device), Model(MET, a.device)
    t0 = time.time()
    n_frames = 0
    for k, seq in enumerate(seqs):
        unit = out / seq
        if (unit / "DONE").exists():
            continue
        with np.load(root / seq / "frames.npz") as z:
            idx = z["idx"].copy()
            rgbs = frames_rgb(z)
        R = np.zeros((len(idx), SIZE, SIZE), np.float16)
        M = np.zeros((len(idx), SIZE, SIZE), np.float16)
        for s in range(0, len(rgbs), a.batch):
            R[s:s + a.batch] = rel.run(rgbs[s:s + a.batch])
            M[s:s + a.batch] = met.run(rgbs[s:s + a.batch])
        unit.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(unit / "depth.tmp.npz", idx=idx, rel=R, met=M,
                            ident=np.array(json.dumps({"rel": rel.ident, "met": met.ident})))
        (unit / "depth.tmp.npz").replace(unit / "depth.npz")
        (unit / "DONE").write_text("done")
        n_frames += len(idx)
        print(f"{k + 1}/{len(seqs)} {seq}: {len(idx)} frames, {time.time() - t0:.0f} s "
              f"({(time.time() - t0) / max(n_frames, 1):.3f} s a frame)", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
