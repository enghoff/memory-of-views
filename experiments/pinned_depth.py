"""Depth Anything V2 (relative and metric-indoor, large) at the project's pinned revisions, loaded so that the pin
holds under transformers 4 and 5 alike: a drop-in for `support_real_depth.Model` (same `REVISION` pins, same
processor and forward, float32, maps resized to 512 x 512).

**Why it exists.** transformers 5 no longer records `config._commit_hash`, so `support_real_depth.Model`'s pin
check reads None and refuses a model loaded at the pinned revision (route 10's calibration pod, 20 November 2026:
"loaded None, pinned d2fc6a93..."). Here the pinned revision's snapshot folder is fetched (or found) by the hub,
the pin is checked on that folder's name, which the hub names by the commit it holds, and the processor and model
are loaded from the folder itself. Route 10 (`revisit_compare_hdepic_gpu.G0Model`) and stage 1a
(`lm_stage1a_adt_gpu.PinnedMet`) carry the same fix in their own wrappers.

**Why `support_real_depth.py` is not changed.** Route 8's real-video design is frozen with its reading unspent, and
its reading refuses unless that file equals its frozen commit's byte for byte (`support_real.frozen_ok`); its pod
pins transformers 4.46.3, under which the old check works. A study that loads Depth Anything V2 under transformers
5 uses this module.

    import pinned_depth as PD
    model = PD.Model(PD.MET, "cuda")          # model.run(list of RGB uint8) -> (n, 512, 512) float32
"""
from __future__ import annotations

from pathlib import Path

import support_real_depth as SD

REL, MET, REVISION = SD.REL, SD.MET, SD.REVISION


class Model:
    """`support_real_depth.Model` loaded from the pinned revision's own snapshot folder; `local_only` reads the
    hub's cache without the network."""

    run = SD.Model.run

    def __init__(self, repo: str, dev: str, local_only: bool = False):
        import torch
        import transformers
        from huggingface_hub import snapshot_download
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        rev = REVISION[repo]
        path = Path(snapshot_download(repo, revision=rev, local_files_only=local_only))
        if path.name != rev:
            raise SystemExit(f"{repo}: snapshot {path.name}, pinned {rev}")
        self.torch, self.dev = torch, dev
        self.proc = AutoImageProcessor.from_pretrained(str(path))
        self.model = AutoModelForDepthEstimation.from_pretrained(str(path)).to(dev).eval()
        self.ident = {"repo": repo, "commit": rev, "snapshot": str(path),
                      "card": torch.cuda.get_device_name(0) if dev == "cuda" else dev,
                      "torch": torch.__version__, "transformers": transformers.__version__, "dtype": "float32"}
