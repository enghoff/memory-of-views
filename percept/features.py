"""The frozen front end: DINOv2 features of 224-pixel frames, reduced, with colour.

Every system in step 1 and step 2 learns from the same features
(docs/step1-design.md, "What is learned from"): the final layer's normalised
patch tokens of the small DINOv2 with registers (ViT-S/14, from the official
torch.hub release), a 16x16 grid of 384 numbers per frame, each token
projected onto principal components fitted once on a calibration set of
scenes from every regime, then frozen -- and beside each, a colour channel
taken from the pixels: the mean colour of each quarter of the patch, twelve
numbers, scaled to the components' typical size. DINOv2 is trained to ignore
hue, and its colour lives in components the reduction drops: a patch's colour
was read at 0.71-0.92 from 64 components and at 0.93 with the colour channel
added (experiments/s1_reduction.py, s1_colour.py). The combined tokens are
what is predicted, stored and replayed.

The encoder runs on the project's device after checking, the first time, that
its features there match the CPU's; a device that disagrees is refused for
the encoder, not silently used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .probes.linear import DEVICE

MODEL = "dinov2_vits14_reg"
# All 203 upstream blobs matched the local main cache on 2026-10-25.
DINOV2_REVISION = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
DINOV2_REPO = f"facebookresearch/dinov2:{DINOV2_REVISION}"
SIDE = 224
GRID = SIDE // 14
DIMS = 384
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Encoder:
    """Frozen DINOv2: (N, 224, 224, 3) uint8 frames -> (N, 16, 16, 384) tokens."""

    def __init__(self, device: str | None = None, check: bool = True):
        self.model = torch.hub.load(DINOV2_REPO, MODEL, trust_repo=True, verbose=False).eval()
        self.device = device or DEVICE
        if check and self.device != "cpu" and not self._agrees():
            self.device = "cpu"
        self.model.to(self.device)

    @torch.no_grad()
    def __call__(self, frames: np.ndarray, batch: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(frames), batch):
            x = torch.as_tensor(frames[i:i + batch]).permute(0, 3, 1, 2).float().div(255)
            if x.shape[-1] != SIDE:
                x = F.interpolate(x, size=(SIDE, SIDE), mode="bilinear", align_corners=False)
            x = ((x - MEAN) / STD).to(self.device)
            t = self.model.forward_features(x)["x_norm_patchtokens"]
            out.append(t.float().cpu().half().numpy().reshape(len(x), GRID, GRID, DIMS))
        return np.concatenate(out)

    def _agrees(self, tol: float = 1e-2) -> bool:
        x = np.random.default_rng(0).integers(0, 256, size=(4, SIDE, SIDE, 3), dtype=np.uint8)
        self.model.to("cpu")
        dev, self.device = self.device, "cpu"
        a = self(x).astype(np.float32)
        self.model.to(dev)
        self.device = dev
        b = self(x).astype(np.float32)
        return float(np.abs(a - b).max() / np.abs(a).max()) < tol


@dataclass
class Reduction:
    """A frozen projection of each token onto k principal components."""

    mean: np.ndarray        # (384,)
    components: np.ndarray  # (k, 384)
    explained: np.ndarray   # (k,) fraction of variance per component
    fingerprint: str = ""   # of the generator whose scenes it was fitted on

    @property
    def k(self) -> int:
        return len(self.components)

    @property
    def digest(self) -> str:
        """A hash of the projection itself, recorded with every stored feature."""
        import hashlib
        h = hashlib.sha256(self.mean.tobytes())
        h.update(self.components.tobytes())
        return h.hexdigest()[:16]

    def first(self, k: int) -> "Reduction":
        """The reduction to the first k components (principal components nest)."""
        return Reduction(self.mean, self.components[:k], self.explained[:k], self.fingerprint)

    def __call__(self, tokens: np.ndarray) -> np.ndarray:
        """(..., 384) -> (..., k), in half precision."""
        x = tokens.astype(np.float32) - self.mean
        return (x @ self.components.T).astype(np.float16)

    def restore(self, reduced: np.ndarray) -> np.ndarray:
        """(..., k) -> (..., 384): the tokens the reduction keeps."""
        return reduced.astype(np.float32) @ self.components + self.mean

    @classmethod
    def fit(cls, tokens: np.ndarray, k: int, fingerprint: str = "", sample: int = 400_000,
            seed: int = 0) -> "Reduction":
        x = tokens.reshape(-1, tokens.shape[-1]).astype(np.float64)
        rng = np.random.default_rng(seed)
        if len(x) > sample:
            x = x[rng.choice(len(x), sample, replace=False)]
        mean = x.mean(0)
        _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
        var = s ** 2
        return cls(mean.astype(np.float32), vt[:k].astype(np.float32),
                   (var[:k] / var.sum()).astype(np.float32), fingerprint)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, mean=self.mean, components=self.components, explained=self.explained,
                 fingerprint=np.array(self.fingerprint))

    @classmethod
    def load(cls, path: Path) -> "Reduction":
        with np.load(path) as z:
            return cls(z["mean"], z["components"], z["explained"], str(z["fingerprint"]))


COLOUR_DIMS = 12


def colour_channel(frames: np.ndarray) -> np.ndarray:
    """(N, 224, 224, 3) uint8 -> (N, 16, 16, 12): each patch's four quarters'
    mean colour, in [0, 1]."""
    N = len(frames)
    q = 14 // 2
    x = frames.astype(np.float32).reshape(N, GRID, 2, q, GRID, 2, q, 3) / 255
    x = x.mean(axis=(3, 6))                         # (N, gy, qy, gx, qx, rgb)
    return x.transpose(0, 1, 3, 2, 4, 5).reshape(N, GRID, GRID, COLOUR_DIMS)


@dataclass
class FrontEnd:
    """Frames -> the tokens every system learns from: (N, 16, 16, k + 12)."""

    reduction: Reduction
    colour_mean: np.ndarray     # (12,)
    colour_scale: float         # brings the colour channel to the components' typical size

    @property
    def dims(self) -> int:
        return self.reduction.k + COLOUR_DIMS

    @property
    def digest(self) -> str:
        import hashlib
        h = hashlib.sha256(self.reduction.digest.encode())
        h.update(self.colour_mean.tobytes())
        h.update(np.float32(self.colour_scale).tobytes())
        return h.hexdigest()[:16]

    def __call__(self, frames: np.ndarray, encoder: "Encoder") -> np.ndarray:
        tok = self.reduction(encoder(frames)).astype(np.float32)
        col = (colour_channel(frames) - self.colour_mean) * self.colour_scale
        return np.concatenate([tok, col], -1).astype(np.float16)

    @classmethod
    def fit(cls, frames: np.ndarray, tokens: np.ndarray, k: int, fingerprint: str = "") -> "FrontEnd":
        """From calibration frames and their DINOv2 tokens."""
        red = Reduction.fit(tokens, k, fingerprint)
        col = colour_channel(frames).reshape(-1, COLOUR_DIMS)
        comp_var = float(red(tokens.reshape(-1, tokens.shape[-1])[::7]).astype(np.float32).var(0).mean())
        return cls(red, col.mean(0), float(np.sqrt(comp_var / col.var(0).mean())))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        r = self.reduction
        np.savez(path, mean=r.mean, components=r.components, explained=r.explained,
                 fingerprint=np.array(r.fingerprint), colour_mean=self.colour_mean,
                 colour_scale=np.float32(self.colour_scale))

    @classmethod
    def load(cls, path: Path) -> "FrontEnd":
        with np.load(path) as z:
            red = Reduction(z["mean"], z["components"], z["explained"], str(z["fingerprint"]))
            return cls(red, z["colour_mean"], float(z["colour_scale"]))
