"""Where a model's checkpoint is found when no path is given: the store writers' SAM 2.1 and SAM 3 and the watch's
tracker. The folder $PERCEPT_WEIGHTS names, else `weights/` at the repository's root. The checkpoints are downloaded
by the user from their owners and never shipped; each model checks its file's SHA-256 against the pinned one and
refuses another. SAM 3's code is imported as installed, or from the checkout $PERCEPT_SAM3_SRC names.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAM21 = "sam2.1_hiera_large.pt"        # facebookresearch/sam2, SAM 2.1 hiera-L (Apache-2.0)
SAM3 = "sam3.pt"                       # facebook/sam3 on Hugging Face (the gated SAM License)


def folder() -> Path:
    """The weights folder: $PERCEPT_WEIGHTS, else ROOT/weights."""
    env = os.environ.get("PERCEPT_WEIGHTS", "").strip()
    if env:
        return Path(env)
    return ROOT / "weights"


def checkpoint(name: str) -> Path:
    return folder() / name


def sam3_source() -> str | None:
    """A SAM 3 checkout to import from ($PERCEPT_SAM3_SRC), or None to import the installed package."""
    env = os.environ.get("PERCEPT_SAM3_SRC", "").strip()
    if env:
        return env
    return None
