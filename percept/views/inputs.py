"""What the memory of views is given (docs/memory-of-views.md, sections 2, 4 and 5): the video's frames, a query,
and -- named, never silent -- the privileged help and the calibration a run uses.

**The task's own input** is `Frame`s of one ordinary camera's video, the `Camera`'s intrinsics, and a `Query`: a
`Photo` of a thing and the current frame.

**Help** is information a system working from video alone would not have: (a) `search_window`, the stretch of
video to search; (b) `sighting`, the last sighting the question refers to, with the thing's outline there; (c)
`poses`, the camera's true position at each frame; and, at step S2, `sighting_time`, the sighting's frame number
alone (what remains of (b) when only the time is told). A `Help` holds only what its maker passed, each piece with the
source it came from. A part that needs a piece asks for it by name with `need`; a piece that was not passed raises
`MissingHelp` (it is never found another way), and every piece read is recorded with the part that read it, so an
answer can say what was supplied and what it actually used (`declared`).

**Calibration** is not help to one query but is fitted on labelled rows, so it is declared the same way: the
depth source's scale constant and the rule's operating point, with what they were fitted on.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

HELP_FIELDS = ("search_window", "sighting", "poses", "sighting_time")


class MissingHelp(RuntimeError):
    """A part needed a piece of privileged help that the run did not declare."""


@dataclass(frozen=True)
class Camera:
    K: np.ndarray                      # 3 x 3 pinhole intrinsics, pixel centres at index + 0.5
    size: tuple                        # (width, height) in pixels
    source: str = "the camera's own calibration"

    def declared(self) -> dict:
        K = np.asarray(self.K, float)
        return {"focal_px": [float(K[0, 0]), float(K[1, 1])], "centre_px": [float(K[0, 2]), float(K[1, 2])],
                "size": [int(self.size[0]), int(self.size[1])], "source": self.source}


@dataclass
class Frame:
    index: int                         # the frame's number in the camera's stream
    rgb: np.ndarray                    # (h, w, 3) uint8
    time_s: float | None = None


@dataclass
class Photo:
    rgb: np.ndarray                    # the picture the thing is shown in
    box: tuple                         # the thing's box there, x1 y1 x2 y2 in pixel edges
    window: tuple | None = None        # the declared window: no pixel outside it is read
    source: str = ""


@dataclass
class Query:
    id: str
    photo: Photo | None                # None: nothing to look the thing up by (answered "not gone", counted)
    frame: Frame                       # the current view
    camera: Camera


@dataclass
class Sighting:
    frame: Frame                       # the view the thing was last seen in
    outline: np.ndarray                # (h, w) bool: the thing's region there


class Poses:
    """Camera-to-world poses by frame number (OpenCV axes, metres)."""

    def __init__(self, c2w: dict, source: str = ""):
        self._c2w, self.source = {int(k): np.asarray(v, float) for k, v in c2w.items()}, source

    def __contains__(self, f) -> bool:
        return int(f) in self._c2w

    def at(self, f: int) -> np.ndarray:
        if int(f) not in self._c2w:
            raise MissingHelp(f"no pose was declared for frame {int(f)}")
        return self._c2w[int(f)]


class Help:
    """The privileged help one answer may use. Immutable in what it holds (`with_` returns a new one); it records
    which pieces were read, and by which part."""

    def __init__(self):
        self._v: dict = {}
        self._source: dict = {}
        self.read: dict = {}

    def with_(self, source: str, **piece) -> "Help":
        if len(piece) != 1 or next(iter(piece)) not in HELP_FIELDS:
            raise ValueError(f"help is passed one named piece at a time, one of {HELP_FIELDS}")
        if not source:
            raise ValueError("a piece of help names where it came from")
        h = Help()
        h._v, h._source = dict(self._v), dict(self._source)
        name = next(iter(piece))
        h._v[name], h._source[name] = piece[name], source
        return h

    def has(self, name: str) -> bool:
        return name in self._v

    def need(self, name: str, by: str):
        """The piece `name`, for the part `by`. Raises MissingHelp when the run did not declare it. The value may
        be None when the source has none for this query (a thing with no stay to search, a sighting with no
        outline): the part then answers without it and says so."""
        if name not in HELP_FIELDS:
            raise ValueError(f"{name} is not a piece of help")
        if name not in self._v:
            raise MissingHelp(f"{by} needs '{name}', which this run did not declare")
        self.read.setdefault(name, [])
        if by not in self.read[name]:
            self.read[name].append(by)
        return self._v[name]

    def declared(self) -> dict:
        return {"supplied": {k: self._source[k] for k in HELP_FIELDS if k in self._v},
                "read": {k: list(v) for k, v in self.read.items()}}


@dataclass(frozen=True)
class Calibration:
    """One depth source's fitted constants: the scale its depth is multiplied by, and the rule's operating point
    (which of the nine margins, and the free share at or above which the thing is called gone)."""
    id: str
    depth_scale: float
    margin_index: int
    threshold: float
    fitted_on: str = ""
    lift_scale: float | None = None    # the one-view depth scale a place lookup lifts the sighting with
    extra: dict = field(default_factory=dict)

    def declared(self) -> dict:
        return {"id": self.id, "depth_scale": float(self.depth_scale), "margin_index": int(self.margin_index),
                "threshold": float(self.threshold), "fitted_on": self.fitted_on,
                "lift_scale": None if self.lift_scale is None else float(self.lift_scale)} | dict(self.extra)
