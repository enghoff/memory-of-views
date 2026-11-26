"""Point to ask (percept/views/ask.py, docs/point-to-ask.md): a tap or a box on the thing in any frame becomes the
question's declared sighting and its photo. No card and no weights: SAM 3 is a stand-in processor that returns what
SAM 3's image processor and its interactive head return, and the scene is the hand-built one of
tests/test_views_system.py (study G2's two views of a room, the thing removed in one version and covered in the other).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from percept.views import adt, descriptor as DS, rule as RL
from percept.views import ask as A
from percept.views.inputs import Calibration, Camera, Frame, Photo, Poses
from percept.views.proposer import GivenRegions, Regions
from percept.views.system import MemoryOfViews, PlaceLookup
from percept.views.twoview import SavedMaps

G = np.load(Path(__file__).resolve().parent / "views_golden.npz")
K, CL, CT = G["scene/K"], G["scene/CL"], G["scene/CT"]
CAL = Calibration("test", 1.0, RL.AB_GRID.index((0.0, 1.0)), 0.1, "the hand-built scene", lift_scale=1.0)
REMEMBERED, T = 12, 36
CAMERA = Camera(K, (512, 512), "the hand-built camera")


def scene(name: str):
    DL, Dt = G[f"scene/{name}/DL_mm"].astype(np.float32) / 1000.0, G[f"scene/{name}/Dt_mm"].astype(np.float32) / 1000.0
    mask = np.unpackbits(G[f"scene/{name}/mask"])[:512 * 512].reshape(512, 512).astype(bool)
    other = np.roll(mask, 160, axis=1)
    rgb = np.full((512, 512, 3), 90, np.uint8)
    rgb[mask], rgb[other] = (220, 20, 20), (20, 20, 220)
    return DL, Dt, mask, other, rgb


def box_of(m):
    v, u = np.nonzero(m)
    return [float(u.min()), float(v.min()), float(u.max() + 1), float(v.max() + 1)]


class Colour:
    """A stand-in descriptor: the mean colour inside the box, unit length."""
    name, dim, ident = "colour", 3, {"descriptor": "mean colour (a test stand-in)"}

    def describe(self, rgb, boxes, window=None):
        out = []
        for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4):
            v = rgb[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))].reshape(-1, 3).mean(0) + 1e-6
            out.append(v / np.linalg.norm(v))
        return np.asarray(out, np.float16)


def centre_in(m):
    v, u = np.nonzero(m)
    i = np.argmin((u - u.mean()) ** 2 + (v - v.mean()) ** 2)
    return float(u[i]) + 0.5, float(v[i]) + 0.5


# -- SAM 3 as a stand-in ---------------------------------------------------------------------------------------------

class FakeInteractive:
    """SAM 3's image model's `predict_inst` for a picture of flat-coloured patches: a point gives three masks (a
    sliver, the patch under the point, the whole picture) with the patch scored best; a box gives the patch filling
    most of it. Records each call."""

    def __init__(self):
        self.calls = []

    def predict_inst(self, state, point_coords=None, point_labels=None, box=None, multimask_output=True, **kw):
        rgb = state["rgb"]
        self.calls.append({"point_coords": point_coords, "point_labels": point_labels, "box": box,
                           "multimask_output": multimask_output})
        if point_coords is not None:
            x, y = np.asarray(point_coords, float).reshape(-1, 2)[0]
            patch = A.ColourFill().outline(rgb, tap=(x, y))[0]
            sliver = np.zeros_like(patch)
            sliver[int(y), int(x)] = True
            masks = np.stack([sliver, patch, np.ones_like(patch)]).astype(np.float32)
            scores = np.array([0.3, 0.9, 0.5], np.float32)
        else:
            x1, y1, x2, y2 = np.asarray(box, float).reshape(4)
            patch = A.ColourFill().outline(rgb, tap=((x1 + x2) / 2, (y1 + y2) / 2))[0]
            masks, scores = patch[None].astype(np.float32), np.array([0.8], np.float32)
        if not multimask_output:
            masks, scores = masks[np.argmax(scores)][None], scores[[np.argmax(scores)]]
        return masks, scores, None


class FakeProcessor:
    def __init__(self):
        self.model = FakeInteractive()

    def set_image(self, image, state=None):
        return {"rgb": np.asarray(image), "original_width": image.size[0], "original_height": image.size[1]}


# -- the tests -------------------------------------------------------------------------------------------------------

def test_a_tap_gives_the_outline_under_it_and_the_photo_is_its_crop():
    _, _, mask, other, rgb = scene("removed")
    sam = A.Sam3Prompt(device="cpu", processor=FakeProcessor())
    tap = centre_in(mask)
    asked = A.ask_from(Frame(REMEMBERED, rgb), sam, tap=tap)
    call = sam.proc.model.calls[-1]
    assert call["multimask_output"] and np.allclose(call["point_coords"], [tap]) and list(call["point_labels"]) == [1]
    assert np.array_equal(asked.outline, mask)                # the best-scored of the three masks
    assert asked.box == tuple(box_of(mask))
    # the photo is the crop of the photo's window: the box widened by its own size each side, as ADT's photos are
    x1, y1, x2, y2 = adt.photo_window(asked.box, 512, 512)
    assert asked.window == (x1, y1, x2, y2)
    assert isinstance(asked.photo, Photo) and np.array_equal(asked.photo.rgb, rgb[y1:y2, x1:x2])
    b = asked.photo.box
    assert (b[0] + x1, b[1] + y1, b[2] + x1, b[3] + y1) == asked.box
    assert asked.photo.window == (0, 0, x2 - x1, y2 - y1)
    assert asked.sighting().frame.index == REMEMBERED and np.array_equal(asked.sighting().outline, mask)
    assert asked.record()["prompt"] == {"tap": [tap[0], tap[1]]} and "SAM 3" in asked.record()["outlined_by"]


def test_a_box_prompt_is_one_mask():
    _, _, mask, _, rgb = scene("covered")
    sam = A.Sam3Prompt(device="cpu", processor=FakeProcessor())
    asked = A.ask_from(Frame(REMEMBERED, rgb), sam, box=box_of(mask))
    call = sam.proc.model.calls[-1]
    assert not call["multimask_output"] and call["point_coords"] is None and np.allclose(call["box"], box_of(mask))
    assert np.array_equal(asked.outline, mask) and asked.record()["prompt"] == {"box": box_of(mask)}


def test_the_crop_is_read_as_the_frame_with_its_window():
    """D3 fills what lies outside the picture and outside a declared window alike, so the crop with its box moved by
    the window's corner (whole pixels) is the same input: the descriptor's crop lands on the same pixels."""
    rng = np.random.default_rng(5)
    for _ in range(200):
        x1, y1 = rng.uniform(0, 480, 2)
        box = (x1, y1, x1 + rng.uniform(2, 120), y1 + rng.uniform(2, 120))
        wx1, wy1, wx2, wy2 = adt.photo_window(box, 512, 512)
        moved = (box[0] - wx1, box[1] - wy1, box[2] - wx1, box[3] - wy1)
        a, b = DS.crop_window(box), DS.crop_window(moved)
        assert (a[0] - wx1, a[1] - wy1, a[2]) == b
        assert np.array_equal(DS.box_tokens(box), DS.box_tokens(moved))


def test_a_tap_on_nothing_is_refused():
    rgb = np.full((64, 64, 3), 90, np.uint8)

    class Empty:
        name, ident = "empty", {}

        def outline(self, rgb, tap=None, box=None):
            return np.zeros(rgb.shape[:2], bool), 0.0, {}
    with pytest.raises(A.NoOutline):
        A.ask_from(Frame(0, rgb), Empty(), tap=(10, 10))
    with pytest.raises(ValueError):
        A.ask_from(Frame(0, rgb), A.ColourFill())                              # neither a tap nor a box
    with pytest.raises(ValueError):
        A.ask_from(Frame(0, rgb), A.ColourFill(), tap=(70, 10))                # off the picture


def test_with_a_detector_only_the_region_under_the_tap_is_taken():
    _, _, mask, other, rgb = scene("removed")
    table = np.zeros_like(mask)
    table[150:, :] = True                                     # a larger region that also holds the tap
    table |= mask
    regs = Regions(np.asarray([box_of(table), box_of(mask), box_of(other)], np.float32),
                   np.stack([table, mask, other]), np.array([0.95, 0.6, 0.9]))
    tap = centre_in(mask)
    assert A.under_tap(regs, tap) == 1                       # the smallest region holding the tap
    assert A.under_tap(regs, (1.0, 1.0)) is None             # no region there
    det = A.DetectorUnderTap(GivenRegions([regs, regs, regs]))
    m, s, rec = det.outline(rgb, tap=tap)
    assert np.array_equal(m, mask) and rec["region"] == 1 and "region under" in rec["how"]
    m, s, rec = det.outline(rgb, box=box_of(other))
    assert np.array_equal(m, other)                          # with a box: the region whose box overlaps it most
    with pytest.raises(A.NoOutline):
        A.ask_from(Frame(0, rgb), det, tap=(1.0, 1.0))


@pytest.mark.parametrize("name,gone", [("removed", True), ("covered", False)])
def test_a_tap_is_the_whole_question(name, gone):
    """The thing tapped in the remembered frame, outlined, cropped and asked about: the place is lifted from the
    tapped outline, the view found by the crop's vector, and the answer is the scene's."""
    DL, Dt, mask, other, rgb = scene(name)
    regions = Regions(np.asarray([box_of(other), box_of(mask)], np.float32), np.stack([other, mask]), np.array([0.9, 0.8]))
    M = MemoryOfViews(Colour(), PlaceLookup(depth_of=lambda fr: DL, r=0.05), SavedMaps("saved", pair=lambda a, t: (DL, Dt)),
                      GivenRegions([regions]), kept_step=12)
    store, _ = M.write([Frame(REMEMBERED, rgb)], (512, 512))
    asked = A.ask_from(Frame(REMEMBERED, rgb), A.ColourFill(), tap=centre_in(mask))
    poses = Poses({REMEMBERED: CL, T: CT}, "the hand-built poses")
    a = A.ask(M, store, asked, Frame(T, np.zeros((512, 512, 3), np.uint8)), CAMERA, CAL, poses=poses)
    assert a.basis == "comparison" and a.retrieved_view["entry"] == 1 and a.gone == gone
    sup = a.manifest["help"]["supplied"]
    assert set(sup) == {"sighting", "poses"} and "tap" in sup["sighting"] and sup["poses"] == "the hand-built poses"
    assert "crop" in a.manifest["photo"]
    assert a.query == f"asked|{REMEMBERED}|{T}"


def test_another_photo_may_be_kept():
    DL, Dt, mask, other, rgb = scene("removed")
    asked = A.ask_from(Frame(REMEMBERED, rgb), A.ColourFill(), tap=centre_in(mask))
    seen = {}

    class Spy:
        def answer(self, store, query, help, cal, qvec=None):
            seen.update(query=query, help=help, qvec=qvec)
            return "answered"
    mine = Photo(np.zeros((8, 8, 3), np.uint8), (1.0, 1.0, 7.0, 7.0), (0, 0, 8, 8), "a catalogue photo")
    assert A.ask(Spy(), None, asked, Frame(T, rgb), CAMERA, CAL, photo=mine, qid="q") == "answered"
    assert seen["query"].photo is mine and seen["query"].id == "q" and seen["qvec"] is None
    assert not seen["help"].has("poses") and seen["help"].has("sighting")
