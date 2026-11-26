"""A smoke example of the memory of views: a rendered room, run end to end with stand-in models, no dataset, no
graphics card and no model weights.

    python -m percept.views.smoke [--out DIR]

It builds six short videos of one small room, renders them with a ray caster of a few lines of numpy, writes each
video's kept frames into a store, asks one question at the end of each video and scores the answers. In every video
a red box stands on a table; the camera sees it, and then one of three things has happened by the time the question
is asked:

  - **still there**: nothing changed;
  - **hidden**: a board now stands in front of the box, which is still at its place;
  - **gone**: the box was taken away.

Each of the three is asked twice, once soon after the last sighting and once later. The system's combined rule sends
a question with fewer than two kept frames between the sighting and the question to the **comparison** (the
remembered view and the current view in one geometry: is there free space where the thing was?) and every later
question to the **watch** (the thing followed through the kept frames in between: where was it last seen?). So the
six videos exercise both parts.

The system answers *gone* or *not gone*; "not gone" covers both still there and hidden, which it does not tell apart.
The example also prints, for each answer, what it rested on -- the comparison's surface at the remembered place (in
front of it, at it, or behind it) or the watch's last sighting -- which is where the difference between hidden and
still there shows. That sentence is this example's reading of the answer's evidence, not a part of the system.

**The stand-ins.** Every model of the delivered configuration is replaced by something that needs no weights:

  - the region proposer (SAM 3 in the configuration) by `ColourRegions`: each flat-coloured patch of the frame;
  - the descriptor (DINOv2) by `MeanColour`: the mean colour inside a region's box;
  - the two-view model (MapAnything) and the one-view depth (Depth Anything V2) by `RenderedDepth`: the renderer's
    own depth, exact, with the renderer's camera poses -- so the comparison here reads truth, not an estimate;
  - the watch's tracker (SAM 2.1's video tracker) by `ColourTracker`: the start mask's colour followed as the
    largest patch of that colour in each later frame.

The rest is the system's own code, unchanged: the store, the lookup that finds the remembered view on the line of
sight of the remembered place, the hidden-or-gone rule, the watch's ray rule, the router and the instrument
(`percept.views.score`). Each answer carries its manifest, which names the stand-ins and the help supplied: the
thing's last sighting (the frame and the thing's outline there, from the renderer) and the camera's poses (from the
renderer). The rule's operating point and the watch's threshold are set by hand for this room (`CAL`), not fitted.

A real part goes in where its stand-in is: anything with the stand-in's method (`propose`, `describe`,
`reconstruct`, `track`) can be passed to `MemoryOfViews`, `Watch` and `Routed` as `build` does here.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from percept.views import rule as RL
from percept.views import score as SC
from percept.views import watch as WT
from percept.views.inputs import Calibration, Camera, Frame, Help, Photo, Poses, Query, Sighting
from percept.views.proposer import Regions
from percept.views.system import MemoryOfViews, PlaceLookup, _jpeg_rgb
from percept.views.twoview import NoPriors, Reconstruction

SIZE = 256                                  # pixels, each side of the rendered frames
K = np.array([[200.0, 0.0, SIZE / 2], [0.0, 200.0, SIZE / 2], [0.0, 0.0, 1.0]])   # about 65 degrees across
FPS = 30.0                                  # the camera's frame rate: frame numbers count at this clock
KEPT = 12                                   # a kept frame every 12 camera frames: 2.5 a second, as the system keeps
HOME = np.array([0.0, 1.35, 0.86])          # metres: the red box's centre on the table (x east, y north, z up)
HALF = np.array([0.10, 0.10, 0.11])         # metres: the red box's half-size
ROUTE_K = 2                                 # fewer kept frames than this between sighting and question: the comparison
NEAR_REL = 0.05                             # a surface nearer than the place by this share of its depth: in front

# The operating point, set by hand for this room (nothing is fitted here): gone when, at the margin of half the
# thing's radius plus 5% of its depth, at least a quarter of the footprint shows free space; the watch counts a
# tracked frame as a sighting when the stand-in tracker's confidence is positive.
CAL = Calibration("smoke: set by hand", 1.0, RL.AB_GRID.index((0.5, 1.0)), 0.25,
                  "nothing: set by hand for the rendered room, whose depth is exact", lift_scale=1.0,
                  extra={"watch_threshold": 0.0})

# The room's objects: name -> (lower corner, upper corner, colour). Flat colours, each object its own.
ROOM = {
    "floor": ((-2.6, -2.6, -0.1), (2.6, 2.6, 0.0), (110, 110, 120)),
    "ceiling": ((-2.6, -2.6, 2.6), (2.6, 2.6, 2.7), (235, 235, 235)),
    "north wall": ((-2.6, 2.5, 0.0), (2.6, 2.6, 2.6), (190, 200, 210)),
    "south wall": ((-2.6, -2.6, 0.0), (2.6, -2.5, 2.6), (175, 185, 160)),
    "east wall": ((2.5, -2.6, 0.0), (2.6, 2.6, 2.6), (200, 185, 175)),
    "west wall": ((-2.6, -2.6, 0.0), (-2.5, 2.6, 2.6), (165, 175, 195)),
    "table": ((-0.6, 1.0, 0.0), (0.6, 1.6, 0.75), (150, 120, 80)),
    "blue box": ((0.3, 1.2, 0.75), (0.5, 1.4, 0.9), (40, 70, 200)),
    "green box": ((-1.5, 1.5, 0.0), (-1.2, 1.8, 0.3), (40, 170, 80)),
    "yellow box": ((1.2, 0.5, 0.0), (1.5, 0.8, 0.5), (220, 200, 40)),
}
THING_COLOUR = (205, 35, 40)
BOARD = (np.array([0.30, 0.015, 0.25]), np.array([0.0, 1.035, 1.0]), (225, 225, 215))   # half-size, centre, colour

SCENES = ("still there", "hidden", "gone")
PATHS = ("comparison", "watch")
# Each path's video: its kept frames, the sighting (a kept frame) and the question's frame.
VIDEO = {"comparison": {"kept": list(range(0, 37, KEPT)), "sighting": 36, "question": 42},
         "watch": {"kept": list(range(0, 109, KEPT)), "sighting": 24, "question": 114}}


# -- the room and its renderer -------------------------------------------------------------------------------------

def look_at(position, target) -> np.ndarray:
    """The camera-to-world pose (OpenCV axes: x right, y down, z forward) of a camera at `position` looking at
    `target`, the world's z up."""
    c = np.asarray(position, float)
    fwd = np.asarray(target, float) - c
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, :3] = np.stack([right, np.cross(fwd, right), fwd], 1)
    T[:3, 3] = c
    return T


def camera_at(path: str, f: int) -> np.ndarray:
    """Where the camera is at frame f: a slow sideways walk facing the table, and a step aside for the comparison's
    question."""
    if path == "comparison":
        pos = (0.45, -0.35, 1.10) if f > VIDEO[path]["sighting"] else (-0.6 + 0.2 * f / KEPT, -0.6, 1.0)
    else:
        pos = (-0.3 + 0.6 * f / VIDEO[path]["question"], -0.7, 1.05)
    return look_at(pos, HOME)


def objects_at(path: str, scene: str, f: int) -> dict:
    """The room at frame f: the fixed objects, the red box where it is (absent once taken away) and the board when
    it stands in front of the box."""
    objs = {k: (np.array(lo), np.array(hi), col) for k, (lo, hi, col) in ROOM.items()}
    after = f > VIDEO[path]["sighting"]
    thing = HOME.copy()
    if scene == "gone" and path == "comparison" and after:
        thing = None
    if scene == "gone" and path == "watch" and f > 36:          # carried off to the left and up, then out of the room
        s = min((f - 36) / 48.0, 1.0)
        thing = None if f > 84 else HOME + np.array([-0.6, -0.15, 0.3]) * s
    if thing is not None:
        objs["thing"] = (thing - HALF, thing + HALF, THING_COLOUR)
    board_x = None
    if scene == "hidden" and path == "comparison" and after:
        board_x = 0.0
    if scene == "hidden" and path == "watch" and f >= 48:       # slid in from the left, in front of the box
        board_x = min(0.0, -1.0 + (f - 36) / 36.0)
    if board_x is not None:
        half, centre, col = BOARD
        c = centre + np.array([board_x, 0.0, 0.0])
        objs["board"] = (c - half, c + half, col)
    return objs


def render(objs: dict, c2w: np.ndarray, size: int = SIZE):
    """Ray-cast the boxes: (rgb uint8, depth along the camera's z in metres, the name of the object at each pixel).
    Every ray hits the closed room, so every pixel has depth."""
    u, v = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    D = d_cam @ c2w[:3, :3].T                   # a ray's parameter is its camera-z depth, since d_cam's z is 1
    C = c2w[:3, 3]
    depth = np.full(len(D), np.inf)
    hit_of = np.full(len(D), -1)
    names = list(objs)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / D
        for i, n in enumerate(names):
            lo, hi, _ = objs[n]
            t1, t2 = (lo - C) * inv, (hi - C) * inv
            tmin = np.nanmax(np.minimum(t1, t2), 1)
            tmax = np.nanmin(np.maximum(t1, t2), 1)
            hit = (tmax >= tmin) & (tmin > 1e-6) & (tmin < depth)
            depth[hit], hit_of[hit] = tmin[hit], i
    if (hit_of < 0).any():
        raise RuntimeError("a ray left the room")
    palette = np.array([objs[n][2] for n in names], np.uint8)
    rgb = palette[hit_of].reshape(size, size, 3)
    which = np.array(names, object)[hit_of].reshape(size, size)
    return rgb, depth.reshape(size, size).astype(np.float32), which


# -- the stand-in models -------------------------------------------------------------------------------------------

class ColourRegions:
    """The region proposer's stand-in: each connected patch of one flat colour, from `min_px` pixels to half the frame,
    the largest first, at most `limit`."""
    name = "colour regions"
    ident = {"proposer": "colour regions: each flat-coloured patch (the smoke example's stand-in for SAM 3)"}

    def __init__(self, min_px: int = 30, max_share: float = 0.5, limit: int = 50):
        self.min_px, self.max_share, self.limit = int(min_px), float(max_share), int(limit)

    def propose(self, rgb: np.ndarray) -> Regions:
        h, w = rgb.shape[:2]
        code = (rgb[..., 0].astype(np.int64) << 16) | (rgb[..., 1].astype(np.int64) << 8) | rgb[..., 2]
        found = []
        for c in np.unique(code):
            lab, n = ndimage.label(code == c)
            for j in range(1, n + 1):
                m = lab == j
                a = int(m.sum())
                if self.min_px <= a <= self.max_share * h * w:
                    v, u = np.nonzero(m)
                    found.append((a, [u.min(), v.min(), u.max() + 1, v.max() + 1], m))
        found = sorted(found, key=lambda x: -x[0])[:self.limit]
        if not found:
            return Regions(np.zeros((0, 4), np.float32), np.zeros((0, h, w), bool), np.zeros(0, np.float32))
        return Regions(np.array([b for _, b, _ in found], np.float32), np.stack([m for _, _, m in found]),
                       np.ones(len(found), np.float32))


class MeanColour:
    """The descriptor's stand-in: the mean colour inside each box, as a unit vector."""
    name, dim = "mean colour", 3
    ident = {"descriptor": "mean colour in the box (the smoke example's stand-in for DINOv2)"}

    def describe(self, rgb, boxes, window=None):
        out = []
        for x1, y1, x2, y2 in np.asarray(boxes, float).reshape(-1, 4):
            v = rgb[int(y1):int(np.ceil(y2)), int(x1):int(np.ceil(x2))].reshape(-1, 3).mean(0) + 1e-6
            out.append(v / np.linalg.norm(v))
        return np.asarray(out, np.float16).reshape(-1, 3)


class RenderedDepth:
    """The two-view model's stand-in: each view's depth as the renderer made it, with the given poses. It estimates no
    camera, so it needs the poses, as the delivered configuration is given them."""
    name, needs_poses = "rendered depth", True
    ident = {"twoview": "the renderer's exact depth of each view (the smoke example's stand-in for MapAnything)"}

    def __init__(self, depth_of):
        self.depth_of = depth_of

    def reconstruct(self, remembered: Frame, current: Frame, camera: Camera, poses=None) -> Reconstruction:
        if poses is None:
            raise NoPriors("the rendered depth estimates no camera: it needs the two views' poses")
        Km = np.asarray(camera.K, float)
        return Reconstruction((self.depth_of(int(remembered.index)), self.depth_of(int(current.index))),
                              (np.asarray(poses[0], float), np.asarray(poses[1], float)), (Km, Km),
                              tuple(camera.size), "the renderer's world", {"poses": True, "intrinsics": True},
                              dict(self.ident))


class ColourTracker:
    """The watch's tracker's stand-in: the start mask's median colour, found in each later frame as the largest
    connected patch within `tol` of it in every channel; its confidence is +4 when the patch has at least the watch's
    25 pixels and -4 otherwise."""
    name = "colour tracker"
    ident = {"tracker": "colour tracker: the start mask's colour, its largest patch a frame (the smoke example's "
                        "stand-in for SAM 2.1's video tracker)"}

    def __init__(self, tol: int = 60):
        self.tol = int(tol)

    def track(self, frames: list, jpegs: list, starts: list) -> list:
        first = _jpeg_rgb(jpegs[0]).astype(np.int64)
        out = []
        for m in starts:
            colour = np.median(first[np.asarray(m, bool)], 0)
            seen = []
            for k, (f, b) in enumerate(zip(frames[1:], jpegs[1:]), start=1):
                near = np.abs(_jpeg_rgb(b).astype(np.int64) - colour).max(-1) <= self.tol
                lab, n = ndimage.label(near)
                patch = lab == 1 + int(np.argmax(np.bincount(lab.ravel())[1:])) if n else np.zeros(near.shape, bool)
                area, cx, cy = WT.mask_stats(patch)
                seen.append(WT.Seen(k, int(f), 4.0 if area >= WT.PX else -4.0, area, cx, cy))
            out.append(seen)
        return out


# -- one question, end to end --------------------------------------------------------------------------------------

@dataclass
class Case:
    path: str            # "comparison" or "watch": which part the question's timing sends it to
    scene: str           # "still there", "hidden" or "gone": what happened to the box

    @property
    def id(self) -> str:
        return f"{self.path}|{self.scene}"


def build(depth_of) -> WT.Routed:
    """The system as delivered, with every model replaced by its stand-in: a store written by the proposer and the
    descriptor, the place lookup, the two-view model and the rule for the comparison, the watch, and G(2) between them."""
    compare = MemoryOfViews(MeanColour(), PlaceLookup(depth_of=lambda fr: depth_of(int(fr.index)), r=0.05,
                                                      place_source="lifted by this run from the supplied sighting"),
                            RenderedDepth(depth_of), ColourRegions(), kept_step=KEPT)
    return WT.Routed(compare, WT.Watch(ColourTracker()), ROUTE_K)


def run_case(case: Case) -> dict:
    """Render the case's video, write its kept frames into a store, ask its one question and answer it."""
    v = VIDEO[case.path]
    frames = sorted(set(v["kept"]) | {v["question"]})
    shots = {f: render(objects_at(case.path, case.scene, f), camera_at(case.path, f)) for f in frames}
    poses = {f: camera_at(case.path, f) for f in frames}
    system = build(lambda f: shots[f][1])
    store = system.compare.new_store((SIZE, SIZE), origin="written by the smoke example", fps=FPS)
    for f in v["kept"]:
        system.compare.write_frame(store, Frame(f, shots[f][0], f / FPS))
    L, t = v["sighting"], v["question"]
    rgb0, _, which0 = shots[v["kept"][0]]                      # the photo: the first kept frame, cut around the box
    ys, xs = np.nonzero(which0 == "thing")
    y0, y1, x0, x1 = max(ys.min() - 8, 0), min(ys.max() + 9, SIZE), max(xs.min() - 8, 0), min(xs.max() + 9, SIZE)
    photo = Photo(rgb0[y0:y1, x0:x1].copy(), (float(xs.min() - x0), float(ys.min() - y0), float(xs.max() + 1 - x0),
                                              float(ys.max() + 1 - y0)), (0, 0, x1 - x0, y1 - y0),
                  "the smoke example: the first kept frame cut around the box")
    camera = Camera(K, (SIZE, SIZE), "the renderer's camera")
    query = Query(case.id, photo, Frame(t, shots[t][0], t / FPS), camera)
    sighting = Sighting(Frame(L, shots[L][0], L / FPS), shots[L][2] == "thing")
    help = (Help().with_("the renderer: the box's outline in its last sighting", sighting=sighting)
            .with_("the renderer's camera poses", poses=Poses(poses, "the renderer's camera poses")))
    answer = system.answer(store, query, help, CAL)
    rec = answer.record()
    return {"case": case.id, "path": case.path, "scene": case.scene, "route": rec["manifest"]["router"]["route"],
            "gone": rec["gone"], "basis": rec["basis"], "evidence": rec["evidence"], "said": reading(rec),
            "record": rec, "pictures": (shots[L][0], shots[t][0], sighting.outline)}


def reading(rec: dict) -> str:
    """What an answer rested on, in a sentence: the comparison's surface at the remembered place, or the watch's last
    sighting. This example's reading of the evidence, not a part of the system: the system's answer is gone or not."""
    call = "gone" if rec["gone"] else "not gone"
    ev = rec["evidence"] or {}
    if rec["basis"] == "comparison":
        share = ev["free_share"][CAL.margin_index]
        r = ev.get("depth_residual")
        where = ("no depth there" if r is None else f"in front of the place by {-r:.0%} of its depth" if r < -NEAR_REL
                 else f"behind the place by {r:.0%} of its depth" if r > NEAR_REL else "at the place's depth")
        return f"{call}: {share:.0%} of where the box was shows free space; the surface there is {where}"
    if rec["basis"] == "watching":
        last, between = ev.get("latest_sighting"), ev.get("n_between")
        if ev.get("state") == "away":
            return f"{call}: the watch last saw the box at frame {last}, away from its place"
        if ev.get("state") == "place":
            seen_to_end = last == max(VIDEO["watch"]["kept"])
            return (f"{call}: the watch saw the box at its place in the last of the {between} kept frames before the "
                    f"question" if seen_to_end else
                    f"{call}: the watch last saw the box at its place at frame {last}, and not since")
        return f"{call}: the watch never saw the box after its sighting"
    return f"{call} ({rec['basis']})"


def run(cases=None) -> dict:
    """Every case, and the instrument's score on those it can score: hidden-or-gone J on the gone (removed) and hidden
    (covered) questions, 1 perfect, 0 no skill. Still there is not one of the instrument's labels; its calls are
    reported beside the score."""
    cases = cases or [Case(p, s) for p in PATHS for s in SCENES]
    got = [run_case(c) for c in cases]
    label = {"gone": SC.REMOVED, "hidden": SC.COVERED}
    scored = [g for g in got if g["scene"] in label]
    truth = {g["case"]: {"label": label[g["scene"]], "unit": PATHS.index(g["path"]), "weight": 1.0} for g in scored}
    score = SC.score_answers([(g["case"], g["gone"]) for g in scored], truth) if (
        {g["scene"] for g in scored} == set(label)) else None
    still = {g["case"]: g["gone"] for g in got if g["scene"] == "still there"}
    return {"cases": got, "score": score, "still_there_called_gone": still}


def save(result: dict, out: Path) -> None:
    """Each answer's record (answers.jsonl) and, per question, the sighting with the box outlined beside the
    question's view (PNG)."""
    import cv2
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "answers.jsonl", "w", encoding="utf-8") as fh:
        for g in result["cases"]:
            fh.write(json.dumps(g["record"], default=float) + "\n")
    for g in result["cases"]:
        a, b, m = g["pictures"]
        a = a.copy()
        edge = m & ~ndimage.binary_erosion(m, iterations=2)
        a[edge] = (255, 255, 0)
        pic = np.concatenate([a, np.full((SIZE, 6, 3), 255, np.uint8), b], 1)
        cv2.imwrite(str(out / (g["case"].replace("|", "_").replace(" ", "_") + ".png")),
                    cv2.cvtColor(pic, cv2.COLOR_RGB2BGR))


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(prog="python -m percept.views.smoke", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help="a folder for the answer records and a picture of each question")
    a = ap.parse_args(argv)
    result = run()
    print(f"{'question':<26} {'answered by':<12} answer")
    for g in result["cases"]:
        print(f"{g['case']:<26} {g['route']:<12} {g['said']}")
    s = result["score"]
    if s is not None:
        print(f"\nHidden-or-gone J on the gone and hidden questions: {s['J']:.2f} (1 is perfect, 0 no skill, -1 backwards):"
              f" {s['removed_called_gone']:.0%} of gone boxes called gone, {s['covered_called_gone']:.0%} of hidden "
              f"boxes wrongly called gone.")
    still = result["still_there_called_gone"]
    print(f"Still there, called gone: {sum(still.values())} of {len(still)}.")
    if a.out:
        save(result, Path(a.out))
        print(f"Answer records and pictures written to {a.out}")
    return result


if __name__ == "__main__":
    main()
