"""The per-frame message: what a controller gets from the system, every
frame (phase C, step C-4; docs/phase-c-outline.md, section 3; proposed in
docs/phase-c-bars.md and frozen at the project's Gate C0, 7 November 2026,
docs/gatec0.md). `validate` names every way a message departs from it;
`check` raises on the first list of departures.

**Version `c0-1`, frozen.** Since Gate C0 the fields below -- their names,
units, frames and meanings -- are frozen. A part not yet built publishes
its null (None, or {} for `properties`), never a placeholder value. Adding a field
that may be null is a minor change (`c0-2`, ...) made with a written
reason; changing a field's meaning or unit, or removing one, is a new
contract, written and versioned before any result that reads it.

**Version `c0-2`** (7 November 2026, a minor change): the property `mass`
(below). *Reason:* C-8's physics part reveals a thing's mass from the
momentum two things exchange at an impact (percept/system/physics_state.py,
`mass_of`; its route chosen in docs/c8-physionpp.md, section 3), and c0-1
named no place for it, so the part kept it out of the message. Nothing else
changes: a c0-1 message validates as before, and may not carry `mass`.

**Units and frames.** Metres, seconds, and radians where an angle occurs.
*World* is the system's own frame: fixed at the first pose of its `world`
epoch, not aligned with gravity or any truth. Cameras follow the pinhole
convention of `loop.project`: x right, y down, z forward. `t` is the
frame's capture time, seconds from the first frame.

**Scale and resets** (Codex's review of the contract, point 11). A
monocular pose source works in its own units; `ego.scale` (metres a unit)
puts them in metres. *Every position in a message* -- `c2w`'s translation,
`delta`'s, things' places, velocities, extents, forecasts and their
deviations, map and change places -- *is in metres at that message's
scale*, or in pose units while the scale is None (no thing is placed then).
The scale estimate may change between messages; the world's origin and
axes do not move with it, so a position from an earlier message is brought
to the current one by multiplying it by scale_now / scale_then (a scale of
None counting as 1, pose units), and `delta` is always computed at the
current scale. `ego.world` is an epoch, an int
that increments when the pose source starts a new map or relocalises into
a frame not continuous with the last (a reset): across a change of `world`
no position is comparable, `delta` is None, and a thing's place is in the
new world. Relocalisation within the same map keeps `world`.

**Uncertainty.** Every `*_sd` is one standard deviation, in the units of
the quantity it qualifies, per world axis for vectors (an axis-aligned
summary, not a covariance); `ego.c2w_sd` is an isotropic summary of the
pose's error ({"rot_rad", "trans"}). None means not estimated, never zero.

**The fields** (every key present in every message):

- `version` -- "c0-1"; `frame` -- the frame's index (int >= 0); `t`.
- `camera` -- {"K": the 3x3 intrinsics of the picture the system read,
  "size": [width, height] in pixels}: what a controller needs to project a
  place into the picture.
- `ego` -- the camera:
  - `status`: "ok" (tracking), "lost" (the pose source says so; `c2w` is
    then the last pose or None), "none" (no pose yet);
  - `world`: the epoch above (int >= 0, never decreasing);
  - `c2w`: 4x4 rigid camera-to-world, required when `status` is "ok";
  - `c2w_sd`: None, or {"rot_rad", "trans"} >= 0;
  - `delta`: 4x4 rigid, this frame's camera in the previous message's
    camera frame, at the current scale (inverse(c2w_prev rescaled) @ c2w),
    None when either is missing or `world` changed;
  - `scale`: metres a pose unit, > 0, or None while unknown;
  - `pose_age_s`: seconds between this frame and the frame the pose was
    computed from (>= 0), None without a pose.
- `things` -- a list, one entry per thing the state holds, ids unique:
  - `id`: int >= 0, stable for the thing's life and never reused;
  - `kind`: "person" or "thing" (what discovered it);
  - `place`, `place_sd`: world position of its centre carried to `t`, and
    the standard deviation along each world axis (>= 0);
  - `velocity` (metres a second), `velocity_sd` (or None);
  - `extent` (radius, metres, >= 0), `extent_sd` (or None);
  - `visibility`: "seen" (found at the last heavy frame), "hidden"
    (expected but not seen: behind something, carried, out of view) or
    "gone" (judged no longer there);
  - `since_seen_s`: seconds since it was last seen (>= 0);
  - `moves_with`: None, or {"id": the carrier's id (another thing in the
    same message) or None for a surface the state does not hold as a
    thing, "relation": "on", "in", "held" or "with"} -- what carries it
    (C-5);
  - `forecast`: its place at +0.1, +0.3 and +1.0 s ("0.1", "0.3", "1.0"),
    world; `forecast_sd`: the same keys' per-axis deviations, or None;
  - `properties`: {name: {"value", "sd": the same shape, >= 0, or None}}
    -- physical properties where behaviour revealed them (C-8); {} until
    then. Names come from `PROPERTIES` only: "restitution", a number (the
    coefficient of restitution against the surface it bounced on), and
    "friction_summary", a list of numbers -- the physics part's learned
    per-thing summary, of the length that part declares, opaque to a
    controller, which sees its effect through `forecast`; since c0-2,
    "mass", a number: the natural log of the thing's mass, in kilograms
    where `ref` is None, else relative to the thing `ref` names (log of
    this mass over that one's; an int id, not the thing's own, which may
    no longer be published), with "sd" in the same log units and a third
    key "ref". A new name is a minor change with its shape and meaning;
  - `self_moved`: probability in [0, 1] that it moved on its own since the
    last message, beyond what the camera's motion explains (SELF-2; C-6),
    or None;
  - `self_propelled`: probability in [0, 1] that it moves itself (AGENT-1;
    C-9), or None;
  - `changed`: None, or {"score": [0, 1], "kind": "moved", "appeared",
    "recoloured", "removed" or None} -- changed while unseen, flagged when
    seen again (PERM-2; C-6);
  - `surprise`: >= 0, its surprise at this frame (C-10), or None.
- `self_moved` -- what moved on its own, over the picture: None, or
  {"cell_px": the side of a square cell in pixels, "scores": rows of
  probabilities in [0, 1], one per cell, every row the same length} (C-6).
- `map` -- the map of what stays put: {"blocks": its size in occupied
  blocks, "fused": heavy frames fused into it} (int >= 0 each); the map
  itself is read by its own readouts (SPACE-1's depth at query poses),
  not carried in the message.
- `change` -- places whose static structure changed since last seen: None,
  or a list of {"centre": world, "radius" >= 0, "kind": "appeared",
  "vanished", "moved" or "changed", "score": [0, 1], "since_s": seconds
  since the place was last seen before the change was found} (C-6, C-7).
- `surprise` -- None, or {"frame": the frame's surprise >= 0, "places": a
  list of {"centre", "radius", "value" >= 0}} (C-10); per thing in
  `things`.
- `look_next` -- None, or the places most worth looking at next, a list of
  {"place": world, "score"} in descending score (later than C-12).
- `state_frame` -- the last frame the heavy path's results reflect, and
  `state_age_s` its age in seconds; both None before the first.

Numbers are finite floats (ints allowed); vectors are lists of three;
4x4s are lists of four lists of four, rigid (an orthonormal rotation of
determinant one, the last row 0 0 0 1, to within `RIGID_TOL`).

`validate` checks one message; `validate_sequence` checks what only a
sequence shows: frames strictly increasing and `t` never decreasing,
`world` never decreasing, an id that leaves the message never coming back
and never changing its kind, and `delta` agreeing with consecutive poses
at the current scale within one world.
"""

from __future__ import annotations

import math
from numbers import Real

MESSAGE_VERSION = "c0-2"
VERSIONS = ("c0-1", "c0-2")   # a c0-1 message validates as it did
HORIZONS = ("0.1", "0.3", "1.0")
TOP = ("version", "frame", "t", "camera", "ego", "things", "self_moved", "map", "change", "surprise", "look_next",
       "state_frame", "state_age_s")
EGO = ("status", "world", "c2w", "c2w_sd", "delta", "scale", "pose_age_s")
PROPERTIES = {"restitution": "scalar", "friction_summary": "vector", "mass": "scalar"}
PROPERTY_SINCE = {"mass": "c0-2"}              # names a minor version added
PROPERTY_KEYS = {"mass": ("value", "sd", "ref")}   # keys beyond value and sd
RIGID_TOL = 1e-3            # on R'R - I, det R - 1 and the last row
DELTA_TOL = 1e-3            # metres (or pose units) and rotation entries, delta against consecutive poses
THING = ("id", "kind", "place", "place_sd", "velocity", "velocity_sd", "extent", "extent_sd", "visibility",
         "since_seen_s", "moves_with", "forecast", "forecast_sd", "properties", "self_moved", "self_propelled",
         "changed", "surprise")
THING_NULLABLE = ("velocity_sd", "extent_sd", "moves_with", "forecast_sd", "self_moved", "self_propelled",
                  "changed", "surprise")
STATUS = ("ok", "lost", "none")
KINDS = ("person", "thing")
VISIBILITY = ("seen", "hidden", "gone")
RELATIONS = ("on", "in", "held", "with")
CHANGED_KINDS = ("moved", "appeared", "recoloured", "removed")
PLACE_CHANGE = ("appeared", "vanished", "moved", "changed")


def _num(x) -> bool:
    return isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(float(x))


def _int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


class _Errors(list):
    def need(self, ok: bool, where: str, what: str) -> bool:
        if not ok:
            self.append(f"{where}: {what}")
        return ok


def _vec(e: _Errors, x, where: str, nonneg: bool = False, n: int = 3) -> None:
    if not e.need(isinstance(x, list) and len(x) == n, where, f"a list of {n} numbers"):
        return
    if not e.need(all(_num(v) for v in x), where, "finite numbers"):
        return
    if nonneg:
        e.need(all(v >= 0 for v in x), where, "every value >= 0")


def _mat4(e: _Errors, x, where: str) -> None:
    ok = isinstance(x, list) and len(x) == 4 and all(isinstance(r, list) and len(r) == 4 for r in x)
    if not e.need(ok, where, "a 4x4 (four lists of four)"):
        return
    if not e.need(all(_num(v) for r in x for v in r), where, "finite numbers"):
        return
    R = [[float(v) for v in r[:3]] for r in x[:3]]
    gram = max(abs(sum(R[k][i] * R[k][j] for k in range(3)) - (1.0 if i == j else 0.0))
               for i in range(3) for j in range(3))
    det = (R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
           + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]))
    last = max(abs(float(v) - w) for v, w in zip(x[3], (0.0, 0.0, 0.0, 1.0)))
    e.need(gram <= RIGID_TOL and abs(det - 1) <= RIGID_TOL and last <= RIGID_TOL, where,
           "rigid (an orthonormal rotation of determinant 1, last row 0 0 0 1)")


def _shape(x):
    """'scalar', ('vector', n) or None for a property value or deviation."""
    if _num(x):
        return "scalar"
    if isinstance(x, list) and x and all(_num(v) for v in x):
        return ("vector", len(x))
    return None


def _prob(e: _Errors, x, where: str) -> None:
    e.need(_num(x) and 0.0 <= x <= 1.0, where, "a probability in [0, 1]")


def _nonneg(e: _Errors, x, where: str) -> None:
    e.need(_num(x) and x >= 0, where, "a finite number >= 0")


def _keys(e: _Errors, d, keys, where: str) -> bool:
    if not e.need(isinstance(d, dict), where, "a dict"):
        return False
    for k in keys:
        e.need(k in d, where, f"missing '{k}'")
    for k in d:
        e.need(k in keys, where, f"unexpected '{k}'")
    return all(k in d for k in keys)


def _ego(e: _Errors, g) -> None:
    if not _keys(e, g, EGO, "ego"):
        return
    e.need(g["status"] in STATUS, "ego.status", f"one of {STATUS}")
    e.need(_int(g["world"]) and g["world"] >= 0, "ego.world", "an int >= 0")
    if g["status"] == "ok":
        e.need(g["c2w"] is not None, "ego.c2w", "required when status is ok")
    for k in ("c2w", "delta"):
        if g[k] is not None:
            _mat4(e, g[k], f"ego.{k}")
    sd = g["c2w_sd"]
    if sd is not None and _keys(e, sd, ("rot_rad", "trans"), "ego.c2w_sd"):
        for k in ("rot_rad", "trans"):
            _nonneg(e, sd[k], f"ego.c2w_sd.{k}")
    if g["scale"] is not None:
        e.need(_num(g["scale"]) and g["scale"] > 0, "ego.scale", "> 0 or None")
    if g["pose_age_s"] is not None:
        _nonneg(e, g["pose_age_s"], "ego.pose_age_s")


def _thing(e: _Errors, t, i: int, ids: set, version: str = MESSAGE_VERSION) -> None:
    w = f"things[{i}]"
    if not _keys(e, t, THING, w):
        return
    e.need(_int(t["id"]) and t["id"] >= 0, f"{w}.id", "an int >= 0")
    e.need(t["kind"] in KINDS, f"{w}.kind", f"one of {KINDS}")
    _vec(e, t["place"], f"{w}.place")
    _vec(e, t["place_sd"], f"{w}.place_sd", nonneg=True)
    _vec(e, t["velocity"], f"{w}.velocity")
    if t["velocity_sd"] is not None:
        _vec(e, t["velocity_sd"], f"{w}.velocity_sd", nonneg=True)
    _nonneg(e, t["extent"], f"{w}.extent")
    if t["extent_sd"] is not None:
        _nonneg(e, t["extent_sd"], f"{w}.extent_sd")
    e.need(t["visibility"] in VISIBILITY, f"{w}.visibility", f"one of {VISIBILITY}")
    _nonneg(e, t["since_seen_s"], f"{w}.since_seen_s")
    mw = t["moves_with"]
    if mw is not None and _keys(e, mw, ("id", "relation"), f"{w}.moves_with"):
        e.need(mw["relation"] in RELATIONS, f"{w}.moves_with.relation", f"one of {RELATIONS}")
        if mw["id"] is not None:
            if e.need(_int(mw["id"]) and mw["id"] >= 0, f"{w}.moves_with.id", "an int >= 0 or None"):
                e.need(mw["id"] != t["id"], f"{w}.moves_with.id", "a thing cannot move with itself")
                e.need(mw["id"] in ids, f"{w}.moves_with.id", "not a thing in this message")
    for k in ("forecast", "forecast_sd"):
        f = t[k]
        if f is None and k == "forecast_sd":
            continue
        if _keys(e, f, HORIZONS, f"{w}.{k}"):
            for h in HORIZONS:
                _vec(e, f[h], f"{w}.{k}[{h}]", nonneg=(k == "forecast_sd"))
    p = t["properties"]
    if e.need(isinstance(p, dict), f"{w}.properties", "a dict"):
        for name, v in p.items():
            pw = f"{w}.properties[{name}]"
            if not (e.need(name in PROPERTIES, pw, f"unknown property (known: {sorted(PROPERTIES)})")
                    and e.need(VERSIONS.index(version) >= VERSIONS.index(PROPERTY_SINCE.get(name, "c0-1")), pw,
                               f"{name} is not in contract {version} (since {PROPERTY_SINCE.get(name)})")
                    and _keys(e, v, PROPERTY_KEYS.get(name, ("value", "sd")), pw)):
                continue
            if "ref" in v and v["ref"] is not None:
                e.need(_int(v["ref"]) and v["ref"] >= 0 and v["ref"] != t["id"], f"{pw}.ref",
                       "None (kilograms) or another thing's id, an int >= 0")
            shape = _shape(v["value"])
            want = PROPERTIES[name]
            if not e.need(shape is not None and (shape == want if want == "scalar" else shape != "scalar"),
                          pw, f"{name}'s value a {want} of finite numbers"):
                continue
            if v["sd"] is not None:
                e.need(_shape(v["sd"]) == shape, f"{pw}.sd", "the value's shape, or None")
                vals = [v["sd"]] if _num(v["sd"]) else (v["sd"] if isinstance(v["sd"], list) else [])
                e.need(all(_num(x) and x >= 0 for x in vals), f"{pw}.sd", "finite and >= 0")
    for k in ("self_moved", "self_propelled"):
        if t[k] is not None:
            _prob(e, t[k], f"{w}.{k}")
    c = t["changed"]
    if c is not None and _keys(e, c, ("score", "kind"), f"{w}.changed"):
        _prob(e, c["score"], f"{w}.changed.score")
        e.need(c["kind"] is None or c["kind"] in CHANGED_KINDS, f"{w}.changed.kind", f"one of {CHANGED_KINDS} or None")
    if t["surprise"] is not None:
        _nonneg(e, t["surprise"], f"{w}.surprise")


def _place(e: _Errors, p, w: str, extra: tuple) -> bool:
    if not _keys(e, p, ("centre", "radius") + extra, w):
        return False
    _vec(e, p["centre"], f"{w}.centre")
    _nonneg(e, p["radius"], f"{w}.radius")
    return True


def validate(msg) -> list[str]:
    """Every departure of `msg` from its contract (c0-1 or c0-2, `VERSIONS`), as 'where: what'; [] if none."""
    e = _Errors()
    if not _keys(e, msg, TOP, "message"):
        return e
    e.need(msg["version"] in VERSIONS, "version", f"one of {VERSIONS}")
    version = msg["version"] if msg["version"] in VERSIONS else MESSAGE_VERSION
    e.need(_int(msg["frame"]) and msg["frame"] >= 0, "frame", "an int >= 0")
    _nonneg(e, msg["t"], "t")
    cam = msg["camera"]
    if _keys(e, cam, ("K", "size"), "camera"):
        K = cam["K"]
        ok = isinstance(K, list) and len(K) == 3 and all(isinstance(r, list) and len(r) == 3 for r in K)
        e.need(ok and all(_num(v) for r in K for v in r), "camera.K", "a 3x3 of finite numbers")
        sz = cam["size"]
        e.need(isinstance(sz, list) and len(sz) == 2 and all(_int(v) and v > 0 for v in sz), "camera.size",
               "[width, height], ints > 0")
    _ego(e, msg["ego"])
    things = msg["things"]
    if e.need(isinstance(things, list), "things", "a list"):
        ids = [t.get("id") for t in things if isinstance(t, dict)]
        hashable = [i for i in ids if _int(i)]
        for i, t in enumerate(things):
            _thing(e, t, i, set(hashable), version)
        e.need(len(hashable) == len(set(hashable)), "things", "ids must be unique")
    sm = msg["self_moved"]
    if sm is not None and _keys(e, sm, ("cell_px", "scores"), "self_moved"):
        e.need(_int(sm["cell_px"]) and sm["cell_px"] > 0, "self_moved.cell_px", "an int > 0")
        rows = sm["scores"]
        ok = isinstance(rows, list) and rows and all(isinstance(r, list) and len(r) == len(rows[0]) and r for r in rows)
        if e.need(bool(ok), "self_moved.scores", "rows of equal, non-zero length"):
            e.need(all(_num(v) and 0 <= v <= 1 for r in rows for v in r), "self_moved.scores", "probabilities in [0, 1]")
    if _keys(e, msg["map"], ("blocks", "fused"), "map"):
        for k in ("blocks", "fused"):
            e.need(_int(msg["map"][k]) and msg["map"][k] >= 0, f"map.{k}", "an int >= 0")
    ch = msg["change"]
    if ch is not None and e.need(isinstance(ch, list), "change", "a list or None"):
        for i, p in enumerate(ch):
            if _place(e, p, f"change[{i}]", ("kind", "score", "since_s")):
                e.need(p["kind"] in PLACE_CHANGE, f"change[{i}].kind", f"one of {PLACE_CHANGE}")
                _prob(e, p["score"], f"change[{i}].score")
                _nonneg(e, p["since_s"], f"change[{i}].since_s")
    s = msg["surprise"]
    if s is not None and _keys(e, s, ("frame", "places"), "surprise"):
        _nonneg(e, s["frame"], "surprise.frame")
        if e.need(isinstance(s["places"], list), "surprise.places", "a list"):
            for i, p in enumerate(s["places"]):
                if _place(e, p, f"surprise.places[{i}]", ("value",)):
                    _nonneg(e, p["value"], f"surprise.places[{i}].value")
    ln = msg["look_next"]
    if ln is not None and e.need(isinstance(ln, list), "look_next", "a list or None"):
        scores = []
        for i, p in enumerate(ln):
            if _keys(e, p, ("place", "score"), f"look_next[{i}]"):
                _vec(e, p["place"], f"look_next[{i}].place")
                if e.need(_num(p["score"]), f"look_next[{i}].score", "a finite number"):
                    scores.append(p["score"])
        e.need(scores == sorted(scores, reverse=True), "look_next", "in descending score")
    if msg["state_frame"] is not None:
        e.need(_int(msg["state_frame"]) and 0 <= msg["state_frame"] <= msg["frame"] if _int(msg["frame"]) else True,
               "state_frame", "an int between 0 and frame")
    if msg["state_age_s"] is not None:
        _nonneg(e, msg["state_age_s"], "state_age_s")
    return e


def _rescaled(c2w, ratio: float):
    M = [list(map(float, r)) for r in c2w]
    for i in range(3):
        M[i][3] *= ratio
    return M


def _rigid_inv(M):
    R = [[M[j][i] for j in range(3)] for i in range(3)]                       # R transposed
    t = [-sum(R[i][k] * M[k][3] for k in range(3)) for i in range(3)]
    return [R[0] + [t[0]], R[1] + [t[1]], R[2] + [t[2]], [0.0, 0.0, 0.0, 1.0]]


def _mul(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def validate_sequence(msgs) -> list[str]:
    """Every message's departures (prefixed by its frame) and what only the
    sequence shows (module docstring); [] if none."""
    e = _Errors()
    left, kinds, prev = set(), {}, None
    for n, m in enumerate(msgs):
        errs = validate(m)
        e.extend(f"message {n}: {x}" for x in errs)
        if errs:
            prev = None
            continue
        w = f"message {n} (frame {m['frame']})"
        ids = {t["id"]: t["kind"] for t in m["things"]}
        for i, k in ids.items():
            e.need(i not in left, w, f"id {i} reused after it left the message")
            e.need(kinds.setdefault(i, k) == k, w, f"id {i} changed its kind from {kinds.get(i)} to {k}")
        if prev is not None:
            e.need(m["frame"] > prev["frame"], w, "frame must increase")
            e.need(m["t"] >= prev["t"], w, "t must not decrease")
            gp, g = prev["ego"], m["ego"]
            e.need(g["world"] >= gp["world"], w, "ego.world must not decrease")
            if g["world"] != gp["world"]:
                e.need(g["delta"] is None, w, "delta must be None across a change of world")
            elif g["delta"] is not None and g["c2w"] is not None and gp["c2w"] is not None:
                ratio = (g["scale"] or 1.0) / (gp["scale"] or 1.0)        # no scale: pose units, i.e. 1
                want = _mul(_rigid_inv(_rescaled(gp["c2w"], ratio)), [list(map(float, r)) for r in g["c2w"]])
                err = max(abs(want[i][j] - float(g["delta"][i][j])) for i in range(4) for j in range(4))
                e.need(err <= DELTA_TOL, w, f"delta disagrees with consecutive poses at the current scale by {err:.4g}")
            left |= prev_ids - set(ids)
        prev, prev_ids = m, set(ids)
    return e


def check(msg) -> None:
    """Raise ValueError naming every departure from the contract."""
    errs = validate(msg)
    if errs:
        raise ValueError("message breaks contract " + MESSAGE_VERSION + ": " + "; ".join(errs))
