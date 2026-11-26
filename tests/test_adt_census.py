"""The ADT census's counter on a hand-built sequence whose events are known (experiments/adt_census.py).

A camera at the origin turns between looking ahead (+z), behind (-z) and to the right (+x); four
movable things and one fixed box are placed and moved by hand, with visibility rows written where
the test says each thing is visible. Known-perfect: every event is found with its outcome. Empty:
with no visibility rows nothing is ever seen, so there are no events. Broken: a thing marked
visible while it moves is not counted as moved unseen.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import adt_census as A  # noqa: E402

FPS = 30
F = 600                       # 20 s
T0 = 1_000_000_000_000


def yaw_at(f):
    s = f / FPS
    if s < 4 or 8 <= s < 10 or s >= 14:
        return 0.0            # ahead
    if s < 8:
        return np.pi          # behind
    return np.pi / 2          # right


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_to_quat(R):
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w < 1e-6:              # 180 degrees about y
        return 0.0, 0.0, 1.0, 0.0
    return w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)


def lerp_path(p0, p1, f, f0, f1):
    if f <= f0:
        return np.array(p0, float)
    if f >= f1:
        return np.array(p1, float)
    u = (f - f0) / (f1 - f0)
    return (1 - u) * np.array(p0, float) + u * np.array(p1, float)


P_A, Q_A = (0.0, 0.0, 2.0), (3.0, 0.0, 0.0)      # A: moved unseen to the right, old place seen vacant
P_B = (0.5, 0.0, 3.0)                              # B: stays; covered (in view, invisible) for 8-10 s
P_C = (0.4, 0.0, 2.0)                              # C: a fixed box between the camera and B
P_D = (-0.5, 0.0, 2.5)                             # D: stays; out of view 4-8 s, seen again in place
P_E, Q_E = (-0.4, 0.3, 2.2), (-3.0, 0.0, -1.0)     # E: moved away and back while the camera looks behind


def pos(uid, f):
    if uid == 1:
        return lerp_path(P_A, Q_A, f, 150, 180)
    if uid == 2:
        return np.array(P_B)
    if uid == 4:
        return np.array(P_D)
    if uid == 5:
        out = lerp_path(P_E, Q_E, f, 150, 180)
        return out if f < 195 else lerp_path(Q_E, P_E, f, 195, 225)
    raise KeyError(uid)


def visible(uid, f):
    s = f / FPS
    ahead = yaw_at(f) == 0.0
    right = yaw_at(f) == np.pi / 2
    if uid == 1:
        return (ahead and s < 4) or (right and 10 <= s < 14)
    if uid == 2:
        return ahead and not (8 <= s < 10)
    if uid in (4, 5):
        return ahead
    return False


def write_seq(folder: Path, vis_rows=True, visible_fn=visible):
    folder.mkdir(parents=True, exist_ok=True)
    ts = [T0 + int(round(f * 1e9 / FPS)) for f in range(F)]
    with open(folder / "aria_trajectory.csv", "w") as f:
        f.write("graph_uid,tracking_timestamp_us,utc_timestamp_ns,tx_world_device,ty_world_device,tz_world_device,"
                "qx_world_device,qy_world_device,qz_world_device,qw_world_device\n")
        for k, t in enumerate(ts):
            w, x, y, z = rot_to_quat(Ry(yaw_at(k)))
            f.write(f"g,{t // 1000},-1,0,0,0,{x},{y},{z},{w}\n")
    # trajectory timestamps are whole microseconds: give the frames those times exactly
    ts = [(t // 1000) * 1000 for t in ts]
    inst = {"1": "Mug", "2": "Book", "3": "Shelf", "4": "Vase", "5": "Spoon", "6": "Room"}
    (folder / "instances.json").write_text(json.dumps({
        u: {"instance_id": int(u), "instance_name": n, "category": n.lower(), "instance_type": "object",
            "motion_type": "static" if u in ("3", "6") else "dynamic"} for u, n in inst.items()}))
    (folder / "metadata.json").write_text(json.dumps({"scene": "Test", "is_multi_person": False, "serial": "X"}))
    with open(folder / "3d_bounding_box.csv", "w") as f:
        f.write("object_uid,timestamp[ns],xmin,xmax,ymin,ymax,zmin,zmax\n")
        for u in (1, 2, 4, 5):
            f.write(f"{u},-1,-0.05,0.05,-0.05,0.05,-0.05,0.05\n")
        f.write("3,-1,-0.15,0.15,-0.15,0.15,-0.15,0.15\n")
    with open(folder / "scene_objects.csv", "w") as f:
        f.write("object_uid,timestamp[ns],t_wo_x[m],t_wo_y[m],t_wo_z[m],q_wo_w,q_wo_x,q_wo_y,q_wo_z\n")
        f.write(f"3,-1,{P_C[0]},{P_C[1]},{P_C[2]},1,0,0,0\n")
        for k, t in enumerate(ts):
            for u in (1, 2, 4, 5):
                p = pos(u, k)
                f.write(f"{u},{t},{p[0]},{p[1]},{p[2]},1,0,0,0\n")
    for name in ("2d_bounding_box.csv", "2d_bounding_box_with_skeleton.csv"):
        with open(folder / name, "w") as f:
            f.write("stream_id,object_uid,timestamp[ns],x_min[pixel],x_max[pixel],y_min[pixel],y_max[pixel],"
                    "visibility_ratio[%]\n")
            if vis_rows:
                for k, t in enumerate(ts):
                    for u in (1, 2, 4, 5):
                        if visible_fn(u, k):
                            f.write(f"214-1,{u},{t},0,10,0,10,1.0\n")
    (folder / "mps" / "slam").mkdir(parents=True, exist_ok=True)
    rec = {"CameraCalibrations": [{"Label": "camera-rgb",
                                   "Projection": {"Params": [600.0, 1440.5, 1440.5] + [0.0] * 12},
                                   "T_Device_Camera": {"Translation": [0, 0, 0], "UnitQuaternion": [1, [0, 0, 0]]}}]}
    (folder / "mps" / "slam" / "online_calibration.jsonl").write_text(json.dumps(rec) + "\n")
    return folder


def by_object(res):
    out = {}
    for e in res["events"]:
        out.setdefault(e["object"], []).append(e)
    return out


def test_known_perfect(tmp_path):
    res = A.run_seq(write_seq(tmp_path / "seq"))
    ev = by_object(res)
    (a,) = ev["Mug"][:1]
    assert a["type"] == "moved_unseen"
    assert a["outcome"] == "seen_elsewhere" and a["next_seen_at_rest"]
    assert a["old_place_in_view_vacant_frames"] == 60            # 8-10 s, looking ahead at P while A is at Q
    assert a["old_place_first_in_view_after_last_seen_s"] == pytest.approx((240 - 119) / 30, abs=0.01)
    assert not a["jump"]
    (b,) = [e for e in ev["Book"] if e["type"] == "stayed" and e["covered_frames"] > 0]
    assert b["covered_frames"] == 60 and b["back_in_place"]
    assert b["occluder"]["how"] == "behind" and b["occluder"]["category"] == "shelf"
    d = ev["Vase"]
    assert all(e["type"] == "stayed" and e["back_in_place"] for e in d)
    assert any(e["out_of_view_frames"] >= 30 for e in d)
    (e,) = [x for x in ev["Spoon"] if x["type"] != "stayed"]
    assert e["type"] == "moved_unseen" and e["outcome"] == "seen_back_in_place"
    assert e["old_place_in_view_vacant_frames"] == 0
    # the relocations: A's one move; E's away-and-back is two relocations if it rested at Q_E
    (ma,) = [m for m in res["relocations"] if m["object"] == "Mug"]
    assert ma["max_vis_during"] == 0 and ma["known"]
    # 8-10 s before it is seen elsewhere, and 14-20 s after (it never comes back)
    assert ma["vacant_frames"] == 240 and ma["vacant_before_next_seen"] == 60 and ma["vacant_runs"] == 2


def test_empty(tmp_path):
    res = A.run_seq(write_seq(tmp_path / "seq", vis_rows=False))
    assert res["events"] == []
    assert res["movable_ever_seen"] == 0


def test_broken_visible_while_moving(tmp_path):
    def vis2(uid, f):
        return visible(uid, f) or (uid == 1 and 150 <= f < 180)    # A marked visible as it moves
    res = A.run_seq(write_seq(tmp_path / "seq", visible_fn=vis2))
    types = [e["type"] for e in res["events"] if e["object"] == "Mug"]
    assert "moved_unseen" not in types


def test_totals(tmp_path):
    res = A.run_seq(write_seq(tmp_path / "seq"))
    res["_unit"], res["_activity"] = "Test/seq1", "test"
    s = A.summarise([res], detail=True)["totals"]
    assert s["moved_unseen"] == 2
    assert s["moved_unseen/seen_elsewhere"] == 1 and s["moved_unseen/seen_back_in_place"] == 1
    assert s["moved_unseen/old_place_in_view_vacant_and_seen_elsewhere"] == 1
    assert s["stayed/covered"] == 1 and s["stayed/covered/behind"] == 1
    assert s["relocations_known/old_place_in_view_vacant/move_unseen"] == 1
