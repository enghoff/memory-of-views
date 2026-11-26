"""The smoke example (percept/views/smoke.py): a rendered room run end to end with stand-in models, no dataset, card
or weights. Each of the six questions goes to the part its timing chooses, the gone boxes are called gone and the
hidden and still ones not, the comparison reads a surface in front of, at or behind the place as the scene has it,
the watch follows a carried box and loses a covered one, and the renderer's depth -- the stand-in two-view model's
truth -- is exact."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from percept.views import smoke as SM

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def result():
    return SM.run()


def by_case(result) -> dict:
    return {g["case"]: g for g in result["cases"]}


def test_each_question_goes_to_its_part_and_only_the_gone_boxes_are_called_gone(result):
    got = by_case(result)
    assert set(got) == {f"{p}|{s}" for p in SM.PATHS for s in SM.SCENES}
    for g in got.values():
        assert g["route"] == g["path"]                                   # G(2): the timing chooses the part
        assert g["gone"] == (g["scene"] == "gone"), g["case"]
        assert g["basis"] == ("comparison" if g["path"] == "comparison" else "watching")
    assert result["score"]["J"] == 1.0 and result["score"]["rows"] == 4
    assert result["still_there_called_gone"] == {"comparison|still there": False, "watch|still there": False}


def test_every_answer_declares_its_help_and_its_stand_ins(result):
    for g in result["cases"]:
        m = g["record"]["manifest"]
        assert set(m["help"]["supplied"]) == {"sighting", "poses"}
        assert "stand-in" in m["descriptor"]["descriptor"] and "stand-in" in m["twoview"]["twoview"]
        assert "stand-in" in m["store"]["proposer"]["proposer"] and "stand-in" in m["router"]["watch"]["tracker"]
        assert m["calibration"]["id"] == "smoke: set by hand" and m["store"]["origin"] == "written by the smoke example"


def test_the_comparison_reads_the_surface_in_front_of_at_or_behind_the_place(result):
    got = by_case(result)
    r = {s: got[f"comparison|{s}"]["evidence"]["depth_residual"] for s in SM.SCENES}
    assert r["hidden"] < -SM.NEAR_REL                                    # the board, in front
    assert abs(r["still there"]) <= SM.NEAR_REL                          # the box itself
    assert r["gone"] > SM.NEAR_REL                                       # the wall behind where the box stood
    share = {s: got[f"comparison|{s}"]["evidence"]["free_share"][SM.CAL.margin_index] for s in SM.SCENES}
    assert share["gone"] >= 0.5 and share["hidden"] < 0.1 and share["still there"] < 0.1
    assert "in front of the place" in got["comparison|hidden"]["said"]


def test_the_watch_follows_a_carried_box_and_loses_a_covered_one(result):
    got = by_case(result)
    ev = {s: got[f"watch|{s}"]["evidence"] for s in SM.SCENES}
    assert all(e["n_between"] == 7 for e in ev.values())                 # kept frames 36 to 108, between 24 and 114
    assert ev["still there"]["state"] == "place" and ev["still there"]["latest_sighting"] == 108
    assert ev["hidden"]["state"] == "place" and ev["hidden"]["latest_sighting"] < 72   # covered from frame 72
    assert ev["gone"]["state"] == "away" and ev["gone"]["latest_sighting"] == 84       # out of the room after 84


def test_the_rendered_depth_is_exact():
    c2w = SM.camera_at("comparison", 0)
    objs = SM.objects_at("comparison", "still there", 0)
    rgb, depth, which = SM.render(objs, c2w)
    v, u = np.nonzero(which == "thing")
    assert len(v) > 100 and (rgb[v, u] == SM.THING_COLOUR).all()
    d = depth[v, u]
    Xc = np.stack([(u + 0.5 - SM.K[0, 2]) / SM.K[0, 0] * d, (v + 0.5 - SM.K[1, 2]) / SM.K[1, 1] * d, d], 1)
    X = Xc @ c2w[:3, :3].T + c2w[:3, 3]
    lo, hi, _ = objs["thing"]
    inside = np.all((X >= lo - 1e-6) & (X <= hi + 1e-6), 1)
    on_face = np.min(np.abs(np.concatenate([X - lo, hi - X], 1)), 1) < 1e-6
    assert inside.all() and on_face.all()                                # every pixel's point lies on the box's surface


def test_the_command_runs_with_no_model_library_loaded_and_saves_its_records(tmp_path):
    code = ("import sys, percept.views.smoke as S; S.main(['--out', sys.argv[1]]); "
            "print('torch loaded' if 'torch' in sys.modules else 'no torch')")
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    out = subprocess.run([sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, cwd=ROOT,
                         env=env, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "Hidden-or-gone J on the gone and hidden questions: 1.00" in out.stdout
    assert out.stdout.strip().endswith("no torch")
    recs = [json.loads(x) for x in (tmp_path / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(recs) == 6 and len(list(tmp_path.glob("*.png"))) == 6
