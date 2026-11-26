"""The memory of views end to end on a real case (docs/memory-of-views.md, section 7): one Aria Digital Twin
development sequence, from its frames, a query photo and the declared help to answer records, through the program's
own entry (`percept.views.run`). With no card the comparison reads study W's saved maps and the lookup the saved
vectors and places; the `gpu` test runs the program's own models where their environment and a card are present.
Skipped where the extraction and the saved outputs are not on the machine.
"""
import numpy as np
import pytest

from percept.views import adt, adt_saved as SV
from percept.views import parity as PR
from percept.views import run
from percept.views.execute_summary import CONFIGS, calls_at, routed
from percept.views import score as SC

SEQ = "Apartment_release_multiuser_cook_seq147_M1292"
NEEDS = [adt.UNITS / SEQ / "kept.npz", SV.W_PAIRS / SEQ / "pairs.npz", SV.W_DA2 / SEQ / "da2.npz",
         SV.DVEC / SEQ / "f15.npz", SV.W_HOME / "place" / SEQ / "place.json", PR.OUT / f"{SEQ}.npz"]
pytestmark = [pytest.mark.slow, pytest.mark.skipif(
    not all(p.exists() for p in NEEDS), reason="the ADT extraction, study W's saved maps or the replay's rows are not here")]


@pytest.fixture(scope="module")
def world():
    rs = adt.rows()
    sc = adt.scoring(rs)
    R = PR.load_replay(rs)
    cals = run.fit_calibrations(R)
    here = np.array([r["seq"] == SEQ for r in rs])
    want = {}
    for name, cfg in CONFIGS.items():                 # the cross-fitted protocol's calls, from the evidence tables
        arm = SC.grid_arm(*routed(R, *cfg), sc.unit, sc.label, sc.fold, sc.w1, len(sc.unit_names))
        want[name] = calls_at(R, cfg, {f: arm.points[f]["q"] for f in (0, 1)}, sc.fold)[here]
    return {"rows": [r for r in rs if r["seq"] == SEQ], "cals": cals, "want": want}


def test_frames_to_answers_on_the_systems_path(world):
    ans = run.answer_adt(SEQ, "place+pair", cals=world["cals"], models="saved")
    rows = world["rows"]
    assert [a["query"] for a in ans] == [adt.query_id(r) for r in rows]
    assert {r["label"] for r in rows} == {"removed", "covered"}          # the case holds both kinds of row
    # the program's answers are the cross-fitted protocol's calls, row for row
    assert [a["gone"] for a in ans] == [bool(x) for x in world["want"]["place+pair"]]
    a = next(a for a in ans if a["basis"] == "comparison")
    assert set(a) >= {"query", "t", "gone", "basis", "retrieved_view", "evidence", "manifest", "seconds"}
    assert len(a["evidence"]["free_share"]) == 9 and a["evidence"]["has_footprint"]
    assert set(a["retrieved_view"]) == {"entry", "frame", "box", "score"} and a["retrieved_view"]["frame"] < a["t"]
    m = a["manifest"]
    assert m["configuration"] == "place+pair"
    assert set(m["help"]["supplied"]) == {"sighting", "poses"}           # no search window on the system's path
    assert "the place lookup" in m["help"]["read"]["sighting"] and "the comparison" in m["help"]["read"]["poses"]
    assert m["calibration"]["id"].startswith("place+pair/w1/half") and m["lookup"]["routing"] == "off"
    assert m["store"]["origin"].startswith("imported") and m["store"]["mask_source"].startswith("regenerated")
    assert {"retrieve", "twoview", "rule"} <= set(a["seconds"])


def test_every_configuration_answers_as_the_protocol_calls(world):
    for name in CONFIGS:
        ans = run.answer_adt(SEQ, name, cals=world["cals"], models="saved")
        assert [a["gone"] for a in ans] == [bool(x) for x in world["want"][name]], name
        sup = set(ans[0]["manifest"]["help"]["supplied"])
        assert sup == ({"search_window", "poses"} if name.startswith("window") else {"sighting", "poses"}), name
    routed_ans = run.answer_adt(SEQ, "place+routed+pair", cals=world["cals"], models="saved")
    assert all(a["gone"] for a in routed_ans if a["basis"] == "seen elsewhere")


def test_the_instrument_refuses_a_partial_reading(world):
    ans = run.answer_adt(SEQ, "place+pair", cals=world["cals"], models="saved")
    with pytest.raises(ValueError):
        run.score_adt(ans)                                  # 28 of 3,754 queries: not a reading
    got = run.score_adt(ans, subset=True)
    assert -1.0 <= got["J"] <= 1.0 and got["rows"] == len(ans) and sum(got["basis"].values()) == len(ans)


@pytest.mark.gpu
def test_live_models_agree_with_the_saved_maps(world, monkeypatch):
    monkeypatch.setenv("CUDA_MODULE_LOADING", "LAZY")       # torch sets it when CUDA starts; given back at teardown
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA card")
    rows = [int(r["row"]) for r in world["rows"][:4]]
    live = run.answer_adt(SEQ, "place+oneview", rows, world["cals"], models="live")
    saved = run.answer_adt(SEQ, "place+oneview", rows, world["cals"], models="saved")
    for a, b in zip(live, saved):
        va, vb = a["retrieved_view"], b["retrieved_view"]       # the same stored region, or none on both sides
        assert (va is None) == (vb is None)
        assert va is None or (va["entry"], va["frame"]) == (vb["entry"], vb["frame"])
        assert a["gone"] == b["gone"] and a["basis"] == b["basis"]
        if a["evidence"]:
            assert np.allclose(np.array(a["evidence"]["free_share"], float), np.array(b["evidence"]["free_share"], float),
                               atol=0.02, equal_nan=True)
