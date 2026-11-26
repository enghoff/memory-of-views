"""Where the ADT reader finds its rows (percept/views/adt.py): the folder
$PERCEPT_ADT_RECORDS names, else the project's experiments/, and the extraction's units under $PERCEPT_ADT_UNITS;
a missing record is refused with a message that names the variable, so a copy without the project's records says
what it needs instead of failing deep inside a run. The records here are hand-made: two units, three rows."""
from __future__ import annotations

import json

import numpy as np
import pytest

from percept.views import adt


@pytest.fixture
def records(tmp_path, monkeypatch):
    d = tmp_path / "records"
    d.mkdir()
    (d / "adt_census_split.json").write_text(json.dumps({"sequences": {
        "A/s1": {"unit": "A/s1", "share": "development"}, "B/s2": {"unit": "B/s2", "share": "development"},
        "C/s3": {"unit": "C/s3", "share": "other"}}}))
    rows = {"A/s1": {"unit": "A/s1", "rows": [
                {"row": 0, "uid": 7, "L": 12, "t": 240, "label": "removed", "event": "e", "box": [0, 0, 0, 1, 1, 1]},
                {"row": 1, "uid": 8, "L": 24, "t": 60, "label": "covered", "event": "e", "box": [0, 0, 0, 1, 1, 1]}]},
            "B/s2": {"unit": "B/s2", "rows": [
                {"row": 0, "uid": 9, "L": 0, "t": 36, "label": "covered", "event": "e", "box": [0, 0, 0, 1, 1, 1]}]}}
    (d / "study_j_rows.json").write_text(json.dumps({"sequences": rows}))
    (d / "study_j_photos.json").write_text(json.dumps({"photos": [
        {"uid": 7, "unit": "A/s1", "seq": "B/s2", "frame": 12, "vis": 0.9, "box": [1, 2, 3, 4]},
        {"uid": 8, "unit": "A/s1", "seq": None}]}))
    keys = [["A/s1", 0, 12, 240], ["A/s1", 1, 24, 60], ["B/s2", 0, 0, 36]]
    (d / "cue_balance_weights.json").write_text(json.dumps({
        "key": keys, "label": ["removed", "covered", "covered"], "w": [0.5, 0.25, 0.75],
        "gap_s": [7.6, 1.2, 1.2], "area_px": [400, 90, 30]}))
    monkeypatch.setenv("PERCEPT_ADT_RECORDS", str(d))
    monkeypatch.setenv("PERCEPT_ADT_UNITS", str(tmp_path / "units"))
    return d


def test_the_records_folder_is_read_from_the_environment(records):
    assert adt.records_dir() == records
    rs = adt.rows()
    assert [(r["seq"], r["row"]) for r in rs] == [("A/s1", 0), ("A/s1", 1), ("B/s2", 0)]
    assert set(adt.photos()) == {(7, "A/s1")}
    assert sorted(adt.unit_folds()) == ["A/s1", "B/s2"] and sorted(adt.unit_folds().values()) == [0, 1]
    sc = adt.scoring(rs)
    assert np.array_equal(sc.label, [0, 1, 1]) and np.allclose(sc.w1, [0.5, 0.25, 0.75])


def test_the_units_folder_is_read_from_the_environment(records, tmp_path):
    assert adt.units_dir() == tmp_path / "units"
    with pytest.raises(FileNotFoundError):
        adt.Unit("A/s1")


def test_a_missing_record_names_the_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("PERCEPT_ADT_RECORDS", str(tmp_path))
    with pytest.raises(FileNotFoundError) as e:
        adt.rows()
    assert "PERCEPT_ADT_RECORDS" in str(e.value) and "study_j_rows.json" in str(e.value)
