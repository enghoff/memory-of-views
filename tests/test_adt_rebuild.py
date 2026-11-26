"""The rebuild route from a reader's own copy of Aria Digital Twin (docs/rebuilding-rows.md): the download listing's
conversion (experiments/adt_listing.py) and the rows chain's public form (experiments/adt_rows.py), on synthetic
listings and units only -- no file of the dataset is needed or read."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import adt_listing as AL  # noqa: E402
import adt_rows as AR  # noqa: E402
import study_j_chain as C  # noqa: E402

GROUPS = ("main_groundtruth", "mps_slam_calibration", "depth", "segmentation", "main_vrs", "main_synthetic_vrs")


def _listing():
    """Three sequences in two shares: A and B development (units P/1 and P/2), C held out."""
    seqs = {s: {g: {"filename": f"{s}_{g}.zip", "sha1sum": f"{s}{g}"[:12], "file_size_bytes": str(1000 + i),
                    "download_url": f"https://example.org/{s}/{g}"} for i, g in enumerate(GROUPS)}
            for s in ("SeqA", "SeqB", "SeqC")}
    split = {"SeqA": {"unit": "P/1", "share": "development"}, "SeqB": {"unit": "P/2", "share": "development"},
             "SeqC": {"unit": "P/3", "share": "reading"}}
    return seqs, split


def test_listing_writes_one_record_a_file_of_the_shares_groups(tmp_path):
    listing, split = _listing()
    got = AL.items(listing, split, "census")
    assert [(i["seq"], i["group"]) for i in got] == [("SeqA", "main_groundtruth"), ("SeqA", "mps_slam_calibration"),
                                                      ("SeqB", "main_groundtruth"), ("SeqB", "mps_slam_calibration")]
    assert got[0] == {"seq": "SeqA", "group": "main_groundtruth", "filename": "SeqA_main_groundtruth.zip",
                      "sha1": "SeqAmain_gro", "size": 1000, "url": "https://example.org/SeqA/main_groundtruth"}
    ext = AL.items(listing, split, "extract")
    assert len(ext) == 10 and {i["group"] for i in ext} == set(AL.GROUPS["extract"])
    assert "main_synthetic_vrs" not in {i["group"] for i in ext}
    assert {i["seq"] for i in AL.items(listing, split, "extract", sequences=["SeqB"])} == {"SeqB"}
    rows = {"sequences": {"SeqA": {"unit": "P/1", "rows": []}, "SeqB": {"unit": "P/2", "rows": [{"row": 0}]}}}
    assert {i["seq"] for i in AL.items(listing, split, "extract", with_rows=rows)} == {"SeqB"}
    # the command line writes the same list and prints counts only, never an address
    (tmp_path / "l.json").write_text(json.dumps({"sequences": listing}))
    (tmp_path / "s.json").write_text(json.dumps({"sequences": split}))
    AL.main([str(tmp_path / "l.json"), str(tmp_path / "s.json"), str(tmp_path / "urls.json")])
    assert json.loads((tmp_path / "urls.json").read_text()) == ext


def test_listing_refuses_the_held_out_share_without_a_frozen_commit(monkeypatch):
    listing, split = _listing()
    with pytest.raises(SystemExit, match="only with --frozen"):
        AL.items(listing, split, "extract", share="reading")
    with pytest.raises(SystemExit, match="not development sequences"):
        AL.items(listing, split, "extract", sequences=["SeqC"])
    with pytest.raises(SystemExit, match="frozen commit"):
        AL.items(listing, split, "extract", share="reading", frozen="0" * 40)   # no such commit
    monkeypatch.setattr(AL, "frozen_ok", lambda commit, root=AL.ROOT: None)
    assert {i["seq"] for i in AL.items(listing, split, "extract", share="reading", frozen="x")} == {"SeqC"}


def test_listing_refuses_a_listing_that_does_not_fit_the_split():
    listing, split = _listing()
    del listing["SeqB"]["depth"]
    with pytest.raises(SystemExit, match="SeqB has no depth"):
        AL.items(listing, split, "extract")
    assert len(AL.items(listing, split, "census")) == 4             # the census does not read depth
    listing, split = _listing()
    del listing["SeqA"]
    with pytest.raises(SystemExit, match="not in the listing"):
        AL.items(listing, split, "census")
    listing, split = _listing()
    del split["SeqC"]
    with pytest.raises(SystemExit, match="not in the split"):
        AL.items(listing, split, "census")


# -- the rows chain's public form on synthetic units ---------------------------------------------------------------

FRAMES = (0, 30, 60, 90)


def _route8(d: Path, seq: str, unit: str, rows: list, masks: dict):
    """A route-8 unit folder: a 512 pinhole of focal 256 at the origin looking down +z, frames 0, 30, 60 and 90."""
    K = [[256.0, 0, 256.0], [0, 256.0, 256.0], [0, 0, 1.0]]
    d = d / seq
    d.mkdir(parents=True, exist_ok=True)
    (d / "units.json").write_text(json.dumps({"record": {"sequence": seq, "session_unit": unit, "K": K,
                                                         "up": [0, -1.0, 0]}, "rows": rows}))
    keys, bits = [], []
    for (f, uid), n in masks.items():
        m = np.zeros(512 * 512, bool)
        m[:n] = True
        keys.append([f, uid]), bits.append(np.packbits(m))
    np.savez_compressed(d / "frames.npz", idx=np.array(FRAMES), c2w=np.stack([np.eye(4)] * len(FRAMES)),
                        depth_mm=np.zeros((len(FRAMES), 512, 512), np.uint16), mask_key=np.array(keys).reshape(-1, 2),
                        mask_bits=np.stack(bits))


def _row(label, uid, t, on="table", z=2.0):
    return {"label": label, "uid": uid, "L": 0, "t": t, "event": f"e{uid}", "box_aabb": [-0.1, 0.1, -0.1, 0.1, -0.1, 0.1],
            "box_R": np.eye(3).tolist(), "box_t": [0, 0, z], "support": {"on": on}}


def _j_unit(d: Path, seq: str, unit: str, uids):
    """Study J's unit folder for one sequence: its j.json with a photo candidate of each thing."""
    d = d / seq
    d.mkdir(parents=True, exist_ok=True)
    cands = [{"uid": u, "frame": 12 * (k + 1), "vis": 0.95, "box": [100.0, 100.0, 200.0, 200.0]}
             for k, u in enumerate(uids)]
    (d / "j.json").write_text(json.dumps({"record": {"sequence": seq, "session_unit": unit}, "cands": cands,
                                          "rows": []}))


@pytest.fixture
def copy(tmp_path):
    """A synthetic copy: two development sequences in two session units, one held out, route 8's units and study
    J's unit folders, and the census split."""
    r8, j = tmp_path / "route8", tmp_path / "junits"
    # in each sequence the cues overlap (at one second a covered row is larger than a removed one, at two or three
    # seconds smaller), so the weights' fit converges on either sequence alone
    rows_a = [_row("removed", 1, 30), _row("covered", 2, 60), _row("covered", 3, 90), _row("removed", 4, 90),
              _row("visible", 5, 30), _row("covered", 6, 30, on=None), _row("covered", 8, 30)]
    _route8(r8, "SeqA", "P/1", rows_a, {(0, 1): 400, (0, 2): 900, (0, 3): 100, (0, 4): 2500, (0, 5): 50, (0, 6): 400,
                                        (0, 8): 600})
    rows_b = [_row("covered", 1, 60), _row("removed", 2, 30), _row("removed", 3, 60), _row("covered", 4, 30),
              _row("removed", 7, 90, z=-2.0)]
    _route8(r8, "SeqB", "P/2", rows_b, {(0, 1): 700, (0, 2): 300, (0, 3): 1600, (0, 4): 500, (0, 7): 400})
    _j_unit(j, "SeqA", "P/1", (1, 2, 3, 4))
    _j_unit(j, "SeqB", "P/2", (1, 2, 3, 4, 8))
    split = {"sequences": {"SeqA": {"unit": "P/1", "share": "development"},
                           "SeqB": {"unit": "P/2", "share": "development"},
                           "SeqC": {"unit": "P/3", "share": "reading"}}}
    (tmp_path / "split.json").write_text(json.dumps(split))
    return tmp_path


def test_the_public_chain_writes_the_four_records_and_the_split(copy):
    out = copy / "records"
    AR.main(["rows", str(copy / "route8"), str(out), "--split", str(copy / "split.json")])
    for name in ("revisit_geometry_rows.json", "study_j_rows.json", "cue_balance_weights.json",
                 "adt_census_split.json"):
        assert (out / name).exists(), name
    man = json.loads((out / "revisit_geometry_rows.json").read_text())
    assert man["sequences"]["SeqA"]["rows"] == [0, 1, 2, 3, 4, 6]       # row 5 rests on no support
    assert man["sequences"]["SeqB"]["rows"] == [0, 1, 2, 3]             # row 4's old box is behind the camera
    rows = json.loads((out / "study_j_rows.json").read_text())
    assert [r["uid"] for r in rows["sequences"]["SeqA"]["rows"]] == [1, 2, 3, 4, 8]   # the visible row is not deciding
    assert rows["sequences"]["SeqB"]["unit"] == "P/2" and rows["status"] == C.STATUS["rows"]["development"]
    w = json.loads((out / "cue_balance_weights.json").read_text())
    assert len(w["w"]) == 9 and all(0 < x < 1 for x in w["w"])
    assert json.loads((out / "adt_census_split.json").read_text()) == json.loads((copy / "split.json").read_text())
    AR.main(["photos", str(copy / "junits"), str(out), "--split", str(copy / "split.json")])
    ph = json.loads((out / "study_j_photos.json").read_text())
    assert ph["pairs"] == 9 and ph["without_photo"] == 0 and ph["sequences_read"] == 2
    for p in ph["photos"]:
        assert p["seq"] == ("SeqB" if p["unit"] == "P/1" else "SeqA")            # always another session unit
    assert sorted(x.name for x in (out / AR.GATHERED).iterdir()) == ["SeqA.j.json", "SeqB.j.json"]


def test_a_subset_names_development_sequences_and_says_it_is_one(copy):
    out = copy / "records"
    with pytest.raises(SystemExit, match="not development sequences"):
        AR.main(["rows", str(copy / "route8"), str(out), "--split", str(copy / "split.json"), "--sequences", "SeqC"])
    with pytest.raises(SystemExit, match="not development sequences"):
        AR.main(["rows", str(copy / "route8"), str(out), "--split", str(copy / "split.json"), "--sequences", "SeqZ"])
    AR.main(["rows", str(copy / "route8"), str(out), "--split", str(copy / "split.json"), "--sequences", "SeqA"])
    rows = json.loads((out / "study_j_rows.json").read_text())
    assert sorted(rows["sequences"]) == ["SeqA"] and "subset" in rows["status"]
    assert "subset" in json.loads((out / "revisit_geometry_rows.json").read_text())["status"]
    # the whole share without --sequences, or the share's every sequence named, is the share itself
    AR.main(["rows", str(copy / "route8"), str(out), "--split", str(copy / "split.json"), "--sequences", "SeqB,SeqA"])
    assert "subset" not in json.loads((out / "study_j_rows.json").read_text())["status"]


def test_a_share_with_a_sequence_lacking_units_is_refused_whole_and_runs_as_a_subset(copy):
    split = json.loads((copy / "split.json").read_text())
    split["sequences"]["SeqD"] = {"unit": "P/4", "share": "development"}      # not extracted
    (copy / "split.json").write_text(json.dumps(split))
    out = copy / "records"
    with pytest.raises(SystemExit, match="no route 8 units"):
        AR.main(["rows", str(copy / "route8"), str(out), "--split", str(copy / "split.json")])
    AR.main(["rows", str(copy / "route8"), str(out), "--split", str(copy / "split.json"), "--sequences", "SeqA,SeqB"])
    AR.main(["photos", str(copy / "junits"), str(out), "--split", str(copy / "split.json")])
    assert json.loads((out / "study_j_photos.json").read_text())["pairs"] == 9


def test_a_subset_whose_cues_separate_the_labels_is_refused_plainly(copy):
    rows_a = [_row("removed", 1, 30), _row("covered", 2, 60), _row("covered", 3, 90), _row("removed", 4, 90)]
    _route8(copy / "route8", "SeqA", "P/1", rows_a, {(0, 1): 400, (0, 2): 900, (0, 3): 100, (0, 4): 2500})
    with pytest.raises(SystemExit, match="does not converge"):
        AR.main(["rows", str(copy / "route8"), str(copy / "records"), "--split", str(copy / "split.json"),
                 "--sequences", "SeqA"])


def test_photos_gather_only_the_rows_sequences_and_refuse_a_missing_one(copy):
    out = copy / "records"
    AR.main(["rows", str(copy / "route8"), str(out), "--split", str(copy / "split.json"), "--sequences", "SeqA"])
    AR.main(["photos", str(copy / "junits"), str(out), "--split", str(copy / "split.json")])
    ph = json.loads((out / "study_j_photos.json").read_text())
    assert ph["sequences_read"] == 1 and ph["without_photo"] == 5        # no other unit in a one-sequence subset
    assert [x.name for x in (out / AR.GATHERED).iterdir()] == ["SeqA.j.json"]
    AR.main(["rows", str(copy / "route8"), str(out), "--split", str(copy / "split.json")])
    (copy / "junits" / "SeqB" / "j.json").unlink()
    with pytest.raises(SystemExit, match="lack 1 of the rows' 2 sequences"):
        AR.main(["photos", str(copy / "junits"), str(out), "--split", str(copy / "split.json")])


def test_photos_refuse_a_missing_source_even_when_an_earlier_run_gathered_it(copy):
    # an earlier run's gathered copy must not stand in for a sequence whose j.json is now missing
    out = copy / "records"
    AR.main(["rows", str(copy / "route8"), str(out), "--split", str(copy / "split.json")])
    AR.main(["photos", str(copy / "junits"), str(out), "--split", str(copy / "split.json")])
    assert (out / AR.GATHERED / "SeqB.j.json").exists()
    (copy / "junits" / "SeqB" / "j.json").unlink()
    with pytest.raises(SystemExit, match="lack 1 of the rows' 2 sequences"):
        AR.main(["photos", str(copy / "junits"), str(out), "--split", str(copy / "split.json")])
    assert not (out / AR.GATHERED / "SeqB.j.json").exists()


def test_photos_refuse_rows_that_do_not_fit_the_split(copy):
    out = copy / "records"
    AR.main(["rows", str(copy / "route8"), str(out), "--split", str(copy / "split.json")])
    split = json.loads((copy / "split.json").read_text())
    split["sequences"]["SeqB"]["unit"] = "P/9"
    (copy / "other_split.json").write_text(json.dumps(split))
    with pytest.raises(SystemExit, match="SeqB"):
        AR.main(["photos", str(copy / "junits"), str(out), "--split", str(copy / "other_split.json")])


def test_check_compares_by_content_and_ignores_the_status_lines(copy, capsys):
    a, b = copy / "a", copy / "b"
    for d in (a, b):
        AR.main(["rows", str(copy / "route8"), str(d), "--split", str(copy / "split.json")])
        AR.main(["photos", str(copy / "junits"), str(d), "--split", str(copy / "split.json")])
    assert AR.check(a, b)["all_identical"]
    w = json.loads((b / "study_j_rows.json").read_text())
    w["status"] = "another wording"
    (b / "study_j_rows.json").write_text(json.dumps(w, indent=1))
    got = AR.check(a, b)
    assert got["all_identical"] and not got["rows"]["bytes_identical"]
    w["sequences"]["SeqA"]["rows"][0]["t"] = 60
    (b / "study_j_rows.json").write_text(json.dumps(w))
    got = AR.check(a, b)
    assert not got["all_identical"] and got["rows"]["keys_differing"] == ["sequences"]
    assert got["rows"]["sequences_differing"] == ["SeqA"]
    with pytest.raises(SystemExit):
        AR.main(["check", str(a), str(b)])                                 # a difference exits non-zero
    (b / "study_j_photos.json").unlink()
    assert AR.check(a, b)["photos"] == {"present": False}
