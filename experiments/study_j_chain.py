"""Study J's rows chain by share (its public form is experiments/adt_rows.py; docs/rebuilding-rows.md): the
chain that made Aria Digital Twin's (ADT's) development rows, written so that it runs unchanged on another share
and, on the development share, rebuilds the committed records byte for byte.

The chain, from route 8's extraction units (`support_real_extract.py`: units.json and frames.npz, one folder a
sequence) onwards:

  1. **the eligible rows** (study G2's manifest, `revisit_geometry_rows.json`): route 8's rule
     (`support_real.Table.eligible`): the thing rests on a support, its mask at L has at least 25 pixels
     (`support_real.P_MIN`), and at least half of its old box's 3 x 3 x 3 grid lies inside the rectified frame at
     t (`support_real.IN_PIN`). Development computed the two numbers inside route 8's feature pass
     (`support_real.seq_features`, which also reads Depth Anything's maps); neither number reads depth, so here
     they are computed from the units alone, by the same functions (`Seq.mask`, `box_foot`);
  2. **study J's rows** (`study_j_rows.json`): the manifest's removed and covered rows with their thing, session
     unit, event and box from units.json, and route 8's frames and masks per sequence for the extraction's
     check 7 (`study_j_join.build_rows`);
  3. **the cue-balance record** (`cue_balance_weights.json`): the overlap weights on the two construction cues,
     fitted on the share's own deciding rows (`cue_balance.cmd_build`);
  4. **the photos** (`study_j_photos.json`), after study J's extraction (`study_j_extract.py`)
     has written each sequence's candidates: one photo per thing and session unit, drawn by
     `study_j_join.choose_photo` among the kept frames of **another session unit of the same share**.

**Shares.** `development` is the default and gives the development records. `reading` is ADT's held-out share:
it needs `--frozen COMMIT` (the chain's files at that commit equal to the tree's) and an output root that the
project's own file guard registered for it, which does not ship; `rehearsal` treats a few named development
session units as if they were the held-out share. A reader builds the development share, or a subset of it,
with experiments/adt_rows.py, which calls this module's record functions and not its share gate.

    python experiments/study_j_chain.py rows   <route8_units_root> <out_dir> [--share S] [--units U,U] [--frozen C]
    python experiments/study_j_chain.py photos <j_records_dir> <out_dir> [--share S] [--units U,U] [--frozen C]
    python experiments/study_j_chain.py check  <out_dir> [--against COMMIT]     # development: the committed records
    python experiments/study_j_chain.py diff   <rows_a.json> <rows_b.json>      # rows by content, not by index

Nothing here fetches ADT; ADT's licence keeps every output private to the project.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

SPLIT = ROOT / "experiments" / "adt_census_split.json"
SHARES = ("development", "reading", "rehearsal")
STORE = "held-out-store"                        # the project guard's store for ADT's held-out share
DECIDING = ("removed", "covered")
LABEL = {"removed": 0, "covered": 1}
FPS = 30.0
# the files the chain runs: in reading mode each must equal the frozen commit's
CHAIN = ("experiments/study_j_chain.py", "experiments/study_j_join.py", "experiments/support_real.py",
         "experiments/cue_balance.py", "experiments/support_real_extract.py", "experiments/study_j_extract.py",
         "experiments/adt_census.py", "experiments/adt_census_split.json")
# the committed records the development share must reproduce, by the name each is written under
RECORDS = {"manifest": "experiments/revisit_geometry_rows.json", "rows": "experiments/study_j_rows.json",
           "weights": "experiments/cue_balance_weights.json", "photos": "experiments/study_j_photos.json"}

STATUS = {
    "manifest": {"development": "the eligible rows of route 8's development features ("
                                "support_real.Table.eligible: on a support, a lifting mask of 25 pixels or more, half "
                                "the old box in the frame at t), by sequence: each row's index among its sequence's "
                                "units.json rows, stored and test frames and label; study G reads exactly these "
                                "(docs/study-g-revisit-geometry.md)",
                 "other": "the eligible rows of route 8's units of the {share} share (study_j_chain.eligible: on a "
                          "support, a lifting mask of 25 pixels or more, half the old box in the frame at t, "
                          "support_real.Table.eligible's rule), by sequence: each row's index among its sequence's "
                          "units.json rows, stored and test frames and label"},
    "rows": {"development": "CURRENT -- study J's rows (docs/study-j-join.md, section 1): study G2's 3,754 deciding "
                            "rows (revisit_geometry_rows.json) with their thing, unit, event and box from route 8's "
                            "units.json; `route8` lists route 8's frames and masks per sequence for the extraction's "
                            "check 7",
             "other": "study J's rows of the {share} share (study_j_chain.rows_record): the removed and covered rows of "
                      "the share's eligible rows with their thing, unit, event and box from route 8's units.json; "
                      "`route8` lists route 8's frames and masks per sequence for the extraction's check 7"},
    "weights": {"development": "CURRENT -- the shared cue-balance rule's overlap weights (experiments/cue_balance.py; "
                               "docs/study-v-vlm-revisit.md, section 3), one per removed or covered row of study G's "
                               "manifest",
                "other": "the shared cue-balance rule's overlap weights (experiments/cue_balance.py) fitted on the "
                         "{share} share's own removed and covered rows (study_j_chain.weights_record)"},
    "rule": "propensity of removed from log gap and log area at L, unpenalised logistic on all 3,754 rows; "
            "weight 1 - e (removed), e (covered)",
    "rule_other": "propensity of removed from log gap and log area at L, unpenalised logistic on all {n} rows of the "
                  "share; weight 1 - e (removed), e (covered)",
    "photos": {"development": "CURRENT -- study J's photo manifest (docs/study-j-join.md, section 3), frozen before "
                              "the store stage: one photo per thing and session unit, from a kept frame of another "
                              "unit (study_j_join.choose_photo)",
               "other": "study J's photo manifest of the {share} share (study_j_chain.photos_record): one photo per "
                        "thing and session unit, from a kept frame of another unit of the same share "
                        "(study_j_join.choose_photo)"},
}


# -- the share and its gate ---------------------------------------------------------------------------------------

def split() -> dict:
    return json.loads(SPLIT.read_text())["sequences"]


def share_units(share: str, units: list | None = None) -> dict:
    """{sequence: session unit} of the share. `development` and `reading` by the committed split; `rehearsal` the
    development sequences of the named units, refused unless every one is a development unit."""
    sp = split()
    if share == "development":
        return {s: v["unit"] for s, v in sp.items() if v["share"] == "development"}
    if share == "reading":
        if units:
            raise SystemExit("the held-out share is read whole: --units is for a rehearsal")
        return {s: v["unit"] for s, v in sp.items() if v["share"] == "reading"}
    if share == "rehearsal":
        dev = {v["unit"] for v in sp.values() if v["share"] == "development"}
        if not units or set(units) - dev:
            raise SystemExit(f"a rehearsal names development session units only: {sorted(set(units or []) - dev)}")
        return {s: v["unit"] for s, v in sp.items() if v["share"] == "development" and v["unit"] in set(units)}
    raise SystemExit(f"unknown share {share!r}")


def main_root() -> Path:
    """The main checkout's root: ROOT itself, or, from a git worktree, the checkout whose runs and data its links
    lead into (the parent of git's common folder)."""
    r = subprocess.run(["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=ROOT,
                       capture_output=True, text=True)
    return Path(r.stdout.strip()).parent if r.returncode == 0 and r.stdout.strip() else ROOT


def sealed_entry(path) -> str | None:
    """The project's guarded store (by its guard's registry, which does not ship) a path lies in, or None. The path is looked up as named (made
    absolute, links not followed) and as resolved (links followed), each relative to this checkout's root and to the
    main checkout's, and a store found any of these ways counts: from a git worktree, whose runs/ and data/ are links
    into the main checkout, the lookup finds what it finds from main, and a link from an open folder into a store
    still finds the store."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "guards"))
    import stores
    reg = stores.registry()
    roots = [ROOT] + [m for m in (main_root(),) if m != ROOT]
    for p in (Path(os.path.abspath(path)), Path(path).resolve()):
        rels = []
        for base in roots:
            try:
                rels.append(p.relative_to(base).as_posix())
            except ValueError:
                pass
        for rel in rels or [p.as_posix()]:
            hit = stores.sealed_hit(stores.canon(rel, None if rels else str(ROOT)), "self", reg)
            if hit:
                return hit["name"]
    return None


def _blob(commit: str, path: str) -> bytes | None:
    r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True)
    return None if r.returncode else r.stdout.replace(b"\r\n", b"\n")


def frozen_ok(commit: str) -> None:
    """Refuse unless every file of the chain at `commit` equals the tree's, line endings aside."""
    bad = [p for p in CHAIN if _blob(commit, p) != (ROOT / p).read_bytes().replace(b"\r\n", b"\n")]
    if bad:
        raise SystemExit(f"the chain differs from the frozen commit {commit}: {', '.join(bad)}: refused")


def gate(share: str, out_dir, frozen: str | None) -> None:
    """Reading: a frozen commit the chain matches, and the output inside its guarded store; development and a
    rehearsal: the output outside every guarded store."""
    where = sealed_entry(out_dir)
    if share == "reading":
        if not frozen:
            raise SystemExit("the held-out share needs --frozen COMMIT: refused")
        frozen_ok(frozen)
        if where != STORE:
            raise SystemExit(f"the held-out share writes only inside its guarded store {STORE} "
                             f"(the project's guard registry): {out_dir} is not registered there: refused")
    elif where is not None:
        raise SystemExit(f"{out_dir} lies in the guarded store {where}: only the held-out share writes there")


def status(kind: str, share: str, **kw) -> str:
    s = STATUS[kind]
    return s["development"] if share == "development" else s["other"].format(share=share, **kw)


# -- 1. the eligible rows -----------------------------------------------------------------------------------------

def eligible(seq_dir: Path) -> dict:
    """One sequence's eligible rows by route 8's rule, from its units alone: {rows, L, t, label}, each row's index
    among the sequence's units.json rows."""
    import support_real as SR
    S = SR.Seq(Path(seq_dir), None)
    out = {"rows": [], "L": [], "t": [], "label": []}
    for i, r in enumerate(S.rows):
        L, t = int(r["L"]), int(r["t"])
        on = (r.get("support") or {}).get("on") or ""
        mL = S.mask(L, int(r["uid"]))
        area = int(mL.sum()) if mL is not None else 0
        _, in_pin = SR.box_foot(S.K, S.c2w[S.pos[t]], np.array(r["box_aabb"]), np.array(r["box_R"]),
                                np.array(r["box_t"]))
        if on != "" and area >= SR.P_MIN and in_pin >= SR.IN_PIN:
            out["rows"].append(i), out["L"].append(L), out["t"].append(t), out["label"].append(r["label"])
    return out


def manifest_record(units_root: Path, seqs: dict, share: str) -> dict:
    """The share's manifest (`revisit_geometry_rows.json`'s form) over the sequences whose units exist."""
    have = sorted(s for s in seqs if (Path(units_root) / s / "units.json").exists())
    if set(seqs) - set(have):
        raise SystemExit(f"{len(set(seqs) - set(have))} of the share's sequences have no route 8 units: refused")
    man = {s: eligible(Path(units_root) / s) for s in have}
    return {"status": status("manifest", share), "rows": sum(len(v["rows"]) for v in man.values()), "sequences": man}


# -- 2. study J's rows --------------------------------------------------------------------------------------------

def rows_record(man: dict, units_root: Path, seqs: dict, share: str) -> dict:
    """`study_j_join.build_rows` on the share's manifest: its removed and covered rows with their thing, unit, event
    and box, and route 8's frames and masks per sequence."""
    out, r8 = {}, {}
    for s in sorted(man["sequences"]):
        if s not in seqs:
            raise SystemExit(f"{s} is not {share} material: refused")
        u = json.loads((Path(units_root) / s / "units.json").read_text())
        if u["record"]["session_unit"] != seqs[s]:
            raise SystemExit(f"{s}: its units' session unit is not the split's")
        rows, v = u["rows"], man["sequences"][s]
        recs = []
        for i, L, t, lab in zip(v["rows"], v["L"], v["t"], v["label"]):
            if lab not in DECIDING:
                continue
            r = rows[i]
            if (int(r["L"]), int(r["t"]), r["label"]) != (L, t, lab):
                raise SystemExit(f"{s} row {i}: units.json does not match the manifest")
            recs.append({"row": int(i), "uid": int(r["uid"]), "L": int(L), "t": int(t), "label": lab,
                         "event": r["event"], "box": [r["box_aabb"], r["box_R"], r["box_t"]]})
        out[s] = {"unit": u["record"]["session_unit"], "rows": recs}
        r8[s] = {"idx": sorted({int(r["L"]) for r in rows} | {int(r["t"]) for r in rows}),
                 "masks": sorted({(int(r["L"]), int(r["uid"])) for r in rows})}
    return {"status": status("rows", share), "sequences": out, "route8": r8}


# -- 3. the cue-balance record ------------------------------------------------------------------------------------

def weights_record(man: dict, units_root: Path, share: str) -> dict:
    """`cue_balance.cmd_build` on the share's manifest: the overlap weights fitted on its own deciding rows."""
    import cue_balance as CB
    key, lab, gap, area = [], [], [], []
    for s in sorted(man["sequences"]):
        v = man["sequences"][s]
        u = json.loads((Path(units_root) / s / "units.json").read_text())["rows"]
        z = np.load(Path(units_root) / s / "frames.npz")
        masks = {(int(f), int(uid)): b for (f, uid), b in zip(z["mask_key"], z["mask_bits"])}
        for i, L, t, label in zip(v["rows"], v["L"], v["t"], v["label"]):
            if label not in LABEL:
                continue
            r = u[i]
            if int(r["L"]) != L or int(r["t"]) != t or r["label"] != label:
                raise SystemExit(f"{s} row {i}: units.json does not match the manifest")
            b = masks.get((int(L), int(r["uid"])))
            if b is None:
                raise SystemExit(f"{s} row {i}: no mask at L")
            key.append((s, int(i), int(L), int(t)))
            lab.append(label)
            gap.append((t - L) / FPS)
            area.append(int(np.unpackbits(b).sum()))
    y = np.array([LABEL[x] for x in lab])
    w, e, coef = CB.overlap_weights(CB.cue_matrix(gap, area), y)
    rec = {"status": status("weights", share),
           "rule": STATUS["rule"] if share == "development" else STATUS["rule_other"].format(n=f"{len(y):,}"),
           "coef": coef, "key": key, "label": lab, "gap_s": [round(x, 6) for x in gap], "area_px": area,
           "e": [round(float(x), 12) for x in e], "w": [round(float(x), 12) for x in w]}
    rec["w"] = [float(x) for x in rec["w"]]
    rec["digest"] = CB.digest(rec)
    return rec


# -- 4. the photos ------------------------------------------------------------------------------------------------

def photos_record(records: Path, rows: dict, seqs: dict, share: str) -> dict:
    """`study_j_join.build_photos` on the share: candidates from the share's own extraction records only (a record of
    any other sequence refuses), one photo per (thing, session unit) the share's rows ask about, from another unit
    of the share. The records must be the whole extraction: exactly one for every sequence the rows name (a sequence
    the extraction failed on leaves none, and a missing candidate pool would read as "no photo"), else refused."""
    import study_j_join as J
    cands: dict = {}
    paths = sorted(Path(records).glob("*.j.json"))
    read: set = set()
    for p in paths:
        j = json.loads(p.read_text())
        rec = j["record"]
        if rec["sequence"] not in seqs or seqs[rec["sequence"]] != rec["session_unit"]:
            raise SystemExit(f"{p.name}: not a record of the {share} share: refused")
        if rec["sequence"] in read:
            raise SystemExit(f"{p.name}: a second extraction record of {rec['sequence']}: refused")
        read.add(rec["sequence"])
        for c in j["cands"]:
            cands.setdefault(int(c["uid"]), []).append({"seq": rec["sequence"], "unit": rec["session_unit"],
                                                        "frame": int(c["frame"]), "vis": c["vis"], "box": c["box"]})
    asked = {s for s, v in rows["sequences"].items() if v["rows"]}        # the sequences with a deciding row
    missing = sorted(asked - read)
    if missing:
        raise SystemExit(f"the extraction records lack {len(missing)} of the rows' {len(asked)} sequences "
                         f"({', '.join(missing[:3])}{' ...' if len(missing) > 3 else ''}): refused")
    need = sorted({(r["uid"], r["unit"]) for r in J.row_list(rows)})
    photos = []
    for uid, unit in need:
        c = J.choose_photo(cands.get(uid, []), uid, unit)
        photos.append({"uid": uid, "unit": unit} | ({k: c[k] for k in ("seq", "frame", "vis", "box")} if c else {"seq": None}))
    return {"status": status("photos", share), "sequences_read": len(paths), "pairs": len(need),
            "without_photo": sum(p["seq"] is None for p in photos), "photos": photos}


# -- writing and checking -----------------------------------------------------------------------------------------

def dumps(kind: str, rec: dict) -> bytes:
    """Each record serialised as its committed file is (the photos indented 0, the others compact; the manifest with
    json's default separators)."""
    if kind == "photos":
        return json.dumps(rec, indent=0).encode()
    if kind == "manifest":
        return json.dumps(rec).encode()
    return json.dumps(rec, separators=(",", ":")).encode()


NAMES = {k: Path(v).name for k, v in RECORDS.items()}


def write(out_dir: Path, kind: str, rec: dict) -> Path:
    p = Path(out_dir) / NAMES[kind]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(dumps(kind, rec))
    return p


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check(out_dir: Path, against: str = "HEAD", kinds=tuple(RECORDS)) -> dict:
    """Each rebuilt record against the committed one at `against`: byte for byte (line endings aside), with both
    digests; where they differ, the JSON keys that differ."""
    out = {"against": against}
    for k in kinds:
        p = Path(out_dir) / NAMES[k]
        if not p.exists():
            out[k] = {"present": False}
            continue
        mine, ref = p.read_bytes().replace(b"\r\n", b"\n"), _blob(against, RECORDS[k])
        r = {"identical": mine == ref, "sha256": sha(mine), "sha256_committed": sha(ref) if ref else None}
        if not r["identical"] and ref is not None:
            a, b = json.loads(mine), json.loads(ref)
            r["keys_differing"] = sorted(x for x in set(a) | set(b) if a.get(x) != b.get(x))
        out[k] = r
    out["all_identical"] = all(out[k].get("identical") for k in kinds)
    return out


def row_keys(rows: dict) -> dict:
    """Rows by content: (seq, event, uid, L, t) -> label, for comparing two rows files whose row indices differ."""
    return {(s, r["event"], int(r["uid"]), int(r["L"]), int(r["t"])): r["label"]
            for s, v in rows["sequences"].items() for r in v["rows"]}


def rows_diff(a: dict, b: dict) -> dict:
    """Two rows files compared by content: rows in both with the same label, in one only, by label and by sequence;
    the row index aside (it shifts when an earlier row of its sequence is added or dropped)."""
    ka, kb = row_keys(a), row_keys(b)
    both = set(ka) & set(kb)
    only_a, only_b = sorted(set(ka) - set(kb)), sorted(set(kb) - set(ka))
    relab = sorted(k for k in both if ka[k] != kb[k])
    count = lambda keys, src: {lab: sum(1 for k in keys if src[k] == lab) for lab in DECIDING}   # noqa: E731
    return {"rows_a": len(ka), "rows_b": len(kb), "same": len(both) - len(relab), "label_changed": len(relab),
            "only_a": count(only_a, ka), "only_b": count(only_b, kb),
            "events_touched": len({(k[0], k[1]) for k in only_a + only_b + relab}),
            "sequences_touched": len({k[0] for k in only_a + only_b + relab}),
            "examples_only_a": [list(k) for k in only_a[:5]], "examples_only_b": [list(k) for k in only_b[:5]]}


VOLATILE = {"seconds", "seconds_kept", "share", "frozen"}       # a record's fields that a rerun may change


def _npz_same(a: Path, b: Path) -> dict:
    """Two .npz files array by array: the arrays equal, those that differ, those in one only."""
    with np.load(a) as x, np.load(b) as y:
        both = sorted(set(x.files) & set(y.files))
        diff = [k for k in both if x[k].shape != y[k].shape or not np.array_equal(x[k], y[k])]
        return {"same": [k for k in both if k not in diff], "differ": diff,
                "only_new": sorted(set(x.files) - set(y.files)), "only_kept": sorted(set(y.files) - set(x.files))}


def _frames_by_number(p: Path) -> dict:
    """route 8's frames.npz by frame number: (JPEG bytes, depth, pose), and the masks by (frame, thing)."""
    with np.load(p) as z:                         # each array read once (an NpzFile decompresses on every access)
        idx, off, rgb, dep, c2w = z["idx"], z["rgb_off"], z["rgb"], z["depth_mm"], z["c2w"]
        keys, bits = z["mask_key"], z["mask_bits"]
    fr = {int(f): (rgb[off[n]:off[n + 1]].tobytes(), dep[n].tobytes(), c2w[n].tobytes()) for n, f in enumerate(idx)}
    masks = {(int(f), int(u)): b.tobytes() for (f, u), b in zip(keys, bits)}
    return {"frames": fr, "masks": masks}


def compare_route8(new: Path, kept: Path) -> dict:
    """A fresh route 8 unit against the kept one: rows by content (event, thing, L, t, label), the record's counts,
    and every frame and mask both hold, byte for byte. Development's kept rows carry the corrected label test's
    verdicts applied after extraction (`label_v1` the first label), so a fresh extraction, which applies the
    corrected test at once, may keep other test frames on events where the two tests disagreed."""
    un, uk = (json.loads((Path(d) / "units.json").read_text()) for d in (new, kept))
    key = lambda r: (r["event"], int(r["uid"]), int(r["L"]), int(r["t"]), r["label"])   # noqa: E731
    kn, kk = [key(r) for r in un["rows"]], [key(r) for r in uk["rows"]]
    relabelled = {r["event"] for r in uk["rows"] if r.get("label_v1", r["label"]) != r["label"]}
    only_n, only_k = sorted(set(kn) - set(kk)), sorted(set(kk) - set(kn))
    rec = {k: (un["record"].get(k), uk["record"].get(k)) for k in sorted(set(un["record"]) | set(uk["record"]))
           if k not in VOLATILE and k != "labelled" and un["record"].get(k) != uk["record"].get(k)}
    fn, fk = _frames_by_number(Path(new) / "frames.npz"), _frames_by_number(Path(kept) / "frames.npz")
    both_f = set(fn["frames"]) & set(fk["frames"])
    both_m = set(fn["masks"]) & set(fk["masks"])
    return {"rows_new": len(kn), "rows_kept": len(kk), "rows_same": len(set(kn) & set(kk)),
            "rows_only_new": len(only_n), "rows_only_kept": len(only_k),
            "events_differing": sorted({k[0] for k in only_n + only_k}),
            "events_relabelled_in_development": sorted(relabelled),
            "differing_events_not_relabelled": sorted({k[0] for k in only_n + only_k} - relabelled),
            "record_fields_differing": rec,
            "frames_both": len(both_f), "frames_same": sum(fn["frames"][f] == fk["frames"][f] for f in both_f),
            "masks_both": len(both_m), "masks_same": sum(fn["masks"][m] == fk["masks"][m] for m in both_m)}


def compare_junit(new: Path, kept: Path) -> dict:
    """A fresh study J unit against the kept one: kept.npz and frames.npz array by array, and j.json with the
    record's volatile fields aside."""
    jn, jk = (json.loads((Path(d) / "j.json").read_text()) for d in (new, kept))
    for j in (jn, jk):
        for k in VOLATILE:
            j["record"].pop(k, None)
    return {"kept": _npz_same(Path(new) / "kept.npz", Path(kept) / "kept.npz"),
            "frames": _npz_same(Path(new) / "frames.npz", Path(kept) / "frames.npz"),
            "j_json_same": jn == jk, "j_json_keys_differing": sorted(k for k in jn if jn[k] != jk.get(k)),
            "record_fields_differing": sorted(k for k in jn["record"] if jn["record"][k] != jk["record"].get(k))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rows", "photos"):
        p = sub.add_parser(name)
        p.add_argument("source", help="route 8's units root (rows) or study J's extraction records (photos)")
        p.add_argument("out_dir")
        p.add_argument("--share", choices=SHARES, default="development")
        p.add_argument("--units", default="", help="a rehearsal's development session units, comma-separated")
        p.add_argument("--frozen", default=None, help="the held-out share's frozen commit")
        if name == "photos":
            p.add_argument("--rows", default=None, help="the share's study_j_rows.json (default: out_dir's)")
    p = sub.add_parser("check")
    p.add_argument("out_dir")
    p.add_argument("--against", default="HEAD")
    p.add_argument("--out", default=None)
    p = sub.add_parser("diff")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("units")
    p.add_argument("kind", choices=("route8", "j"))
    p.add_argument("new_root", help="a fresh extraction's unit folders")
    p.add_argument("kept_root", help="the kept extraction's unit folders")
    p.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "units":
        f = compare_route8 if a.kind == "route8" else compare_junit
        seqs = sorted(p.name for p in Path(a.new_root).iterdir() if (p / "DONE").exists())
        rec = {s: f(Path(a.new_root) / s, Path(a.kept_root) / s) for s in seqs}
        if a.out:
            Path(a.out).write_text(json.dumps(rec, indent=1, default=list))
        print(json.dumps(rec, indent=1, default=list)[:4000])
        return
    if a.cmd in ("rows", "photos"):
        gate(a.share, a.out_dir, a.frozen)
        seqs = share_units(a.share, [u for u in a.units.split(",") if u])
        if a.cmd == "rows":
            man = manifest_record(Path(a.source), seqs, a.share)
            write(a.out_dir, "manifest", man)
            write(a.out_dir, "rows", rows_record(man, Path(a.source), seqs, a.share))
            write(a.out_dir, "weights", weights_record(man, Path(a.source), a.share))
            # the census split beside them, so that the folder is a whole source for percept.views.adt (its
            # unit_folds keep development's halves for development's units, a rehearsal's included, and put
            # another share's units in one fold)
            (Path(a.out_dir) / SPLIT.name).write_bytes(SPLIT.read_bytes())
            print(json.dumps({"share": a.share, "sequences": len(man["sequences"]), "eligible": man["rows"]}))
        else:
            rows = json.loads(Path(a.rows or Path(a.out_dir) / NAMES["rows"]).read_text())
            rec = photos_record(Path(a.source), rows, seqs, a.share)
            write(a.out_dir, "photos", rec)
            print(json.dumps({k: rec[k] for k in ("sequences_read", "pairs", "without_photo")}))
    elif a.cmd == "check":
        rec = check(Path(a.out_dir), a.against)
        if a.out:
            Path(a.out).write_text(json.dumps(rec, indent=1))
        print(json.dumps(rec, indent=1))
    else:
        print(json.dumps(rows_diff(json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text())), indent=1))


if __name__ == "__main__":
    main()
