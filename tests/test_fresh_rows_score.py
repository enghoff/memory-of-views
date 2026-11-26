"""The fresh-rows audit's verdict rules and bar (experiments/fresh_rows/audit_score.py; docs/fresh-rows-pilot.md); since
Codex's design review of 21 November 2026 (point 5), qualification counts keyed questions, not items, and the bar
needs two complete readers."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "fresh_rows"))
import audit_score as S  # noqa: E402


def test_removed_verdicts():
    assert S.verdict("removed", ("NOT_THERE", "OPEN_EMPTY")) == "verified"
    assert S.verdict("removed", ("CANNOT_TELL", "OPEN_EMPTY")) == "verified"
    assert S.verdict("removed", ("THERE", "OPEN_EMPTY")) == "contradicted"
    assert S.verdict("removed", ("NOT_THERE", "OTHER_THING")) == "contradicted"
    assert S.verdict("removed", ("NOT_THERE", "THING_VISIBLE")) == "contradicted"
    assert S.verdict("removed", ("NOT_THERE", "BLOCKED")) == "unverified"
    assert S.verdict("removed", None) == "unverified"


def test_covered_verdicts():
    assert S.verdict("covered", ("THERE", "BLOCKED")) == "verified"
    assert S.verdict("covered", ("CANNOT_TELL", "BLOCKED")) == "unverified"
    assert S.verdict("covered", ("NOT_THERE", "BLOCKED")) == "contradicted"
    assert S.verdict("covered", ("THERE", "OPEN_EMPTY")) == "contradicted"
    assert S.verdict("covered", ("THERE", "THING_VISIBLE")) == "contradicted"


def test_controls():
    assert S.verdict("q_same", ("THERE", "THING_VISIBLE")) == "verified"
    assert S.verdict("q_swap", ("NOT_THERE", "OTHER_THING")) == "verified"
    assert S.verdict("q_swap", ("THERE", "THING_VISIBLE")) == "contradicted"
    assert S.verdict("q_blocked", ("THERE", "BLOCKED")) == "verified"


def test_parse_and_bar(tmp_path):
    (tmp_path / "r1.txt").write_text("abc | Q1=THERE | Q2=BLOCKED | a bag\n`def` | Q1=NOT_THERE | Q2=OPEN_EMPTY | x\n"
                                     "junk line\n", encoding="utf-8")
    p = S.parse(tmp_path / "r1.txt")
    assert p == {"abc": ("THERE", "BLOCKED"), "def": ("NOT_THERE", "OPEN_EMPTY")}
    assert abs(S.upper(3, 60) - 0.1242) < 1e-3
    assert abs(S.upper(2, 40) - 0.1492) < 1e-3
    assert S.upper(5, 5) == 1.0


def test_answering_only_q2_on_same_and_swapped_controls_does_not_qualify():
    # Codex's example: 12 same, 12 swapped and 8 blocked controls; Q1 left CANNOT_TELL on the first 24
    key = {f"s{i}": {"kind": "q_same"} for i in range(12)}
    key |= {f"w{i}": {"kind": "q_swap"} for i in range(12)}
    key |= {f"b{i}": {"kind": "q_blocked"} for i in range(8)}
    ans = {f"s{i}": ("CANNOT_TELL", "THING_VISIBLE") for i in range(12)}
    ans |= {f"w{i}": ("CANNOT_TELL", "OTHER_THING") for i in range(12)}
    ans |= {f"b{i}": ("THERE", "BLOCKED") for i in range(8)}
    assert all(S.verdict(key[i]["kind"], a) == "verified" for i, a in ans.items())     # every item verified...
    q = S.qualify(key, ans)
    assert (q["keyed"], q["committed"], q["right"]) == (64, 40, 40) and not q["passes"]   # ...but 62.5% committed


def test_a_floating_outline_is_answered_by_cannot_tell():
    key = {"f": {"kind": "q_float"}, "e": {"kind": "q_empty"}}
    q = S.qualify(key, {"f": ("CANNOT_TELL", "CANNOT_TELL"), "e": ("NOT_THERE", "OPEN_EMPTY")})
    assert (q["keyed"], q["committed"], q["right"], q["passes"]) == (4, 4, 4, True)
    assert S.verdict("q_float", ("NOT_THERE", "OPEN_EMPTY")) == "contradicted"


def test_the_bar_refuses_one_reader_and_two_first_rows_of_a_room(tmp_path):
    key = {"a": {"kind": "removed", "room": "r1", "rank": 0}, "b": {"kind": "covered", "room": "r1", "rank": 0}}
    (tmp_path / "key.json").write_text(json.dumps(key))
    ans = tmp_path / "ans"
    ans.mkdir()
    (ans / "reader1.txt").write_text("a | Q1=NOT_THERE | Q2=OPEN_EMPTY | x\nb | Q1=THERE | Q2=BLOCKED | x\n")
    cmd = [sys.executable, "-I", str(ROOT / "experiments" / "fresh_rows" / "audit_score.py"),
           str(tmp_path / "key.json"), str(ans)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "exactly two readers" in r.stderr
    (ans / "reader2.txt").write_text("a | Q1=NOT_THERE | Q2=OPEN_EMPTY | x\nb | Q1=THERE | Q2=BLOCKED | x\n")
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.loads((ans / "score.json").read_text())
    assert out["bar"]["classes"]["removed"]["failed"] == 0
    key["c"] = {"kind": "removed", "room": "r1", "rank": 0}
    (tmp_path / "key.json").write_text(json.dumps(key))
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "two first rows of one room" in r.stderr


# The project's decision of 21 November 2026 (17:20Z, before any reader answer): several rows a room, with a
# room-clustered bound (Korn and Graubard's effective sample size, degrees of freedom from the rooms, the design
# effect at least 1 + (m_w - 1) * RHO0 since Codex's review of the change), and the frozen one-row-a-room bar beside.

def rooms(fails):
    """[(failed, rows)] for rooms of three rows, `fails` failures each."""
    return [(f, 3) for f in fails]


def test_no_failures_give_the_clopper_pearson_bound_on_fewer_rows():
    u = S.kg_upper(rooms([0] * 20))
    from scipy.stats import t
    n = 60 / (1 + 2 * S.RHO0) * (t.ppf(0.95, 59) / t.ppf(0.95, 19)) ** 2
    assert abs(u["upper"] - (1 - 0.05 ** (1 / n))) < 1e-9
    assert u["upper95"] > S.upper(0, 60) and u["upper95"] < S.upper(0, 20)


def test_failures_sharing_a_room_widen_the_bound():
    spread = S.kg_upper(rooms([1] * 6 + [0] * 14))         # six failures in six rooms
    shared = S.kg_upper(rooms([3, 3] + [0] * 18))          # six failures in two rooms
    assert spread["share"] == shared["share"] == 0.1
    assert shared["upper95"] > spread["upper95"] + 0.05
    assert shared["deff"] > 2.5
    # spread failures bound as rows with the floor's dependence allowed for, bar the degrees-of-freedom correction
    assert S.upper(6, 60) < spread["upper95"] < S.upper(6, 60) + 0.06


def test_weights_count_a_rooms_events():
    # room 1: 3 rows of 30 events, one failed; rooms 2-3: 3 rows of 3 events, none failed
    w = S.kg_upper([(1, 3), (0, 3), (0, 3)], weights=[10, 1, 1])
    assert abs(w["share"] - 10 / 36) < 1e-3
    assert abs(S.kg_upper([(1, 3), (0, 3), (0, 3)])["share"] - 1 / 9) < 1e-3


def test_the_bar_takes_several_rows_of_a_room_and_reports_the_first_rows_beside(tmp_path):
    key, a1 = {}, []
    for r in range(6):
        for rank in range(3):
            i = f"c{r}{rank}"
            key[i] = {"kind": "covered", "room": f"r{r}", "rank": rank, "room_events": 6, "room_rows": 3}
            bad = (r == 0 and rank == 1)                     # one failed covered row, not a first row
            a1.append(f"{i} | Q1=THERE | Q2={'OPEN_EMPTY' if bad else 'BLOCKED'} | x")
        i = f"m{r}"
        key[i] = {"kind": "removed", "room": f"r{r}", "rank": 0, "room_events": 1, "room_rows": 1}
        a1.append(f"{i} | Q1=NOT_THERE | Q2=OPEN_EMPTY | x")
    key["gone"] = {"kind": "covered", "room": "r9", "rank": 0, "room_events": 1, "room_rows": 1}
    (tmp_path / "key.json").write_text(json.dumps(key))
    (tmp_path / "drop.json").write_text(json.dumps({"gone": "no sharp test frame"}))
    ans = tmp_path / "ans"
    ans.mkdir()
    (ans / "reader1.txt").write_text("\n".join(a1) + "\n")
    (ans / "reader2.txt").write_text("\n".join(a1) + "\n")
    cmd = [sys.executable, "-I", str(ROOT / "experiments" / "fresh_rows" / "audit_score.py"),
           str(tmp_path / "key.json"), str(ans), "--drop", str(tmp_path / "drop.json")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = json.loads((ans / "score.json").read_text())
    cov = out["bar"]["classes"]["covered"]
    assert (cov["rows"], cov["rooms"], cov["failed"]) == (18, 6, 1)
    first = out["one_row_a_room"]["classes"]["covered"]
    assert (first["rows_rooms"], first["failed"]) == (6, 0)
    assert out["dropped"] == {"gone": "no sharp test frame"}
    assert "weighted" in out and out["weighted"]["classes"]["covered"]["failed"] == 1


# Codex's review of the change (21 November 2026, point 1): with no failure the effective sample size must not
# assume independent rows. The design effect is floored at 1 + (m_w - 1) * RHO0, m_w the size-weighted rows a room.

def test_no_failures_still_count_the_rooms_dependence():
    rs = [(0, 8), (0, 7), (0, 7)] + [(0, 4)] * 3 + [(0, 3)] * 4 + [(0, 2)] + [(0, 1)] * 9     # the removed layout
    u = S.kg_upper(rs)
    n = sum(m for _, m in rs)
    m_w = sum(m * m for _, m in rs) / n
    assert abs(u["deff"] - (1 + (m_w - 1) * S.RHO0)) < 1e-3
    assert u["upper95"] > S.upper(0, n) * 1.5                 # far from the independent rows' bound
    assert u["upper95"] < S.upper(0, len(rs))                 # but tighter than counting rooms alone
    assert S.kg_upper([(0, 1)] * 20)["deff"] == 1.0           # one row a room: no dependence to allow for


def test_the_design_effect_is_the_larger_of_the_floor_and_the_rooms_spread():
    shared = S.kg_upper(rooms([3, 3] + [0] * 18))
    assert shared["deff"] > 1 + 2 * S.RHO0                    # bunched failures: the estimate exceeds the floor
    spread = S.kg_upper(rooms([1] * 6 + [0] * 14))
    assert abs(spread["deff"] - (1 + 2 * S.RHO0)) < 1e-3      # spread failures: the floor


# Codex's review of the change, point 2: each control kind's decisive Q2 answer is qualified on its own.

def test_a_reader_missing_every_blocked_and_floating_q2_does_not_qualify():
    key = {f"s{i}": {"kind": "q_same"} for i in range(11)} | {f"w{i}": {"kind": "q_swap"} for i in range(11)}
    key |= {f"b{i}": {"kind": "q_blocked"} for i in range(3)} | {f"e{i}": {"kind": "q_empty"} for i in range(8)}
    key |= {f"f{i}": {"kind": "q_float"} for i in range(3)}
    good = {"q_same": ("THERE", "THING_VISIBLE"), "q_swap": ("NOT_THERE", "OTHER_THING"),
            "q_blocked": ("THERE", "BLOCKED"), "q_empty": ("NOT_THERE", "OPEN_EMPTY"),
            "q_float": ("NOT_THERE", "CANNOT_TELL")}
    ans = {i: good[k["kind"]] for i, k in key.items()}
    assert S.qualify(key, ans)["passes"]
    ans |= {f"b{i}": ("THERE", "OPEN_EMPTY") for i in range(3)} | {f"f{i}": ("NOT_THERE", "OPEN_EMPTY")
                                                                   for i in range(3)}
    q = S.qualify(key, ans)
    assert q["right"] >= 0.9 * q["committed"]                 # the pooled rule alone would pass (66 of 72)
    assert not q["passes"] and not q["per_kind"]["q_blocked"]["passes"] and not q["per_kind"]["q_float"]["passes"]
