"""Tests for distill_econ/tables.py on a synthetic runs/ tree with hand-computed costs.

    python3 tests/test_tables.py            (standard library only)

The tree is created in a fresh temp dir (under $DISTILL_TEST_TMP if set) and removed afterwards.
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distill_econ import tables  # noqa: E402


def wj(root, rel, obj):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def wl(root, rel, rows):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))


def student_eval(acc, turn=50.0, steps=7.5, cats=(10, 20, 30, 40), hz=(60, 40, 20)):
    """Shape written by distill_econ/evaluate.py (student.rollout_metrics): plain numbers per bucket."""
    return {"n_episodes": 240, "task_acc": acc, "turn_acc": turn, "valid_json_rate": 90.0, "tool_call_step_rate": 70.0,
            "mean_steps": steps,
            "by_category": dict(zip(["base", "long_context", "miss_func", "miss_param"], [cats[0], cats[3], cats[1], cats[2]])),
            "by_horizon": dict(zip(["short", "mid", "long"], hz))}


def led(run, kind, phase, **kw):
    row = {"ts": "t", "run": run, "kind": kind, "phase": phase, "fresh_in": 0, "cached_in": 0, "out": 0,
           "requests": 0, "gpu_hours": 0.0, "n_gpus": 4, "wall_s": 0.0, "note": ""}
    row.update(kw)
    return row


def build_tree(root, alg1_high_acc=40.0, with_alg3_tiers=True):
    # T0. Teacher metrics use bfcl_env.summarize's shape: {"n", "task_acc"} per bucket.
    wj(root, "runs/t0_teacher/metrics.json", {
        "n_episodes": 240, "n_expected": 240, "task_acc": 60.0, "turn_acc": 80.0, "valid_json_rate": 100.0,
        "tool_call_step_rate": 75.0, "mean_steps": 9.25,
        "by_category": {"base": {"n": 60, "task_acc": 70.0}, "miss_func": {"n": 60, "task_acc": 55.0},
                        "miss_param": {"n": 60, "task_acc": 50.0}, "long_context": {"n": 60, "task_acc": 65.0}},
        "by_horizon": {"short": {"n": 80, "task_acc": 75.0}, "mid": {"n": 100, "task_acc": 60.0},
                       "long": {"n": 60, "task_acc": 40.0}},
        "speed": {"tok_per_s_per_request_sum": 123.44, "tok_per_s_per_request_mean": 130.0,
                  "tok_per_s_overall_this_run": 2500.0}, "concurrency": 32})
    ev = student_eval(1.5)
    ev.update(pass_at_k=5.0, k=8, samples=8, avg_tok_per_s_per_request=88.8, throughput_tok_per_s=4000.0)
    wj(root, "runs/t0_student/eval_test.json", ev)

    # Teacher tiers (build_traces.py nests them under "tiers").
    wj(root, "data/teacher/tiers.json", {"attempts_total": 3000, "tiers": {
        "low": {"M": 140, "fresh_in": 1_000_000, "cached_in": 4_000_000, "out": 2_000_000, "requests": 1000,
                "attempts": 200, "C_T_flash": 1.26, "C_T_frontier": 24.0},
        "mid": {"M": 560, "fresh_in": 4_000_000, "cached_in": 16_000_000, "out": 8_000_000, "requests": 4000,
                "attempts": 800, "C_T_flash": 5.04, "C_T_frontier": 96.0},
        "high": {"M": 2000, "requested_M": 2240, "fresh_in": 16_000_000, "cached_in": 64_000_000, "out": 32_000_000,
                 "requests": 16000, "attempts": 3000, "C_T_flash": 20.16, "C_T_frontier": 384.0}}})

    ledger = [
        led("alg1_M140", "gpu", "train", gpu_hours=0.4),
        led("alg1_M560", "gpu", "train", gpu_hours=1.6),
        led("alg1_M2240", "gpu", "train", gpu_hours=6.0),
        led("alg1_M2240", "gpu", "eval", gpu_hours=99.0, n_gpus=1),  # eval time must be ignored
        led("rm_M560", "gpu", "rm_train", gpu_hours=2.0),
        led("rm_M2240", "gpu", "rm_train", gpu_hours=5.0),
        led("alg2_negatives", "gpu", "rm_negatives", gpu_hours=77.0, n_gpus=1),  # not used: shares come from gpu_s
    ]
    ledger += [led("alg2_mid", "gpu", "grpo", gpu_hours=4.0, step=s, note=f"steps up to {s}") for s in (25, 50, 75)]
    ledger += [led("alg2_mid", "gpu", "grpo", gpu_hours=4.0, note="steps up to 100")]  # step only in the note
    ledger += [led("alg2_high", "gpu", "grpo", gpu_hours=10.0, step=s) for s in (50, 100)]
    for s, hrs, k in ((25, 5.0, 1), (50, 5.0, 1), (100, 10.0, 2)):
        ledger.append(led("alg3", "gpu", "grpo", gpu_hours=hrs, step=s))
        ledger.append(led("alg3", "teacher", "judge", fresh_in=2_000_000 * k, cached_in=6_000_000 * k,
                          out=500_000 * k, requests=3200 * k, step=s))
    wl(root, "runs/ledger.jsonl", ledger)

    # Alg-1
    wj(root, "runs/alg1_M140/eval_test.json", student_eval(20.0, turn=40.0, steps=6.0))
    wj(root, "runs/alg1_M560/eval_test.json", student_eval(35.0, turn=55.0, steps=7.0))
    wj(root, "runs/alg1_M2240/eval_test.json", student_eval(alg1_high_acc, turn=58.0, steps=8.0, cats=(41, 42, 43, 44)))

    # Alg-2: negatives shares, RM summaries, mid and high runs; the low tier is missing altogether.
    wl(root, "data/alg2/negatives.shard0of2.jsonl", [
        {"trace_index": 0, "gpu_s": 360.0}, {"trace_index": 100, "gpu_s": 720.0}, {"trace_index": 560, "gpu_s": 3600.0}])
    wl(root, "data/alg2/negatives.shard1of2.jsonl", [
        {"trace_index": 559, "gpu_s": 360.0}, {"trace_index": 1999, "gpu_s": 7200.0}, {"trace_index": 2100, "gpu_s": 9999.0}])
    wj(root, "runs/rm_M560/rm_summary.json", {"run": "rm_M560", "M": 560, "val_pair_acc": 0.9})
    wj(root, "runs/rm_M2240/rm_summary.json", {"run": "rm_M2240", "M": 2000, "val_pair_acc": 0.95})
    wl(root, "runs/alg2_mid/train_log.jsonl", [
        {"step": 1, "zero_var_pct": 50.0, "mean_steps": 5.0},
        {"step": 25, "zero_var_pct": 10.0, "val_acc": 10.0}, {"step": 50, "zero_var_pct": 20.0, "val_acc": 30.0},
        {"step": 75, "zero_var_pct": 30.0, "val_acc": 30.0}, {"step": 100, "zero_var_pct": 40.0, "val_acc": 20.0}])
    wj(root, "runs/alg2_mid/eval_test_step25.json", student_eval(15.0))
    wj(root, "runs/alg2_mid/eval_test_step50.json", student_eval(45.0, turn=60.0, steps=7.5))
    wj(root, "runs/alg2_mid/eval_test_step100.json", student_eval(38.0, turn=52.0, steps=11.0))
    (Path(root) / "runs/alg2_mid/trigger.txt").write_text("F3\n")
    wl(root, "runs/alg2_high/train_log.jsonl", [
        {"step": 50, "zero_var_pct": 5.0, "val_acc": 40.0}, {"step": 100, "zero_var_pct": 15.0, "val_acc": 50.0}])
    wj(root, "runs/alg2_high/eval_test_step50.json", student_eval(50.0))
    wj(root, "runs/alg2_high/eval_test_step100.json", student_eval(55.0, turn=66.0, steps=9.0, cats=(51, 52, 53, 54)))

    # Alg-3: one run, tiers are checkpoints.
    if with_alg3_tiers:
        wj(root, "runs/alg3/tiers.json", {"low": 25, "mid": 50, "high": 100})
    wl(root, "runs/alg3/train_log.jsonl", [
        {"step": 25, "zero_var_pct": 0.0, "val_acc": 20.0}, {"step": 50, "zero_var_pct": 10.0, "val_acc": 45.0},
        {"step": 100, "zero_var_pct": 20.0, "val_acc": 40.0}])
    wj(root, "runs/alg3/eval_test_step25.json", student_eval(30.0))
    wj(root, "runs/alg3/eval_test_step50.json", student_eval(48.0, turn=63.0, steps=8.5, cats=(61, 62, 63, 64), hz=(71, 72, 73)))
    wj(root, "runs/alg3/eval_test_step100.json", student_eval(44.0, turn=59.0, steps=12.0))


def close(a, b, tol=1e-9):
    assert a is not None and abs(a - b) <= tol * max(1.0, abs(b)), (a, b)


def cell(md, table_marker, row_startswith, col):
    """Cell `col` (0-based) of the first row starting with `row_startswith` after `table_marker`."""
    lines = md[md.index(table_marker):].splitlines()
    for ln in lines:
        if ln.startswith("| " + row_startswith):
            return [c.strip() for c in ln.strip().strip("|").split("|")][col]
    raise AssertionError(f"row {row_startswith!r} not found after {table_marker!r}")


def t1_cell(md, alg, tier, col):
    lines = md[md.index("## Table T1"):md.index("## Table T2")].splitlines()
    for ln in lines:
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) > 2 and alg in c[0] and c[1] == tier:
            return c[col]
    raise AssertionError((alg, tier))


def test_main(base):
    root = Path(tempfile.mkdtemp(prefix="tables_main_", dir=base))
    try:
        build_tree(root)
        assert tables.main(["--root", str(root), "--quiet"]) == 0
        md = (root / "docs/RESULTS.md").read_text()
        res = json.loads((root / "docs/results.json").read_text())

        # ---- T0
        assert cell(md, "## Table T0", "**Teacher", 2) == "60.0"
        assert cell(md, "## Table T0", "**Teacher", 5) == "—"
        assert cell(md, "## Table T0", "**Teacher", 6) == "9.25"
        assert cell(md, "## Table T0", "**Teacher", 7) == "123.4"
        assert cell(md, "## Table T0", "**Raw Student", 2) == "1.5"
        assert cell(md, "## Table T0", "**Raw Student", 5) == "5.0"
        assert cell(md, "## Table T0", "**Raw Student", 7) == "88.8"

        # ---- T1 Alg-1 (hand-computed: flash $0.16 in, $0.04 cached, $0.47 out per 1M; GPU $2.50/h)
        a1 = res["T1"]["alg1"]
        close(a1["low"]["cost"]["C_T_flash"], 1.26)
        close(a1["low"]["cost"]["C_S"], 1.0)
        close(a1["low"]["cost"]["C_flash"], 2.26)
        close(a1["low"]["cost"]["C_frontier"], 24.0 + 1.0)
        close(a1["mid"]["cost"]["C_flash"], 5.04 + 4.0)
        close(a1["high"]["cost"]["gpu_hours"], 6.0)  # the eval ledger row (99 h) is not counted
        close(a1["high"]["cost"]["C_flash"], 20.16 + 15.0)
        assert a1["high"]["scale"] == "M=2000" and a1["high"]["M"] == 2000
        assert t1_cell(md, "Alg-1", "Low", 3) == "1.000" and t1_cell(md, "Alg-1", "Low", 4) == "4.000"
        assert t1_cell(md, "Alg-1", "Low", 5) == "2.000" and t1_cell(md, "Alg-1", "Low", 6) == "1,000"
        assert t1_cell(md, "Alg-1", "Low", 7) == "1.26" and t1_cell(md, "Alg-1", "Low", 8) == "0.40"
        assert t1_cell(md, "Alg-1", "Low", 10) == "2.26" and t1_cell(md, "Alg-1", "Low", 11) == "20.0"
        assert t1_cell(md, "Alg-1", "Low", 13) == "—"
        assert t1_cell(md, "Alg-1", "High", 10) == "35.16"

        # ---- T1 Alg-2 mid: negatives 1440 s = 0.4 h, RM 2.0 h, GRPO 16 h -> 18.4 h -> $46.00; C_T = $5.04
        m = res["T1"]["alg2"]["mid"]
        close(m["cost"]["gpu_hours_parts"]["negatives"], 0.4)
        close(m["cost"]["gpu_hours_parts"]["rm_train"], 2.0)
        close(m["cost"]["gpu_hours_parts"]["grpo"], 16.0)  # includes the row whose step is only in the note
        close(m["cost"]["gpu_hours"], 18.4)
        close(m["cost"]["C_S"], 46.0)
        close(m["cost"]["C_flash"], 51.04)
        assert m["reported_step"] == 50 and m["S"] == 100  # val tie 50 vs 75 -> earliest; 75 has no test eval anyway
        close(m["task_acc"], 45.0)
        close(m["task_acc_final"], 38.0)
        close(m["zero_var"], 30.0)  # mean over steps 1, 25, 50, 75, 100
        close(m["mean_steps"], 7.5)
        assert t1_cell(md, "Alg-2", "Mid", 11) == "45.0 (38.0)"
        assert t1_cell(md, "Alg-2", "Mid", 2) == "M=560, S=100 (peak-val @ 50)"
        assert t1_cell(md, "Alg-2", "Mid", 12) == "60.0" and t1_cell(md, "Alg-2", "Mid", 14) == "7.50"
        assert t1_cell(md, "Alg-2", "Mid", 6) == "4,000"  # same teacher queries as Alg-1 mid

        # ---- T1 Alg-2 high: M=2000 -> negatives 12240 s = 3.4 h (index 2100 excluded), RM 5 h, GRPO 20 h
        h = res["T1"]["alg2"]["high"]
        close(h["cost"]["gpu_hours"], 28.4)
        close(h["cost"]["C_flash"], 20.16 + 71.0)
        assert h["reported_step"] == 100 and h["task_acc_final"] is None
        assert t1_cell(md, "Alg-2", "High", 11) == "55.0"
        close(h["zero_var"], 10.0)

        # ---- T1 Alg-2 low: run and RM missing -> empty cells, teacher columns still known, listed as missing
        lo = res["T1"]["alg2"]["low"]
        assert lo["task_acc"] is None and lo["cost"]["C_S"] is None and lo["cost"]["C_flash"] is None
        assert t1_cell(md, "Alg-2", "Low", 11) == "" and t1_cell(md, "Alg-2", "Low", 8) == ""
        assert t1_cell(md, "Alg-2", "Low", 10) == "" and t1_cell(md, "Alg-2", "Low", 7) == "1.26"
        miss = "\n".join(res["missing_inputs"])
        assert "runs/alg2_low/train_log.jsonl" in miss and "runs/rm_M140/rm_summary.json" in miss
        assert "run=rm_M140" in miss

        # ---- T1 Alg-3: judge increments summed up to S; flash C_T 0.795 per 3200 requests
        t3 = res["T1"]["alg3"]
        close(t3["low"]["cost"]["C_T_flash"], 0.795)
        close(t3["low"]["cost"]["C_flash"], 0.795 + 12.5)
        assert t3["low"]["cost"]["requests"] == 3200 and t3["low"]["reported_step"] == 25
        close(t3["mid"]["cost"]["C_flash"], 1.59 + 25.0)
        close(t3["mid"]["task_acc"], 48.0)
        assert t3["mid"]["task_acc_final"] is None
        close(t3["high"]["cost"]["C_T_flash"], 3.18)
        close(t3["high"]["cost"]["C_T_frontier"], 48.0)
        close(t3["high"]["cost"]["gpu_hours"], 20.0)
        close(t3["high"]["cost"]["C_flash"], 53.18)
        assert t3["high"]["cost"]["requests"] == 12800
        assert t3["high"]["reported_step"] == 50 and t3["high"]["S"] == 100
        close(t3["high"]["task_acc_final"], 44.0)
        close(t3["high"]["zero_var"], 10.0)
        assert t1_cell(md, "Alg-3", "High", 11) == "48.0 (44.0)"
        assert t1_cell(md, "Alg-3", "High", 2) == "S=100 (peak-val @ 50)"
        assert t1_cell(md, "Alg-3", "High", 3) == "8.000" and t1_cell(md, "Alg-3", "High", 5) == "2.000"
        assert t1_cell(md, "Alg-3", "Low", 7) == "0.7950"

        # ---- T2-A: bar = 0.7 * 60 = 42; Alg-1 tops out at 40 -> not reached, multipliers n/a
        a = res["T2A"]
        close(a["bar"], 42.0)
        assert a["best_task_acc"] == {"alg1": 40.0, "alg2": 55.0, "alg3": 48.0}
        assert a["at_bar"]["alg1"]["reached"] is False
        close(a["at_bar"]["alg2"]["cost_flash"], 31.04)  # mid, S=50: 5.04 + (0.4 + 2 + 8) * 2.5
        assert a["at_bar"]["alg2"]["point_flash"] == "mid (M=560, S=50)"
        close(a["at_bar"]["alg2"]["cost_frontier"], 96.0 + 26.0)
        close(a["at_bar"]["alg3"]["cost_flash"], 26.59)
        assert a["at_bar"]["alg2"]["mult_flash"] is None and a["at_bar"]["alg3"]["exposure"] is None
        assert cell(md, "**Part A", "**`Alg-1`", 2) == "not reached"
        assert cell(md, "**Part A", "**`Alg-1`", 3) == "n/a"
        assert cell(md, "**Part A", "**`Alg-2`", 2) == "31.04 (mid (M=560, S=50))"
        assert cell(md, "**Part A", "**`Alg-2`", 3) == "`n/a / n/a`"
        assert cell(md, "**Part A", "**`Alg-2`", 5) == "F3"
        # second row set at the best level all three reached: min(40, 55, 48) = 40
        close(a["common_level"], 40.0)
        c = a["at_common_level"]
        close(c["alg1"]["cost_flash"], 35.16)
        close(c["alg1"]["cost_frontier"], 384.0 + 15.0)
        close(c["alg2"]["mult_flash"], 31.04 / 35.16)
        close(c["alg2"]["mult_frontier"], 122.0 / 399.0)
        close(c["alg2"]["exposure"], 4000 / 16000)
        close(c["alg3"]["mult_flash"], 26.59 / 35.16)
        close(c["alg3"]["mult_frontier"], 49.0 / 399.0)
        close(c["alg3"]["exposure"], 6400 / 16000)
        assert "Same comparison at 40.0% Task Acc" in md
        assert cell(md, "Same comparison at", "**`Alg-2`", 3) == "`0.88× / 0.31×`"
        assert cell(md, "Same comparison at", "**`Alg-3`", 4) == "`0.40×`"
        assert cell(md, "Same comparison at", "**`Alg-1`", 3) == "`1.0× / 1.0×`"

        # ---- T2-B: both bucket shapes are read; High tier's reported checkpoint
        assert cell(md, "**Part B", "**Teacher", 1) == "70.0" and cell(md, "**Part B", "**Teacher", 4) == "65.0"
        assert cell(md, "**Part B", "**Teacher", 7) == "40.0"
        assert [cell(md, "**Part B", "**`Alg-1`", i) for i in (1, 2, 3, 4)] == ["41.0", "42.0", "43.0", "44.0"]
        assert [cell(md, "**Part B", "**`Alg-2`", i) for i in (1, 2, 3, 4)] == ["51.0", "52.0", "53.0", "54.0"]
        assert [cell(md, "**Part B", "**`Alg-3`", i) for i in (1, 5, 6, 7)] == ["61.0", "71.0", "72.0", "73.0"]
        assert res["T2B"]["reported_step"] == {"alg2": 100, "alg3": 50}
        assert any("M=2000" in n for n in res["notes"])  # fewer verified traces than the plan's 2240
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_alg1_reaches_and_alg3_fallback(base):
    root = Path(tempfile.mkdtemp(prefix="tables_reach_", dir=base))
    try:
        build_tree(root, alg1_high_acc=50.0, with_alg3_tiers=False)
        tables.main(["--root", str(root), "--quiet"])
        md = (root / "docs/RESULTS.md").read_text()
        res = json.loads((root / "docs/results.json").read_text())
        a = res["T2A"]["at_bar"]
        close(a["alg1"]["cost_flash"], 35.16)
        close(a["alg2"]["mult_flash"], 31.04 / 35.16)
        close(a["alg2"]["mult_frontier"], 122.0 / 399.0)
        close(a["alg3"]["exposure"], 0.4)
        assert "common_level" not in res["T2A"] and "Same comparison at" not in md
        assert cell(md, "**Part A", "**`Alg-1`", 3) == "`1.0× / 1.0×`"
        assert cell(md, "**Part A", "**`Alg-3`", 3) == "`0.76× / 0.12×`"
        # no runs/alg3/tiers.json: the three largest evaluated checkpoints become low/mid/high, and it is said
        assert [res["T1"]["alg3"][t]["S"] for t in ("low", "mid", "high")] == [25, 50, 100]
        assert any("tiers.json absent" in n for n in res["notes"])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_empty_tree(base):
    root = Path(tempfile.mkdtemp(prefix="tables_empty_", dir=base))
    try:
        assert tables.main(["--root", str(root), "--quiet"]) == 0
        md = (root / "docs/RESULTS.md").read_text()
        res = json.loads((root / "docs/results.json").read_text())
        assert res["T0"]["teacher"] is None and res["T2A"]["bar"] is None
        for alg in ("Alg-1", "Alg-2", "Alg-3"):
            for tier in ("Low", "Mid", "High"):
                assert t1_cell(md, alg, tier, 11) == "" and t1_cell(md, alg, tier, 10) == ""
        assert cell(md, "**Part A", "**`Alg-2`", 2) == "" and cell(md, "**Part A", "**`Alg-2`", 3) == ""
        for need in ("runs/t0_teacher/metrics.json", "data/teacher/tiers.json", "runs/ledger.jsonl",
                     "runs/alg1_M140/eval_test.json", "runs/alg3/tiers.json"):
            assert any(need in m for m in res["missing_inputs"]), need
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_partial_ledger(base):
    """A checkpoint evaluated before any ledger row exists has unknown cost, not zero cost."""
    root = Path(tempfile.mkdtemp(prefix="tables_partial_", dir=base))
    try:
        build_tree(root)
        rows = [json.loads(l) for l in (root / "runs/ledger.jsonl").read_text().splitlines()]
        rows = [r for r in rows if not (r["run"] == "alg3" and r.get("step") == 25)]
        wl(root, "runs/ledger.jsonl", rows)
        tables.main(["--root", str(root), "--quiet"])
        res = json.loads((root / "docs/results.json").read_text())
        low = res["T1"]["alg3"]["low"]
        assert low["cost"]["C_flash"] is None and low["cost"]["gpu_hours"] is None and low["cost"]["requests"] is None
        close(low["task_acc"], 30.0)
        assert any("at or before step 25" in m for m in res["missing_inputs"])
        close(res["T1"]["alg3"]["mid"]["cost"]["gpu_hours"], 5.0)  # only the step-50 increment remains
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    base = os.environ.get("DISTILL_TEST_TMP") or None
    if base:
        os.makedirs(base, exist_ok=True)
    for fn in (test_main, test_alg1_reaches_and_alg3_fallback, test_empty_tree, test_partial_ledger):
        fn(base)
        print(f"ok  {fn.__name__}")
    print("all table tests passed")
