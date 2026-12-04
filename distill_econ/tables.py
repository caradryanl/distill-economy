"""Fill PLAN.md tables T0, T1, T2 (A and B) from run artifacts.

    python -m distill_econ.tables [--root <repo or synthetic tree>] [--out docs/RESULTS.md] [--json docs/results.json]

Reads only files under --root (default: the repo), writes <root>/docs/RESULTS.md and
<root>/docs/results.json, and prints the Markdown. Standard library only.

Rules (also printed as footnotes in the output):
  * A missing artifact gives an empty cell and a line under "Missing inputs". Nothing is estimated.
  * Alg-1 tier X: teacher cost from data/teacher/tiers.json, C_S from ledger rows
    run=alg1_M<M>, kind=gpu, phase=train.
  * Alg-2 tier X: teacher cost = the Alg-1 tier with the same M (zero extra calls);
    C_S = negatives share (gpu_s of rows with trace_index < M) + RM training + GRPO.
  * Alg-3: one run; tier = checkpoint step from runs/alg3/tiers.json. Teacher cost = judge
    ledger rows with step <= S; C_S = GRPO ledger rows with step <= S.
  * Alg-2/3 Task Acc = test score of the peak-validation checkpoint among the tier's
    checkpoints (ties: earliest step), final-step score in parentheses when that is a
    different checkpoint. Cost columns always run to the tier's final step.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

try:
    from .ledger import gpu_cost, teacher_cost
except ImportError:  # run as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from distill_econ.ledger import gpu_cost, teacher_cost

TIER_M = {"low": 140, "mid": 560, "high": 2240}
TIERS = ["low", "mid", "high"]
CATS = ["base", "miss_func", "miss_param", "long_context"]
HORIZONS = ["short", "mid", "long"]
BAR_FRAC = 0.7
ALGS = [("alg1", "`Alg-1` (Full CoT)"), ("alg2", "`Alg-2` (CoT-Free RM)"), ("alg3", "`Alg-3` (Online Judge)")]


# ---------------------------------------------------------------- loading


class Ctx:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.missing: list[str] = []
        self.notes: list[str] = []
        self._ledger = None

    def rel(self, p: Path) -> str:
        try:
            return str(Path(p).relative_to(self.root))
        except ValueError:
            return str(p)

    def miss(self, what: str) -> None:
        if what not in self.missing:
            self.missing.append(what)

    def note(self, what: str) -> None:
        if what not in self.notes:
            self.notes.append(what)

    def json(self, relpath: str, required: bool = True):
        p = self.root / relpath
        if not p.exists():
            if required:
                self.miss(relpath)
            return None
        try:
            return json.loads(p.read_text())
        except Exception as e:
            self.miss(f"{relpath} (unreadable: {type(e).__name__})")
            return None

    def jsonl(self, relpath: str, required: bool = True):
        p = self.root / relpath
        if not p.exists():
            if required:
                self.miss(relpath)
            return None
        rows = []
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                self.note(f"{relpath}: skipped an unparseable line")
        return rows

    def ledger(self) -> list[dict]:
        if self._ledger is None:
            self._ledger = self.jsonl("runs/ledger.jsonl") or []
        return self._ledger


def _row_step(row: dict):
    """Checkpoint step of a GRPO/judge ledger row (field `step`, else parsed from the note)."""
    if isinstance(row.get("step"), (int, float)):
        return int(row["step"])
    m = re.search(r"steps up to (\d+)", str(row.get("note", "")))
    return int(m.group(1)) if m else None


def ledger_sum(ctx: Ctx, run: str, kind: str, phase: str, upto_step: int | None = None) -> dict | None:
    """Sum of matching ledger rows; None when there is no matching row at all."""
    rows = [r for r in ctx.ledger() if r.get("run") == run and r.get("kind") == kind and r.get("phase") == phase]
    if not rows:
        ctx.miss(f"runs/ledger.jsonl: no row with run={run} kind={kind} phase={phase}")
        return None
    tot = {"fresh_in": 0, "cached_in": 0, "out": 0, "requests": 0, "gpu_hours": 0.0, "n_rows": 0}
    exact = False
    for r in rows:
        if upto_step is not None:
            s = _row_step(r)
            if s is None:
                ctx.note(f"ledger row run={run} phase={phase} has no step; counted in every checkpoint's cost")
            elif s > upto_step:
                continue
            exact = exact or s == upto_step
        for k in ("fresh_in", "cached_in", "out", "requests", "gpu_hours"):
            tot[k] += r.get(k) or 0
        tot["n_rows"] += 1
    if upto_step is not None:
        if tot["n_rows"] == 0:  # nothing recorded up to that step: unknown, not zero
            ctx.miss(f"runs/ledger.jsonl: no row with run={run} phase={phase} at or before step {upto_step}")
            return None
        if not exact:
            ctx.note(f"ledger has no run={run} phase={phase} row at step {upto_step}; its cost counts rows up to "
                     f"the last earlier checkpoint and is a lower bound")
    elif tot["n_rows"] > 1 and phase != "judge":
        ctx.note(f"ledger: {tot['n_rows']} rows for run={run} phase={phase} were summed (re-runs add up)")
    return tot


def acc_of(d, key):
    """by_category / by_horizon entries are either a number (student.rollout_metrics) or
    {"n", "task_acc"} (bfcl_env.summarize)."""
    if not isinstance(d, dict):
        return None
    v = d.get(key)
    if isinstance(v, dict):
        v = v.get("task_acc")
    return v if isinstance(v, (int, float)) else None


def eval_steps(ctx: Ctx, run: str) -> dict[int, dict]:
    """{step: metrics} for every runs/<run>/eval_test_step<N>.json."""
    out = {}
    for p in glob.glob(str(ctx.root / "runs" / run / "eval_test_step*.json")):
        m = re.fullmatch(r"eval_test_step(\d+)\.json", Path(p).name)
        if not m:
            continue
        d = ctx.json(ctx.rel(Path(p)))
        if d is not None:
            out[int(m.group(1))] = d
    return out


def train_log(ctx: Ctx, run: str) -> list[dict]:
    rows = ctx.jsonl(f"runs/{run}/train_log.jsonl") or []
    by_step = {}
    for r in rows:  # a resumed run may repeat steps: keep the last row for each
        if isinstance(r.get("step"), int):
            by_step[r["step"]] = r
    return [by_step[s] for s in sorted(by_step)]


def trigger_of(ctx: Ctx, runs: list[str]) -> str:
    seen = []
    for run in runs:
        p = ctx.root / "runs" / run / "trigger.txt"
        if p.exists():
            t = " ".join(p.read_text().split())
            if t and t not in seen:
                seen.append(t)
    return "; ".join(seen)


# ---------------------------------------------------------------- costs


def money(tok: dict | None, gpu_hours: float | None) -> dict:
    """Cost record from teacher tokens and student GPU-hours; a None part makes the totals None."""
    out = {"fresh_in": None, "cached_in": None, "out": None, "requests": None,
           "C_T_flash": None, "C_T_frontier": None, "gpu_hours": gpu_hours, "C_S": None,
           "C_flash": None, "C_frontier": None}
    if tok is not None:
        out.update(fresh_in=tok["fresh_in"], cached_in=tok["cached_in"], out=tok["out"], requests=tok["requests"])
        out["C_T_flash"] = teacher_cost(tok["fresh_in"], tok["cached_in"], tok["out"], "flash")
        out["C_T_frontier"] = teacher_cost(tok["fresh_in"], tok["cached_in"], tok["out"], "frontier")
    if gpu_hours is not None:
        out["C_S"] = gpu_cost(gpu_hours)
    if out["C_T_flash"] is not None and out["C_S"] is not None:
        out["C_flash"] = out["C_T_flash"] + out["C_S"]
        out["C_frontier"] = out["C_T_frontier"] + out["C_S"]
    return out


def tier_tokens(ctx: Ctx, tiers_json, tier: str) -> dict | None:
    if tiers_json is None:
        return None
    tiers = tiers_json.get("tiers", tiers_json)  # build_traces.py nests them under "tiers"
    t = tiers.get(tier) if isinstance(tiers, dict) else None
    if not isinstance(t, dict):
        ctx.miss(f"data/teacher/tiers.json: tier '{tier}'")
        return None
    need = ("fresh_in", "cached_in", "out", "requests")
    if any(k not in t for k in need):
        ctx.miss(f"data/teacher/tiers.json: tier '{tier}' lacks one of {need}")
        return None
    tok = {k: t[k] for k in need}
    tok["M"] = t.get("M")
    tok["attempts"] = t.get("attempts")
    stored = t.get("C_T_flash")
    calc = teacher_cost(tok["fresh_in"], tok["cached_in"], tok["out"], "flash")
    if isinstance(stored, (int, float)) and abs(stored - calc) > 1e-3 + 1e-3 * abs(calc):
        ctx.note(f"tiers.json {tier}: stored C_T_flash {stored} != recomputed {calc:.4f}; the recomputed value is used")
    if t.get("requested_M") and t.get("M") != t.get("requested_M"):
        ctx.note(f"tier {tier}: only M={t.get('M')} verified traces exist (plan asked for {t.get('requested_M')})")
    return tok


def negatives_gpu_hours(ctx: Ctx, m_actual: int) -> float | None:
    files = sorted(glob.glob(str(ctx.root / "data/alg2/negatives.shard*.jsonl")))
    if not files:
        ctx.miss("data/alg2/negatives.shard*.jsonl")
        return None
    per_trace = {}
    for p in files:  # later files win, as in rm.load_negatives
        for r in ctx.jsonl(ctx.rel(Path(p))) or []:
            if isinstance(r.get("trace_index"), int):
                per_trace[r["trace_index"]] = r.get("gpu_s") or 0.0
    return sum(v for k, v in per_trace.items() if k < m_actual) / 3600.0


# ---------------------------------------------------------------- per-algorithm assembly


def pick_checkpoint(ctx: Ctx, run: str, log: list[dict], evals: dict[int, dict], final_step: int | None, label: str):
    """Peak-validation checkpoint among steps <= final_step that have val_acc and a test eval."""
    if final_step is None:
        return None
    val = {r["step"]: r["val_acc"] for r in log if isinstance(r.get("val_acc"), (int, float))}
    cand = sorted(s for s in evals if s <= final_step and s in val)
    final_eval = evals.get(final_step)
    if final_eval is None:
        ctx.miss(f"runs/{run}/eval_test_step{final_step}.json")
    if not cand:
        if final_eval is not None:
            ctx.note(f"{label}: no checkpoint has both val_acc and a test eval; the final step {final_step} is reported unselected")
            return {"step": final_step, "eval": final_eval, "val_acc": val.get(final_step), "final_step": final_step,
                    "final_eval": final_eval, "selected_by_val": False}
        return None
    best = max(cand, key=lambda s: (val[s], -s))
    return {"step": best, "eval": evals[best], "val_acc": val[best], "final_step": final_step,
            "final_eval": final_eval, "selected_by_val": True}


def zero_var_mean(log: list[dict], final_step: int | None):
    v = [r["zero_var_pct"] for r in log
         if isinstance(r.get("zero_var_pct"), (int, float)) and (final_step is None or r["step"] <= final_step)]
    return sum(v) / len(v) if v else None


def build_alg1(ctx: Ctx, tiers_json) -> tuple[dict, list[dict]]:
    rows, points = {}, []
    for tier in TIERS:
        m = TIER_M[tier]
        run = f"alg1_M{m}"
        tok = tier_tokens(ctx, tiers_json, tier)
        gpu = ledger_sum(ctx, run, "gpu", "train")
        cost = money(tok, gpu["gpu_hours"] if gpu else None)
        ev = ctx.json(f"runs/{run}/eval_test.json")
        m_act = tok["M"] if tok and tok.get("M") is not None else None
        row = {"tier": tier, "run": run, "scale": f"M={m_act if m_act is not None else m}", "M": m_act, "cost": cost,
               "task_acc": ev.get("task_acc") if ev else None, "task_acc_final": None,
               "turn_acc": ev.get("turn_acc") if ev else None, "zero_var": None,
               "mean_steps": ev.get("mean_steps") if ev else None, "eval": ev}
        rows[tier] = row
        if ev and ev.get("task_acc") is not None:
            points.append({"label": f"{tier} (M={m_act if m_act is not None else m})", "acc": ev["task_acc"], "cost": cost})
    return rows, points


def build_alg2(ctx: Ctx, tiers_json) -> tuple[dict, list[dict]]:
    rows, points = {}, []
    for tier in TIERS:
        m = TIER_M[tier]
        run, rm_run = f"alg2_{tier}", f"rm_M{m}"
        tok = tier_tokens(ctx, tiers_json, tier)
        m_act = tok["M"] if tok and tok.get("M") is not None else m
        rm_sum = ctx.json(f"runs/{rm_run}/rm_summary.json")
        if rm_sum and tok and rm_sum.get("M") not in (None, m, m_act):
            ctx.note(f"{rm_run}/rm_summary.json says M={rm_sum.get('M')}, tier {tier} expects {m_act}")
        log = train_log(ctx, run)
        evals = eval_steps(ctx, run)
        final_step = log[-1]["step"] if log else (max(evals) if evals else None)
        cfg = ctx.json(f"runs/{run}/config.json", required=False)
        if cfg and log and isinstance(cfg.get("steps"), int) and log[-1]["step"] < cfg["steps"]:
            ctx.note(f"{run}: train_log stops at step {log[-1]['step']} of {cfg['steps']} (run incomplete or still going)")

        neg_h = negatives_gpu_hours(ctx, m_act)
        rm_led = ledger_sum(ctx, rm_run, "gpu", "rm_train")

        def cs_upto(step, _run=run, _neg=neg_h, _rm=rm_led):
            g = ledger_sum(ctx, _run, "gpu", "grpo", upto_step=step) if step is not None else None
            if _neg is None or _rm is None or g is None:
                return None, {"negatives": _neg, "rm_train": _rm["gpu_hours"] if _rm else None,
                              "grpo": g["gpu_hours"] if g else None}
            return _neg + _rm["gpu_hours"] + g["gpu_hours"], {"negatives": _neg, "rm_train": _rm["gpu_hours"],
                                                              "grpo": g["gpu_hours"]}

        gpu_h, parts = cs_upto(final_step)
        cost = money(tok, gpu_h)
        cost["gpu_hours_parts"] = parts
        pick = pick_checkpoint(ctx, run, log, evals, final_step, f"Alg-2 {tier}")
        rows[tier] = _rl_row(tier, run, f"M={m_act}", final_step, cost, pick, zero_var_mean(log, final_step))
        rows[tier]["M"] = m_act
        rows[tier]["rm_val_pair_acc"] = rm_sum.get("val_pair_acc") if rm_sum else None
        for s in sorted(evals):
            if evals[s].get("task_acc") is None:
                continue
            h, _ = cs_upto(s)
            points.append({"label": f"{tier} (M={m_act}, S={s})", "acc": evals[s]["task_acc"], "cost": money(tok, h)})
    return rows, points


def build_alg3(ctx: Ctx) -> tuple[dict, list[dict]]:
    run = "alg3"
    log = train_log(ctx, run)
    evals = eval_steps(ctx, run)
    tj = ctx.json(f"runs/{run}/tiers.json", required=False)
    if isinstance(tj, dict) and any(t in tj for t in TIERS):
        tier_step = {t: (int(tj[t]) if tj.get(t) is not None else None) for t in TIERS}
    else:
        top = sorted(evals)[-3:]
        tier_step = {t: None for t in TIERS}
        for t, s in zip(reversed(TIERS), reversed(top)):  # largest -> high
            tier_step[t] = s
        if evals:
            ctx.note("runs/alg3/tiers.json absent: Alg-3 tiers are the largest evaluated checkpoint steps "
                     + ", ".join(f"{t}={tier_step[t]}" for t in TIERS if tier_step[t] is not None))
        else:
            ctx.miss("runs/alg3/tiers.json")

    def cost_upto(step):
        if step is None:
            return money(None, None)
        tok = ledger_sum(ctx, run, "teacher", "judge", upto_step=step)
        g = ledger_sum(ctx, run, "gpu", "grpo", upto_step=step)
        return money(tok, g["gpu_hours"] if g else None)

    rows, points = {}, []
    for tier in TIERS:
        s = tier_step[tier]
        if s is None:
            ctx.miss(f"Alg-3 tier '{tier}': no checkpoint step")
        pick = pick_checkpoint(ctx, run, log, evals, s, f"Alg-3 {tier}")
        rows[tier] = _rl_row(tier, run, "", s, cost_upto(s), pick, zero_var_mean(log, s) if s is not None else None)
    for s in sorted(evals):
        if evals[s].get("task_acc") is not None:
            points.append({"label": f"S={s}", "acc": evals[s]["task_acc"], "cost": cost_upto(s)})
    return rows, points


def _rl_row(tier, run, m_part, final_step, cost, pick, zero_var) -> dict:
    scale = ", ".join(x for x in (m_part, f"S={final_step}" if final_step is not None else "") if x)
    row = {"tier": tier, "run": run, "scale": scale, "S": final_step, "cost": cost, "task_acc": None,
           "task_acc_final": None, "turn_acc": None, "zero_var": zero_var, "mean_steps": None, "eval": None,
           "reported_step": None, "val_acc": None, "selected_by_val": None}
    if pick:
        ev = pick["eval"]
        row.update(task_acc=ev.get("task_acc"), turn_acc=ev.get("turn_acc"), mean_steps=ev.get("mean_steps"), eval=ev,
                   reported_step=pick["step"], val_acc=pick["val_acc"], selected_by_val=pick["selected_by_val"])
        if pick["step"] != pick["final_step"]:
            row["scale"] += f" (peak-val @ {pick['step']})"
            if pick["final_eval"] is not None:
                row["task_acc_final"] = pick["final_eval"].get("task_acc")
    return row


# ---------------------------------------------------------------- T2-A


def cheapest(points: list[dict], bar: float, price: str):
    ok = [p for p in points if p["acc"] is not None and p["acc"] >= bar and p["cost"].get(f"C_{price}") is not None]
    return min(ok, key=lambda p: p["cost"][f"C_{price}"]) if ok else None


def reach_block(points_by_alg: dict, bar: float | None) -> dict:
    """Per algorithm: cheapest point reaching `bar` under each price set, multipliers vs Alg-1."""
    out = {}
    if bar is None:
        return {a: {"reached": None} for a in points_by_alg}
    for alg, pts in points_by_alg.items():
        f, fr = cheapest(pts, bar, "flash"), cheapest(pts, bar, "frontier")
        uncosted = any(p["acc"] is not None and p["acc"] >= bar and p["cost"].get("C_flash") is None for p in pts)
        out[alg] = {
            "reached": f is not None, "reached_but_cost_unknown": f is None and uncosted,
            "point_flash": f["label"] if f else None, "cost_flash": f["cost"]["C_flash"] if f else None,
            "point_frontier": fr["label"] if fr else None, "cost_frontier": fr["cost"]["C_frontier"] if fr else None,
            "requests": f["cost"]["requests"] if f else None, "acc_at_point": f["acc"] if f else None,
        }
    base = out.get("alg1", {})
    for alg, d in out.items():
        d["mult_flash"] = _ratio(d.get("cost_flash"), base.get("cost_flash"))
        d["mult_frontier"] = _ratio(d.get("cost_frontier"), base.get("cost_frontier"))
        d["exposure"] = _ratio(d.get("requests"), base.get("requests"))
    return out


def _ratio(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


# ---------------------------------------------------------------- formatting


def f_acc(x):
    return "" if x is None else f"{x:.1f}"


def f_tok(x):
    return "" if x is None else f"{x / 1e6:.3f}"


def f_usd(x):
    if x is None:
        return ""
    return f"{x:.4f}" if abs(x) < 1 else f"{x:.2f}"


def f_h(x):
    return "" if x is None else f"{x:.2f}"


def f_int(x):
    return "" if x is None else f"{int(x):,}"


def f_mult(x):
    return "n/a" if x is None else f"{x:.2f}×"


def f_num(x, nd=2):
    return "" if x is None else f"{x:.{nd}f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ---------------------------------------------------------------- main build


def build(root: Path) -> tuple[str, dict]:
    ctx = Ctx(root)
    res: dict = {"root": str(root)}

    # ---- T0
    teacher = ctx.json("runs/t0_teacher/metrics.json")
    student = ctx.json("runs/t0_student/eval_test.json")
    t_speed = (teacher or {}).get("speed") or {}
    res["T0"] = {
        "teacher": None if teacher is None else {
            "task_acc": teacher.get("task_acc"), "turn_acc": teacher.get("turn_acc"),
            "valid_json_rate": teacher.get("valid_json_rate"), "tool_call_step_rate": teacher.get("tool_call_step_rate"),
            "mean_steps": teacher.get("mean_steps"), "n_episodes": teacher.get("n_episodes"),
            "n_expected": teacher.get("n_expected"),
            "tok_per_s_per_request": t_speed.get("tok_per_s_per_request_sum"),
            "tok_per_s_overall": t_speed.get("tok_per_s_overall_this_run"), "concurrency": teacher.get("concurrency")},
        "student": None if student is None else {
            "task_acc": student.get("task_acc"), "turn_acc": student.get("turn_acc"),
            "valid_json_rate": student.get("valid_json_rate"), "tool_call_step_rate": student.get("tool_call_step_rate"),
            "mean_steps": student.get("mean_steps"), "pass_at_k": student.get("pass_at_k"), "k": student.get("k"),
            "samples": student.get("samples"), "n_episodes": student.get("n_episodes"),
            "tok_per_s_per_request": student.get("avg_tok_per_s_per_request"),
            "tok_per_s_overall": student.get("throughput_tok_per_s")},
    }
    if teacher and teacher.get("n_expected") and teacher.get("n_episodes") != teacher.get("n_expected"):
        ctx.note(f"teacher T0 covers {teacher.get('n_episodes')} of {teacher.get('n_expected')} test tasks")
    if student is not None and student.get("pass_at_k") is None:
        ctx.miss("runs/t0_student/eval_test.json: pass_at_k (run evaluate.py with --samples 8)")
    if student is not None and student.get("k") not in (None, 8):
        ctx.note(f"raw-student pass@k was computed with k={student.get('k')}, not 8")
    T, S = res["T0"]["teacher"] or {}, res["T0"]["student"] or {}
    t0 = table(
        ["Model", "Serving / Precision", "BFCL-MT Test (240) Task Acc (%)", "Turn Acc (%)", "Valid JSON Rate (%)",
         "`pass@8` (%)", "Mean Turns ($H$)", "Avg Tok/s"],
        [["**Teacher (`Qwen3.8-Flash-Next-FP8`)**", "vLLM TP=4 FP8", f_acc(T.get("task_acc")), f_acc(T.get("turn_acc")),
          f_acc(T.get("valid_json_rate")), "—", f_num(T.get("mean_steps")), f_num(T.get("tok_per_s_per_request"), 1)],
         ["**Raw Student (`Qwen3-4B-Base`)**", "vLLM TP=1 BF16", f_acc(S.get("task_acc")), f_acc(S.get("turn_acc")),
          f_acc(S.get("valid_json_rate")), f_acc(S.get("pass_at_k")), f_num(S.get("mean_steps")),
          f_num(S.get("tok_per_s_per_request"), 1)]],
    )

    # ---- T1
    tiers_json = ctx.json("data/teacher/tiers.json")
    a1, p1 = build_alg1(ctx, tiers_json)
    a2, p2 = build_alg2(ctx, tiers_json)
    a3, p3 = build_alg3(ctx)
    rows_by_alg = {"alg1": a1, "alg2": a2, "alg3": a3}
    points_by_alg = {"alg1": p1, "alg2": p2, "alg3": p3}
    t1_rows = []
    for alg, name in ALGS:
        for tier in TIERS:
            r = rows_by_alg[alg][tier]
            c = r["cost"]
            acc = f_acc(r["task_acc"])
            if alg != "alg1" and r.get("task_acc_final") is not None:
                acc += f" ({f_acc(r['task_acc_final'])})"
            scale = r["scale"] or ""
            t1_rows.append([
                f"**{name}**", tier.capitalize(), scale,
                f_tok(c["fresh_in"]), f_tok(c["cached_in"]), f_tok(c["out"]), f_int(c["requests"]),
                f_usd(c["C_T_flash"]), f_h(c["gpu_hours"]), f_usd(c["C_S"]), f_usd(c["C_flash"]),
                acc, f_acc(r["turn_acc"]), "—" if alg == "alg1" else f_acc(r["zero_var"]), f_num(r["mean_steps"]),
            ])
    t1 = table(
        ["Algorithm", "Budget Tier", "Scale ($M$ or Steps $S$)", "Teacher Fresh In (M)", "Teacher Cached In (M)",
         "Teacher Out+Hid (M)", "API Queries ($Q$)", "$C_T$ ($)", "Student GPU-hrs", "$C_S$ ($)", "Total $C$ ($)",
         "Task Acc (%)", "Turn Acc (%)", "Zero-Var (%)", "Mean Turns"], t1_rows)
    res["T1"] = {alg: {tier: {k: v for k, v in rows_by_alg[alg][tier].items() if k != "eval"} for tier in TIERS}
                 for alg, _ in ALGS}

    # ---- T2-A
    teacher_acc = T.get("task_acc")
    bar = BAR_FRAC * teacher_acc if teacher_acc is not None else None
    main = reach_block(points_by_alg, bar)
    for alg, name in ALGS:
        if main[alg].get("reached_but_cost_unknown"):
            ctx.miss(f"{name}: a checkpoint meets the 70% bar but its cost inputs are missing, so no cost is shown")
    best = {alg: max((r["task_acc"] for r in rows_by_alg[alg].values() if r["task_acc"] is not None), default=None)
            for alg, _ in ALGS}
    triggers = {
        "alg1": trigger_of(ctx, [f"alg1_M{TIER_M[t]}" for t in TIERS]),
        "alg2": trigger_of(ctx, [f"alg2_{t}" for t in TIERS] + [f"rm_M{TIER_M[t]}" for t in TIERS]),
        "alg3": trigger_of(ctx, ["alg3"]),
    }

    def t2a_rows(block, show_best=True):
        rows = []
        for alg, name in ALGS:
            d = block[alg]
            if d.get("reached") is None:
                cost_cell = ""
            elif d["reached"]:
                cost_cell = f"{f_usd(d['cost_flash'])} ({d['point_flash']})"
            elif d.get("reached_but_cost_unknown"):
                cost_cell = ""
            else:
                cost_cell = "not reached"
            if alg == "alg1":
                mult = "`1.0× / 1.0×`" if d.get("reached") else "n/a"
                expo = "`1.0×`" if d.get("reached") else "n/a"
            else:
                mult = f"`{f_mult(d.get('mult_flash'))} / {f_mult(d.get('mult_frontier'))}`"
                expo = f"`{f_mult(d.get('exposure'))}`"
            if d.get("reached") is None:
                mult, expo = "", ""
            rows.append([f"**{name}**", f_acc(best[alg]) if show_best else "", cost_cell, mult, expo,
                         triggers[alg] if show_best else ""])
        return rows

    hdr = ["Algorithm", "Best Task Acc (%)", "Cost to Reach 70% Teacher ($)", "$\\mathcal{M}_m$ [Qwen3.8 / Frontier 5:1]",
           "API Exposure Ratio $Q_m / Q_{\\text{Alg-1}}$", "Observed Failure Trigger (F1–F5 or None)"]
    t2a = table(hdr, t2a_rows(main))
    res["T2A"] = {"teacher_task_acc": teacher_acc, "bar": bar, "best_task_acc": best, "at_bar": main,
                  "triggers": triggers, "points": {
                      alg: [{"label": p["label"], "acc": p["acc"], "C_flash": p["cost"].get("C_flash"),
                             "C_frontier": p["cost"].get("C_frontier"), "requests": p["cost"].get("requests"),
                             "gpu_hours": p["cost"].get("gpu_hours")} for p in pts]
                      for alg, pts in points_by_alg.items()}}
    t2a_extra = ""
    have = {alg: [p["acc"] for p in pts if p["acc"] is not None and p["cost"].get("C_flash") is not None]
            for alg, pts in points_by_alg.items()}
    with_pts = [alg for alg, _ in ALGS if have[alg]]
    not_all = bar is not None and any(not main[alg].get("reached") for alg in with_pts)
    if bar is None:
        t2a_note = "The 70% bar needs the teacher's test accuracy (runs/t0_teacher/metrics.json)."
    else:
        t2a_note = f"Bar = 0.7 × teacher Task Acc {teacher_acc:.1f}% = {bar:.1f}%."
    if not_all and with_pts:
        level = min(max(have[alg]) for alg in with_pts)
        common = reach_block({alg: points_by_alg[alg] for alg in with_pts}, level)
        for alg, _ in ALGS:
            common.setdefault(alg, {"reached": None})
        who = "all three algorithms" if len(with_pts) == 3 else "the algorithms with results (" + ", ".join(
            n for a, n in ALGS if a in with_pts) + ")"
        flag = " This level is 0%, so the comparison says nothing about quality." if level <= 0 else ""
        hdr2 = list(hdr)
        hdr2[2] = f"Cost to Reach {level:.1f}% Task Acc ($)"
        hdr2[1] = ""
        t2a_extra = (f"\n\nNot every algorithm reached the 70% bar. Same comparison at {level:.1f}% Task Acc, "
                     f"the highest level reached by {who}.{flag}\n\n" + table(hdr2, t2a_rows(common, show_best=False)))
        res["T2A"]["common_level"] = level
        res["T2A"]["at_common_level"] = common
        res["T2A"]["common_level_algorithms"] = with_pts

    # ---- T2-B
    def b_row(name, ev):
        bc, bh = (ev or {}).get("by_category"), (ev or {}).get("by_horizon")
        return [name] + [f_acc(acc_of(bc, c)) for c in CATS] + [f_acc(acc_of(bh, h)) for h in HORIZONS]

    high_evals = {alg: rows_by_alg[alg]["high"].get("eval") for alg, _ in ALGS}
    t2b = table(
        ["Model / Algorithm", "`Base` (%)", "`Miss Func` (%)", "`Miss Param` (%)", "`Long Ctx` (%)",
         "Short ($H \\le 3$) (%)", "Mid ($H \\in [4,6]$) (%)", "Long ($H \\ge 7$) (%)"],
        [b_row("**Teacher (`Qwen3.8-Flash-Next`)**", teacher)] + [b_row(f"**{name}**", high_evals[alg]) for alg, name in ALGS])
    res["T2B"] = {"teacher": _bd(teacher), **{alg: _bd(high_evals[alg]) for alg, _ in ALGS},
                  "reported_step": {alg: rows_by_alg[alg]["high"].get("reported_step") for alg in ("alg2", "alg3")}}

    res["missing_inputs"] = ctx.missing
    res["notes"] = ctx.notes

    md = [
        "# Results — The Economy of Blackbox Distillation",
        "",
        "Generated by `python -m distill_econ.tables`. Every number is read from run artifacts; "
        "an empty cell means the artifact does not exist yet (see *Missing inputs*). "
        "All numbers are also in `docs/results.json`.",
        "",
        "## Table T0: Baseline Sanity Check",
        "",
        t0,
        "",
        "Task Acc of the raw student is the mean over its sampled rollouts; `pass@8` counts a task as solved if any "
        "of the 8 samples passes. Avg Tok/s is completion tokens divided by request time, summed over requests "
        "(aggregate server throughput is in `results.json`).",
        "",
        "## Table T1: Core 3-Algorithm Comparison (BFCL v4 Multi-Turn, 240 Test Tasks)",
        "",
        t1,
        "",
        "- Prices: teacher $0.16 / $0.47 per 1M input / output tokens, cached input at 0.25×; GPU $2.50 per GPU-hour. "
        "Evaluation GPU time is not part of $C_S$.",
        "- `Alg-1` teacher columns count every teacher attempt made up to the M-th verified trace, failed ones included.",
        "- `Alg-2` uses the same M traces as the `Alg-1` tier (zero extra teacher calls); its GPU-hours are "
        "negative sampling + RM training + GRPO.",
        "- `Alg-3` tiers are checkpoints of one run; its teacher columns are the judge calls up to that step.",
        "- For `Alg-2` / `Alg-3`, Task Acc is the test score of the checkpoint with the best validation accuracy "
        "among the tier's checkpoints (ties go to the earliest); the score at the tier's final step follows in "
        "parentheses when that is a different checkpoint. Cost columns always run to the tier's final step, "
        "because that compute was spent whichever checkpoint is reported. Turn Acc and Mean Turns belong to the "
        "reported checkpoint; Zero-Var is the mean over the tier's GRPO steps.",
        "",
        "## Table T2: Cost Multipliers, Horizon Breakdown (at `High` Budget) & Failure Audit",
        "",
        "**Part A: Empirical Cost Multipliers & Exposure Ratios**",
        "",
        t2a + t2a_extra,
        "",
        f"{t2a_note} Cost to reach a level is the cheapest total cost among that algorithm's evaluated points "
        "(every tier, and for `Alg-2` / `Alg-3` every evaluated checkpoint, costed up to its own step) whose test "
        "Task Acc is at or above the level; the point is named in parentheses. The Frontier multiplier re-prices "
        "the same token counts at $2 / $10 per 1M with GPU cost unchanged, and picks the cheapest point under "
        "those prices. The exposure ratio compares teacher request counts at the Qwen3.8-priced points.",
        "",
        "**Part B: Breakdown by Category & Horizon ($H$) at `High` Budget**",
        "",
        t2b,
        "",
        "Horizon buckets use the ground-truth step count of each task. `Alg-2` / `Alg-3` rows are the reported "
        "(peak-validation) checkpoint of the High tier.",
        "",
        "## Notes",
        "",
    ]
    md += [f"- {n}" for n in ctx.notes] or ["- none"]
    md += ["", "## Missing inputs", ""]
    md += [f"- {m}" for m in ctx.missing] or ["- none"]
    return "\n".join(md) + "\n", res


def _bd(ev) -> dict | None:
    if ev is None:
        return None
    return {"by_category": {c: acc_of(ev.get("by_category"), c) for c in CATS},
            "by_horizon": {h: acc_of(ev.get("by_horizon"), h) for h in HORIZONS}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]), help="tree holding runs/ and data/")
    ap.add_argument("--out", default=None, help="Markdown path (default <root>/docs/RESULTS.md)")
    ap.add_argument("--json", default=None, help="JSON path (default <root>/docs/results.json)")
    ap.add_argument("--quiet", action="store_true", help="do not print the Markdown")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    md, res = build(root)
    out = Path(a.out) if a.out else root / "docs" / "RESULTS.md"
    js = Path(a.json) if a.json else root / "docs" / "results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    js.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    js.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    if not a.quiet:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
