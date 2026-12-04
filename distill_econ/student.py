"""Batched multi-turn student rollouts on BFCL (DECISIONS F2-F5, B8).

One engine, two generation backends:
  HFGenerator    in-process `model.generate` (GRPO rollouts, in-loop validation)
  VLLMGenerator  OpenAI-compatible /v1/completions on a vLLM server (T0 and final evals)

The engine advances all live episodes one model step per round: build each
episode's prompt ids, generate, parse, execute tool calls in the episode's own
environment, append the observation, and move to the next step or user turn.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import render as R
from .bfcl_env import BFCLEnv, Task, evaluate


@dataclass
class RolloutCfg:
    max_new_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0  # 0 = off
    max_steps_per_turn: int = 20  # BFCL's MAXIMUM_STEP_LIMIT
    max_ctx_tokens: int = 30000  # student max positions is 32768
    seed: int | None = None
    # Text placed right after "<|im_start|>assistant\n" as context (not sampled). Empty = the
    # student may think freely; NO_THINK_PREFIX = Qwen3's non-thinking mode (PLAN pivot F1).
    gen_prefix: str = ""


@dataclass
class Episode:
    task: Task
    tag: tuple = ()  # caller's bookkeeping, e.g. (group_index, sample_index)
    segs: list = field(default_factory=list)  # list[R.Seg] with ids
    turns: list = field(default_factory=list)  # record["turns"]
    turn_idx: int = 0
    steps_in_turn: int = 0
    n_steps: int = 0
    done: bool = False
    force_quit: bool = False
    quit_reason: str | None = None
    env: BFCLEnv | None = None
    tool_names: set = field(default_factory=set)
    gen_tokens: int = 0
    prompt_tokens: int = 0
    gen_prefix: str = ""

    def prompt_ids(self) -> list[int]:
        return R.flat_ids(self.segs)

    def calls_per_turn(self) -> list[list[list[dict]]]:
        return [[s["tool_calls"] for s in t["steps"]] for t in self.turns]

    def record(self, source: str, attempt: int = 0, with_eval: bool = True) -> dict:
        rec = {
            "task_id": self.task.id,
            "category": self.task.category,
            "source": source,
            "attempt": attempt,
            "turns": self.turns,
            "force_quit": self.force_quit,
            "quit_reason": self.quit_reason,
            "gen_prefix": self.gen_prefix,
            "n_steps": self.n_steps,
            "gen_tokens": self.gen_tokens,
            "prompt_tokens": self.prompt_tokens,
        }
        if with_eval:
            rec["eval"] = evaluate(self.task, self.calls_per_turn(), self.force_quit)
        return rec


def _tool_name(t: dict) -> str:
    return t["function"]["name"] if "function" in t else t["name"]


def _open_turn(ep: Episode, tok, first: bool) -> None:
    ti = ep.turn_idx
    new_tools = ep.task.tools_added.get(ti, []) if ti > 0 else []
    ep.tool_names.update(_tool_name(t) for t in new_tools)
    user = ep.task.questions[ti]
    text = ((R.render_system(ep.task.tools) if first else "\n") + R.render_user_turn(user, new_tools)
            + R.GEN_PROMPT + ep.gen_prefix)
    seg = R.Seg("ctx", text, ti, ep.n_steps)
    seg.ids = tok.encode(text, add_special_tokens=False)
    ep.segs.append(seg)
    ep.turns.append({"user": user, "new_tools": new_tools, "steps": []})
    ep.steps_in_turn = 0


def start_episode(task: Task, tok, tag: tuple = (), gen_prefix: str = "") -> Episode:
    ep = Episode(task=task, tag=tag, env=BFCLEnv(task), gen_prefix=gen_prefix)
    ep.tool_names = {_tool_name(t) for t in task.tools}
    # Tools released at turn 0 (does not happen in BFCL, but keep it correct).
    ep.tool_names.update(_tool_name(t) for t in task.tools_added.get(0, []))
    _open_turn(ep, tok, first=True)
    return ep


def _advance(ep: Episode, gen_ids: list[int], ended: bool, tok, cfg: RolloutCfg, im_end_id: int) -> None:
    raw = tok.decode(gen_ids, skip_special_tokens=False)
    parsed = R.parse_assistant(raw, ep.tool_names)
    act = R.Seg("act", raw + R.IM_END, ep.turn_idx, ep.n_steps)
    act.ids = list(gen_ids) + [im_end_id]
    # <|im_end|> counts as a sampled token only if the model produced it.
    act.sampled = len(gen_ids) + (1 if ended else 0)
    ep.segs.append(act)
    ep.gen_tokens += len(gen_ids)
    step = {
        "raw": raw,
        "think": parsed["think"],
        "content": parsed["content"],
        "tool_calls": parsed["tool_calls"],
        "n_attempted_calls": parsed["n_attempted_calls"],
        "n_valid_calls": parsed["n_valid_calls"],
        "well_formed": parsed["well_formed"],
        "visible_raw": parsed["visible_raw"],
        "ended": ended,
        "tool_results": [],
    }
    ep.turns[-1]["steps"].append(step)
    ep.n_steps += 1
    if parsed["tool_calls"]:
        results = ep.env.execute(parsed["tool_calls"])
        step["tool_results"] = results
        obs = R.Seg("obs", R.render_obs(results), ep.turn_idx, ep.n_steps - 1)
        obs.ids = tok.encode(obs.text, add_special_tokens=False)
        ep.segs.append(obs)
        ep.steps_in_turn += 1
        if ep.steps_in_turn > cfg.max_steps_per_turn:
            ep.done, ep.force_quit, ep.quit_reason = True, True, "step_limit"
            return
        ctx = R.Seg("ctx", "\n" + R.GEN_PROMPT + ep.gen_prefix, ep.turn_idx, ep.n_steps)
        ctx.ids = tok.encode(ctx.text, add_special_tokens=False)
        ep.segs.append(ctx)
        return
    # No executable call: the user turn is over.
    ep.turn_idx += 1
    if ep.turn_idx >= len(ep.task.questions):
        ep.done = True
        return
    _open_turn(ep, tok, first=False)


def rollout(tasks_and_tags: list[tuple[Task, tuple]], generator, tok, cfg: RolloutCfg) -> list[Episode]:
    """Roll out one episode per (task, tag). Returns episodes in input order."""
    im_end_id = tok.convert_tokens_to_ids(R.IM_END)
    eps = [start_episode(t, tok, tag, cfg.gen_prefix) for t, tag in tasks_and_tags]
    rnd = 0
    while True:
        live = []
        for ep in eps:
            if ep.done:
                continue
            n = sum(len(s.ids) for s in ep.segs)
            if n + cfg.max_new_tokens > cfg.max_ctx_tokens:
                ep.done, ep.force_quit, ep.quit_reason = True, True, "context_limit"
                continue
            live.append(ep)
        if not live:
            break
        t_round = time.time()
        prompts = [ep.prompt_ids() for ep in live]
        for ep, p in zip(live, prompts):
            ep.prompt_tokens += len(p)
        seed = None if cfg.seed is None else cfg.seed * 1000 + rnd
        outs = generator.generate(prompts, cfg.max_new_tokens, cfg.temperature, cfg.top_p, cfg.top_k, seed)
        for ep, (ids, ended) in zip(live, outs):
            _advance(ep, ids, ended, tok, cfg, im_end_id)
        if os.environ.get("DISTILL_ROLLOUT_DEBUG"):
            print(f"[rollout] round {rnd}: live {len(live)}, max prompt {max(map(len, prompts))}, "
                  f"mean new {sum(len(i) for i, _ in outs) / len(outs):.0f}, ended {sum(e for _, e in outs)}, "
                  f"{time.time() - t_round:.1f}s", flush=True)
        rnd += 1
    return eps


# ---------------------------------------------------------------- generators


class HFGenerator:
    """In-process batched sampling. Batches are formed over length-sorted prompts
    under a token budget (rows x (longest prompt + max_new_tokens))."""

    def __init__(self, model, tok, token_budget: int = 260_000, max_rows: int = 64):
        self.model, self.tok = model, tok
        self.token_budget, self.max_rows = token_budget, max_rows
        self.im_end = tok.convert_tokens_to_ids(R.IM_END)
        self.pad = tok.convert_tokens_to_ids(R.EOT)

    def generate(self, prompts, max_new_tokens, temperature, top_p, top_k, seed=None):
        import torch

        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        out = [None] * len(prompts)
        dev = next(self.model.parameters()).device
        if seed is not None:
            torch.manual_seed(seed)
        i = 0
        while i < len(order):
            longest = len(prompts[order[i]]) + max_new_tokens
            rows = max(1, min(self.max_rows, self.token_budget // longest, len(order) - i))
            idx = order[i : i + rows]
            i += rows
            L = len(prompts[idx[0]])
            ids = torch.full((len(idx), L), self.pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                p = prompts[j]
                ids[r, L - len(p) :] = torch.tensor(p)
                att[r, L - len(p) :] = 1
            # The raw base model's own EOS is <|endoftext|>; stop on it too.
            kw = dict(do_sample=temperature > 0, max_new_tokens=max_new_tokens, eos_token_id=[self.im_end, self.pad],
                      pad_token_id=self.pad, use_cache=True)
            if temperature > 0:
                kw.update(temperature=temperature, top_p=top_p, top_k=top_k if top_k > 0 else None)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                gen = self.model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev), **kw)
            new = gen[:, L:].tolist()
            for r, j in enumerate(idx):
                row = new[r]
                stop = next((k for k, t in enumerate(row) if t == self.im_end or t == self.pad), None)
                if stop is None:  # max_new_tokens reached
                    out[j] = (row, False)
                else:  # "ended" only if the model itself produced <|im_end|>
                    out[j] = (row[:stop], row[stop] == self.im_end)
        return out


class VLLMGenerator:
    """Completions API with token-id prompts. Output text keeps special tokens so
    <think>/<tool_call> survive; it is re-encoded to ids for the episode."""

    def __init__(self, base_url: str, model: str, tok, concurrency: int = 64, api_key: str = "EMPTY", timeout: float = 600):
        import httpx

        self.url = base_url.rstrip("/") + "/completions"
        self.model, self.tok, self.concurrency = model, tok, concurrency
        self.im_end = tok.convert_tokens_to_ids(R.IM_END)
        self.eot = tok.convert_tokens_to_ids(R.EOT)
        self.client = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {api_key}"})
        self.completion_tokens = 0
        self.gen_seconds = 0.0

    def _one(self, args):
        prompt, max_new_tokens, temperature, top_p, top_k, seed = args
        body = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "stop_token_ids": [self.im_end, self.eot],
            "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
            "add_special_tokens": False,
        }
        if top_k > 0:
            body["top_k"] = top_k
        if seed is not None:
            body["seed"] = seed
        last = None
        for attempt in range(5):
            try:
                t0 = time.time()
                r = self.client.post(self.url, json=body)
                r.raise_for_status()
                d = r.json()
                ch = d["choices"][0]
                text = ch["text"]
                ended = ch.get("finish_reason") == "stop" and ch.get("stop_reason") in (self.im_end, R.IM_END)
                for suffix in (R.IM_END, R.EOT):
                    if text.endswith(suffix):
                        text = text[: -len(suffix)]
                n = d.get("usage", {}).get("completion_tokens", 0)
                return text, ended, n, time.time() - t0
            except Exception as e:  # transport or server error: retry
                last = e
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"vLLM completion failed after retries: {last}")

    def generate(self, prompts, max_new_tokens, temperature, top_p, top_k, seed=None):
        jobs = [(p, max_new_tokens, temperature, top_p, top_k, None if seed is None else seed + i) for i, p in enumerate(prompts)]
        with ThreadPoolExecutor(self.concurrency) as ex:
            res = list(ex.map(self._one, jobs))
        out = []
        for text, ended, n, dt in res:
            self.completion_tokens += n
            self.gen_seconds += dt
            out.append((self.tok.encode(text, add_special_tokens=False), ended))
        return out


# ---------------------------------------------------------------- metrics


def rollout_metrics(records: list[dict], tasks: dict) -> dict:
    """Table columns from a list of evaluated trajectory records (DECISIONS B5-B7)."""
    n = len(records)
    if n == 0:
        return {}
    task_ok = sum(r["eval"]["valid"] for r in records)
    turn_ok = turn_n = attempts = valid_calls = steps = call_steps = fq = 0
    by_cat: dict = {}
    by_h: dict = {"short": [0, 0], "mid": [0, 0], "long": [0, 0]}
    for r in records:
        t = tasks[r["task_id"]]
        tv = r["eval"]["turn_valid"]
        turn_ok += sum(tv)
        turn_n += len(t.ground_truth)
        fq += bool(r["force_quit"])
        for turn in r["turns"]:
            for s in turn["steps"]:
                steps += 1
                attempts += s.get("n_attempted_calls", len(s["tool_calls"]))
                valid_calls += s.get("n_valid_calls", len(s["tool_calls"]))
                call_steps += 1 if s.get("n_valid_calls", len(s["tool_calls"])) > 0 else 0
        c = by_cat.setdefault(r["category"], [0, 0])
        c[0] += r["eval"]["valid"]
        c[1] += 1
        h = "short" if t.gt_steps <= 3 else ("mid" if t.gt_steps <= 6 else "long")
        by_h[h][0] += r["eval"]["valid"]
        by_h[h][1] += 1
    pct = lambda a, b: round(100.0 * a / b, 2) if b else None
    return {
        "n_episodes": n,
        "task_acc": pct(task_ok, n),
        "turn_acc": pct(turn_ok, turn_n),
        "valid_json_rate": pct(valid_calls, attempts),
        "tool_call_step_rate": pct(call_steps, steps),
        "mean_steps": round(steps / n, 3),
        "force_quit_rate": pct(fq, n),
        "by_category": {k: pct(*v) for k, v in sorted(by_cat.items())},
        "by_horizon": {k: pct(*v) for k, v in by_h.items()},
        "n_by_horizon": {k: v[1] for k, v in by_h.items()},
    }


def pass_at_k(records: list[dict]) -> float:
    ok: dict = {}
    for r in records:
        ok[r["task_id"]] = ok.get(r["task_id"], False) or r["eval"]["valid"]
    return round(100.0 * sum(ok.values()) / len(ok), 2)


def write_jsonl(path, rows) -> None:
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
