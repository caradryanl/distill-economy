"""Teacher access over the OpenAI-compatible API on Node A: BFCL rollouts and the Alg-3 judge.

Every response that comes back is counted in usage (tokens and request count), including
responses that are later discarded (malformed judge output, aborted rollouts).
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import openai
from openai import AsyncOpenAI

from distill_econ.bfcl_env import (
    MAXIMUM_STEP_LIMIT,
    BFCLEnv,
    Task,
    evaluate_record,
    is_valid_call,
    load_tasks,
)
from distill_econ.ledger import append_ledger, usage_to_tokens

MODEL = "teacher"
# F1: the model card's thinking-mode sampling
THINKING_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
ROLLOUT_MAX_TOKENS = 16384
TRANSPORT_ERRORS = (
    openai.APIConnectionError,  # includes APITimeoutError
    openai.InternalServerError,
    openai.RateLimitError,
)


def make_client(timeout: float = 1800.0) -> AsyncOpenAI:
    url = os.environ["TEACHER_URL"]
    key_file = os.environ.get("TEACHER_API_KEY_FILE")
    key = Path(key_file).read_text().strip() if key_file and Path(key_file).exists() else "EMPTY"
    # retries are handled here (transport errors only), not inside the SDK
    return AsyncOpenAI(base_url=url, api_key=key, timeout=timeout, max_retries=0)


def empty_usage() -> dict:
    return {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "requests": 0}


def parse_usage(resp: Any) -> dict:
    u = getattr(resp, "usage", None)
    out = empty_usage()
    out["requests"] = 1
    if u is None:
        return out
    out["prompt_tokens"] = int(getattr(u, "prompt_tokens", 0) or 0)
    out["completion_tokens"] = int(getattr(u, "completion_tokens", 0) or 0)
    ptd = getattr(u, "prompt_tokens_details", None)
    if ptd is not None:
        out["cached_tokens"] = int(getattr(ptd, "cached_tokens", 0) or 0)
    ctd = getattr(u, "completion_tokens_details", None)
    if ctd is not None:
        out["reasoning_tokens"] = int(getattr(ctd, "reasoning_tokens", 0) or 0)
    return out


def add_usage(total: dict, u: dict) -> dict:
    for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "requests"):
        total[k] = total.get(k, 0) + (u.get(k, 0) or 0)
    return total


async def _chat(client: AsyncOpenAI, max_tries: int = 6, **kwargs):
    """One chat completion. Retries with backoff on transport errors only."""
    delay = 2.0
    for attempt in range(max_tries):
        t0 = time.monotonic()
        try:
            resp = await client.chat.completions.create(**kwargs)
            return resp, time.monotonic() - t0
        except TRANSPORT_ERRORS:
            if attempt == max_tries - 1:
                raise
            await asyncio.sleep(delay + random.random())
            delay = min(delay * 2, 60.0)


def _reasoning_of(msg: Any) -> str:
    for attr in ("reasoning_content", "reasoning"):
        v = getattr(msg, attr, None)
        if v is None and getattr(msg, "model_extra", None):
            v = msg.model_extra.get(attr)
        if v:
            return v
    return ""


# --------------------------------------------------------------------------- rollouts
async def rollout_task(
    task: Task,
    attempt: int,
    seed: int,
    client: AsyncOpenAI | None = None,
    *,
    model: str = MODEL,
    max_tokens: int = ROLLOUT_MAX_TOKENS,
    sampling: dict | None = None,
    on_step=None,
) -> dict:
    """Roll the teacher out on one task with BFCL's function-calling loop.

    Mirrors ``inference_multi_turn_FC``: the ``tools`` parameter grows at miss_func hold-out
    turns; every assistant message goes back into the history with its reasoning and tool calls;
    each call gets one role=tool message; a turn ends on a step without a decodable tool call;
    a turn whose step count exceeds 20 force-quits the episode.  Returns the trajectory record
    (without ``eval``; see ``collect``).  ``on_step`` is called with each step's usage dict as
    soon as its response arrives, so a caller can account for a rollout that later aborts.
    """
    client = client or make_client()
    sampling = dict(THINKING_SAMPLING if sampling is None else sampling)
    top_k = sampling.pop("top_k", None)
    extra_body = {"top_k": top_k} if top_k is not None else {}
    env = BFCLEnv(task)
    method_names = set(env.methods)
    messages: list[dict] = []
    turns: list[dict] = []
    total = empty_usage()
    force_quit = False
    t_start = time.monotonic()
    n_req = 0

    for turn_idx, user_msgs in enumerate(task.questions):
        tools = task.tools_at(turn_idx)
        messages.extend({"role": m["role"], "content": m["content"]} for m in user_msgs)
        turn = {"user": user_msgs, "new_tools": task.tools_added.get(turn_idx, []), "steps": []}
        turns.append(turn)
        count = 0
        while True:
            kwargs = dict(
                model=model, messages=messages, max_tokens=max_tokens,
                seed=(seed * 1_000_003 + n_req) % (2**31 - 1), **sampling,
            )
            if tools:
                kwargs["tools"] = tools
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp, wall = await _chat(client, **kwargs)
            n_req += 1
            usage = parse_usage(resp)
            add_usage(total, usage)
            if on_step is not None:
                on_step(usage)
            choice = resp.choices[0]
            msg = choice.message
            think = _reasoning_of(msg)
            content = msg.content or ""
            raw_calls = [
                {"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments}
                for tc in (msg.tool_calls or [])
            ]
            # BFCL decode: every call's arguments must be a JSON object, else the step fails to decode
            calls: list[dict] = []
            decode_ok = True
            for rc in raw_calls:
                try:
                    args = json.loads(rc["arguments"]) if isinstance(rc["arguments"], str) else rc["arguments"]
                except Exception:
                    args = None
                if not isinstance(args, dict):
                    decode_ok = False
                    break
                calls.append({"name": rc["name"], "arguments": args})
            if not decode_ok:
                calls = []

            assistant_msg: dict = {"role": "assistant", "content": content}
            if think:
                # the model card sends both spellings back; the template reads whichever it knows
                assistant_msg["reasoning_content"] = think
                assistant_msg["reasoning"] = think
            if calls:
                assistant_msg["tool_calls"] = [
                    {"id": rc["id"], "type": "function",
                     "function": {"name": rc["name"], "arguments": rc["arguments"]}}
                    for rc in raw_calls
                ]
            messages.append(assistant_msg)

            step = {
                "think": think,
                "content": content,
                "tool_calls": calls,
                "n_attempted_calls": len(raw_calls),
                "n_valid_calls": sum(is_valid_call(c, method_names) for c in calls),
                "tool_results": [],
                "usage": {k: usage[k] for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens")},
                "finish_reason": choice.finish_reason,
                "wall_s": round(wall, 3),
            }
            if not decode_ok:
                step["undecodable_calls"] = [{"name": rc["name"], "arguments": rc["arguments"]} for rc in raw_calls]
            turn["steps"].append(step)
            if not calls:
                break  # no (decodable) tool call: the turn is over

            results = env.execute(calls)
            step["tool_results"] = results
            for rc, res in zip(raw_calls, results):
                messages.append({"role": "tool", "content": res, "tool_call_id": rc["id"]})
            count += 1
            if count > MAXIMUM_STEP_LIMIT:
                force_quit = True
                break
        if force_quit:
            break

    return {
        "task_id": task.id,
        "category": task.category,
        "source": "teacher",
        "attempt": attempt,
        "seed": seed,
        "turns": turns,
        "force_quit": force_quit,
        "usage": total,
        "wall_s": round(time.monotonic() - t_start, 3),
    }


def _existing_pairs(path: Path) -> set:
    done = set()
    if path.exists():
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn last line from a killed run; that pair is redone
                done.add((r["task_id"], r["attempt"]))
    return done


def _ledger_fields(usage: dict) -> dict:
    f = usage_to_tokens(usage["prompt_tokens"], usage["cached_tokens"], usage["completion_tokens"])
    f["requests"] = usage["requests"]
    return f


async def collect(
    task_ids: list[str],
    attempts: list[int] | int,
    concurrency: int,
    out_path,
    *,
    run: str,
    phase: str,
    ledger_path=None,
    base_seed: int = 0,
    client: AsyncOpenAI | None = None,
    progress_every: int = 20,
    **rollout_kwargs,
) -> dict:
    """Roll out every (task_id, attempt) pair not already in ``out_path`` and append the scored
    records, one JSON line each, plus one ledger line per record.  A rollout that raises is
    logged to ``<out_path>.aborted.jsonl`` with the tokens it had already used (also written to
    the ledger with note ``aborted``) and is retried on the next call."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    aborted_path = Path(str(out_path) + ".aborted.jsonl")
    attempts = list(range(attempts)) if isinstance(attempts, int) else list(attempts)
    tasks = load_tasks()
    done = _existing_pairs(out_path)
    todo = [(tid, a) for a in attempts for tid in task_ids if (tid, a) not in done]
    client = client or make_client()
    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    stats = {"todo": len(todo), "skipped": len(task_ids) * len(attempts) - len(todo), "done": 0,
             "valid": 0, "aborted": 0, "usage": empty_usage()}
    t0 = time.monotonic()

    async def one(tid: str, attempt: int):
        task = tasks[tid]
        seed = base_seed * 100_003 + task.index * 131 + attempt * 7919 + hash_category(task.category)
        partial = empty_usage()
        async with sem:
            try:
                rec = await rollout_task(task, attempt, seed, client,
                                         on_step=lambda u: add_usage(partial, u), **rollout_kwargs)
            except Exception as e:  # noqa: BLE001
                async with write_lock:
                    stats["aborted"] += 1
                    add_usage(stats["usage"], partial)
                    with open(aborted_path, "a") as f:
                        f.write(json.dumps({"task_id": tid, "attempt": attempt, "error": repr(e)[:2000],
                                            "usage": partial}) + "\n")
                    if partial["requests"]:
                        # in a thread: an append can take ~0.5 s when the NFS server is busy
                        await asyncio.to_thread(
                            append_ledger, ledger_path, run=run, kind="teacher", phase=phase,
                            note=f"aborted {tid} attempt {attempt}", **_ledger_fields(partial))
                return
        rec["eval"] = evaluate_record(task, rec)
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        async with write_lock:
            with open(out_path, "a") as f:
                f.write(line)
                f.flush()
            await asyncio.to_thread(
                append_ledger, ledger_path, run=run, kind="teacher", phase=phase, wall_s=rec["wall_s"],
                note=f"{tid} attempt {attempt}", **_ledger_fields(rec["usage"]))
            stats["done"] += 1
            stats["valid"] += int(rec["eval"]["valid"])
            add_usage(stats["usage"], rec["usage"])
            if progress_every and stats["done"] % progress_every == 0:
                el = time.monotonic() - t0
                print(f"[collect {run}] {stats['done']}/{stats['todo']} done, valid {stats['valid']}, "
                      f"aborted {stats['aborted']}, {el:.0f}s, "
                      f"{stats['usage']['completion_tokens'] / max(el, 1e-9):.0f} out tok/s", flush=True)

    await asyncio.gather(*(one(tid, a) for tid, a in todo))
    stats["wall_s"] = round(time.monotonic() - t0, 3)
    return stats


def hash_category(category: str) -> int:
    return {"base": 0, "miss_func": 1, "miss_param": 2, "long_context": 3}.get(category, 4) * 1_000_033


def read_records(path) -> list[dict]:
    path = Path(path)
    out = []
    if path.exists():
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    return out


# --------------------------------------------------------------------------- judge (Alg-3)
JUDGE_INSTRUCTIONS = """You are grading an AI assistant that completes user requests by calling functions (tools).

You are given the functions the assistant could use, the user's requests (one per turn), and the assistant's trajectory: a numbered list of steps. In each step the assistant wrote a message and/or called functions, and the results of those calls are shown.

Give every step a score between 0 and 1:
- 1.0: the step is correct and useful. It calls the right function(s) with the right arguments for the current request, or it correctly stops, answers, or asks for missing information when nothing more can or should be called.
- 0.0: the step is wrong: wrong function, wrong or invented arguments, a malformed or failed call, an unnecessary or repeated call, a call made when the request cannot be fulfilled with the available functions or information, or stopping before the request is fulfilled.
- Values in between are for partly correct steps.

Judge each step on its own, given everything before it. Respond with JSON only: {"step_scores": [s_1, ..., s_H]} with exactly one score per step, in order."""


def _task_block(task: Task) -> str:
    """Trajectory-independent part of the judge prompt (identical for all rollouts of one task)."""
    lines = ["# Functions available from the start"]
    lines += [json.dumps(t["function"], ensure_ascii=False) for t in task.tools]
    lines.append("")
    lines.append("# User requests")
    for i, msgs in enumerate(task.questions):
        if i in task.tools_added:
            lines.append(f"(Before turn {i + 1} these functions were added:)")
            lines += [json.dumps(t["function"], ensure_ascii=False) for t in task.tools_added[i]]
        text = "\n".join(str(m.get("content", "")) for m in msgs)
        lines.append(f"Turn {i + 1}: {text}")
    return "\n".join(lines)


def _clip(s: str, limit: int | None) -> str:
    if limit is None or len(s) <= limit:
        return s
    return s[:limit] + f" ...[{len(s) - limit} more characters]"


def _trace_block(trace: list[list[dict]], max_result_chars: int | None) -> tuple[str, int]:
    lines = ["# Assistant trajectory"]
    k = 0
    for i, steps in enumerate(trace):
        lines.append(f"## Turn {i + 1}")
        if not steps:
            lines.append("(the assistant produced no step in this turn)")
        for step in steps:
            k += 1
            lines.append(f"Step {k}:")
            content = (step.get("content") or "").strip()
            lines.append(f"  message: {content if content else '(none)'}")
            calls = step.get("tool_calls") or []
            results = step.get("tool_results") or []
            if not calls:
                lines.append("  function calls: (none)")
            for j, c in enumerate(calls):
                lines.append(f"  call: {json.dumps(c, ensure_ascii=False)}")
                if j < len(results):
                    lines.append(f"  result: {_clip(str(results[j]), max_result_chars)}")
    return "\n".join(lines), k


def judge_messages(task: Task, trace: list[list[dict]], max_result_chars: int | None = 4000) -> tuple[list[dict], int]:
    """Judge prompt for one CoT-free trajectory. ``trace[t]`` is the list of steps of user turn
    ``t``; a step is ``{"content", "tool_calls", "tool_results"}``.  Returns (messages, H)."""
    trace_text, n_steps = _trace_block(trace, max_result_chars)
    user = (
        _task_block(task)
        + "\n\n"
        + trace_text
        + f"\n\nThere are {n_steps} steps. Return exactly {n_steps} scores."
    )
    return [{"role": "system", "content": JUDGE_INSTRUCTIONS}, {"role": "user", "content": user}], n_steps


def _judge_schema(n_steps: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "step_scores": {
                "type": "array",
                "items": {"type": "number", "minimum": 0, "maximum": 1},
                "minItems": n_steps,
                "maxItems": n_steps,
            }
        },
        "required": ["step_scores"],
        "additionalProperties": False,
    }


def _parse_scores(text: str | None, n_steps: int) -> list[float] | None:
    try:
        obj = json.loads(text or "")
        scores = obj["step_scores"]
    except Exception:
        return None
    if not isinstance(scores, list) or len(scores) != n_steps:
        return None
    out = []
    for s in scores:
        if isinstance(s, bool) or not isinstance(s, (int, float)) or s != s:
            return None
        out.append(min(1.0, max(0.0, float(s))))
    return out


async def judge_trajectory(
    task: Task,
    trace: list[list[dict]],
    client: AsyncOpenAI | None = None,
    *,
    model: str = MODEL,
    retries: int = 2,
    max_result_chars: int | None = 4000,
    temperature: float = 0.0,
) -> tuple[list[float] | None, dict]:
    """Step scores from the live teacher for one CoT-free student trajectory (A7).

    Returns ``(scores, usage)``; ``scores`` has one value in [0, 1] per step, or is None when the
    output is still malformed after ``retries`` extra tries (the caller counts it and uses zero
    reward).  ``usage`` sums every request made, including discarded ones.  The judge runs with
    thinking disabled and JSON-schema guided decoding, and never sees ground truth.
    """
    client = client or make_client()
    messages, n_steps = judge_messages(task, trace, max_result_chars)
    usage = empty_usage()
    usage["wall_s"] = 0.0
    if n_steps == 0:
        return [], usage
    for attempt in range(retries + 1):
        resp, wall = await _chat(
            client,
            model=model,
            messages=messages,
            temperature=temperature if attempt == 0 else max(temperature, 0.7),
            max_tokens=64 + 12 * n_steps,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "step_scores", "schema": _judge_schema(n_steps), "strict": True},
            },
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        add_usage(usage, parse_usage(resp))
        usage["wall_s"] += wall
        scores = _parse_scores(resp.choices[0].message.content, n_steps)
        if scores is not None:
            return scores, usage
    return None, usage


async def judge_group(task: Task, traces: list[list[list[dict]]], client: AsyncOpenAI | None = None,
                      **kwargs) -> list[tuple[list[float] | None, dict]]:
    """Judge the G trajectories of one prompt.  The first request is awaited alone so that it
    fills the prefix cache with the shared task block; the rest then run concurrently."""
    client = client or make_client()
    if not traces:
        return []
    first = await judge_trajectory(task, traces[0], client, **kwargs)
    rest = await asyncio.gather(*(judge_trajectory(task, tr, client, **kwargs) for tr in traces[1:]))
    return [first, *rest]


def record_to_trace(record: dict) -> list[list[dict]]:
    """Trajectory record -> the CoT-free trace structure the judge takes (thinking is dropped)."""
    return [
        [{"content": s.get("content", ""), "tool_calls": s.get("tool_calls") or [],
          "tool_results": s.get("tool_results") or []} for s in turn["steps"]]
        for turn in record["turns"]
    ]
