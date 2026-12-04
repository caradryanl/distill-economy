"""Student text format (DECISIONS F2-F4).

Qwen3 ChatML tool format, rendered by hand so that every assistant message keeps
its thinking (the stock template drops thinking from earlier turns).

A trajectory is a list of *segments*. Segment kinds:
  "ctx": context the environment writes; a ctx segment that precedes a model
         generation always ends with ``<|im_start|>assistant\n``
  "act": what the model generates, followed by ``<|im_end|>``
  "obs": the tool responses for the step, ending with ``<|im_end|>``
Segments are tokenized one by one and their ids concatenated. Every boundary
except ctx->act sits on a special token, so this equals whole-text tokenization
there, and at ctx->act it equals what generation does (prompt ids + new ids).

Step t = its act segment + its obs segment (if the step made tool calls). The
RM reads the hidden state at the step delimiter: the last token of the obs
segment if there is one, otherwise the last token of the act segment. Both are
``<|im_end|>``.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
EOT = "<|endoftext|>"
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
TC_OPEN, TC_CLOSE = "<tool_call>", "</tool_call>"
GEN_PROMPT = IM_START + "assistant\n"
NO_THINK_PREFIX = THINK_OPEN + "\n\n" + THINK_CLOSE + "\n\n"  # Qwen3 template with enable_thinking=False
ADDED_FUNC_SENTENCE = "I have updated some more functions you can choose from. What about now?"

_TOOLS_HEAD = (
    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>"
)
_TOOLS_TAIL = (
    "\n</tools>\n\nFor each function call, return a json object with function name and arguments "
    "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
    '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
)


def _tojson(obj) -> str:
    # Same as the `tojson` filter used by HF chat templates.
    return json.dumps(obj, ensure_ascii=False)


# BFCL function docs carry a "response" schema (what the function returns). It is ~30% of the
# tool block. Whether the student sees it is set to match what the teacher's server puts in the
# teacher's prompt (DECISIONS F6).
KEEP_RESPONSE_SCHEMA = os.environ.get("DISTILL_KEEP_RESPONSE_SCHEMA", "0") == "1"


def _tool_view(tool: dict) -> dict:
    if KEEP_RESPONSE_SCHEMA or "response" not in tool.get("function", {}):
        return tool
    return {**tool, "function": {k: v for k, v in tool["function"].items() if k != "response"}}


@dataclass
class Seg:
    kind: str  # "ctx" | "act" | "obs"
    text: str
    turn: int = -1
    step: int = -1  # global step index within the episode (acts and their obs)
    ids: list | None = None
    sampled: int = 0  # for act: number of leading ids that were sampled by the policy


# ---------------------------------------------------------------- rendering


def render_system(tools: list[dict]) -> str:
    return (
        IM_START + "system\n" + _TOOLS_HEAD + "".join("\n" + _tojson(_tool_view(t)) for t in tools) + _TOOLS_TAIL + IM_END + "\n"
    )


def render_user_turn(messages: list[dict], new_tools: list[dict] | None = None) -> str:
    """Messages that open a user turn. Newly released tools (miss_func) are put
    inside the user message so the sequence stays append-only (DECISIONS F3)."""
    out = []
    for i, m in enumerate(messages):
        content = m["content"]
        if i == 0 and new_tools:
            content = "<tools>" + "".join("\n" + _tojson(_tool_view(t)) for t in new_tools) + "\n</tools>\n" + content
        out.append(IM_START + m["role"] + "\n" + content + IM_END + "\n")
    return "".join(out)


def render_tool_call(name: str, arguments: dict) -> str:
    return TC_OPEN + '\n{"name": "' + name + '", "arguments": ' + _tojson(arguments) + "}\n" + TC_CLOSE


def render_assistant(think: str, content: str, tool_calls: list[dict], with_think: bool) -> str:
    """Canonical assistant message body (no <|im_end|>)."""
    s = ""
    if with_think and think and think.strip():
        s += THINK_OPEN + "\n" + think.strip("\n") + "\n" + THINK_CLOSE + "\n\n"
    content = (content or "").lstrip("\n")
    s += content
    for i, tc in enumerate(tool_calls or []):
        if i > 0 or content:
            s += "\n"
        s += render_tool_call(tc["name"], tc["arguments"])
    return s


def render_obs(tool_results: list[str]) -> str:
    """Tool responses for one step; starts after the act's <|im_end|>, ends with <|im_end|>."""
    return "\n" + IM_START + "user" + "".join("\n<tool_response>\n" + r + "\n</tool_response>" for r in tool_results) + IM_END


# ---------------------------------------------------------------- parsing

_TC_RE = re.compile(re.escape(TC_OPEN) + r"(.*?)" + re.escape(TC_CLOSE), re.DOTALL)


def split_think(raw: str) -> tuple[str, str]:
    """-> (think, visible). An unclosed <think> swallows the rest of the message."""
    if THINK_CLOSE in raw:
        head, tail = raw.split(THINK_CLOSE, 1)
        think = head.split(THINK_OPEN, 1)[-1]
        return think.strip("\n"), tail.lstrip("\n")
    if THINK_OPEN in raw:
        head, tail = raw.split(THINK_OPEN, 1)
        return tail.strip("\n"), head
    return "", raw


def parse_assistant(raw: str, tool_names: set[str] | None = None) -> dict:
    """Parse a raw student generation (text before <|im_end|>).

    tool_calls: calls that parsed (JSON object, str name, dict arguments); these get executed.
    n_attempted_calls: every <tool_call> opening tag counts as an attempt.
    n_valid_calls: parsed calls whose name is a known tool (DECISIONS B6).
    """
    think, visible = split_think(raw)
    calls = []
    for m in _TC_RE.finditer(visible):
        try:
            obj = json.loads(m.group(1).strip())
        except Exception:
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                continue
        if not isinstance(args, dict):
            continue
        calls.append({"name": obj["name"], "arguments": args})
    n_attempt = visible.count(TC_OPEN)
    n_valid = sum(1 for c in calls if tool_names is None or c["name"] in tool_names)
    content = _TC_RE.sub("", visible)
    well_formed = n_attempt == len(calls) and TC_CLOSE not in content and TC_OPEN not in content
    return {
        "think": think,
        "content": content.strip() if well_formed else visible.strip(),
        "tool_calls": calls,
        "n_attempted_calls": n_attempt,
        "n_valid_calls": n_valid,
        "well_formed": well_formed,
        "visible_raw": visible,
    }


def visible_text(step: dict) -> str:
    """CoT-free body of a step. Canonical re-rendering when the step is well formed
    (so teacher and student steps differ in substance, not JSON whitespace);
    otherwise the raw visible text."""
    if step.get("well_formed", True):
        return render_assistant("", step.get("content", ""), step.get("tool_calls", []), with_think=False)
    return step.get("visible_raw", step.get("content", "")).strip()


# ---------------------------------------------------------------- segments from records


def record_segments(task, record: dict, with_think: bool, upto_step: int | None = None) -> list[Seg]:
    """Segments for a stored trajectory record (teacher or student).

    with_think=True  -> full trajectory tau_T (Alg-1 data); uses the raw generation
                        when the record has one, else the canonical rendering.
    with_think=False -> CoT-free trajectory (RM / judge input).
    upto_step: stop before global step index `upto_step` (prefix h_{t-1}); the
               returned segments then end with the generation prompt.
    """
    segs: list[Seg] = []
    g = 0
    # A student rolled out in non-thinking mode had this prefix in its context; it is part of the
    # full sequence but never of the CoT-free one.
    gen_prefix = record.get("gen_prefix", "") if with_think else ""
    ctx = render_system(task.tools)
    for ti, turn in enumerate(record["turns"]):
        ctx += render_user_turn(turn["user"], turn.get("new_tools") or [])
        for step in turn["steps"]:
            ctx += GEN_PROMPT + gen_prefix
            segs.append(Seg("ctx", ctx, ti, g))
            if upto_step is not None and g == upto_step:
                return segs
            if with_think:
                body = step["raw"] if step.get("raw") is not None else render_assistant(
                    step.get("think", ""), step.get("content", ""), step.get("tool_calls", []), True
                )
            else:
                body = visible_text(step)
            segs.append(Seg("act", body + IM_END, ti, g))
            if step.get("tool_results"):
                segs.append(Seg("obs", render_obs(step["tool_results"]), ti, g))
            ctx = "\n"
            g += 1
    return segs


def tokenize_segments(segs: list[Seg], tok) -> list[Seg]:
    for s in segs:
        if s.ids is None:
            s.ids = tok.encode(s.text, add_special_tokens=False)
    return segs


def flat_ids(segs: list[Seg]) -> list[int]:
    out: list[int] = []
    for s in segs:
        out.extend(s.ids)
    return out


def step_delimiters(segs: list[Seg]) -> list[int]:
    """Token position (in the flat id list) of each step's closing <|im_end|>."""
    pos, out, cur = 0, {}, None
    for s in segs:
        pos += len(s.ids)
        if s.kind in ("act", "obs"):
            out[s.step] = pos - 1
    return [out[k] for k in sorted(out)]


def assert_no_think(text_or_ids, tok=None) -> None:
    """Alg-2 step 1: the CoT-free data must contain zero think tokens."""
    if isinstance(text_or_ids, str):
        assert THINK_OPEN not in text_or_ids and THINK_CLOSE not in text_or_ids, "think tag in CoT-free text"
    else:
        bad = {tok.convert_tokens_to_ids(THINK_OPEN), tok.convert_tokens_to_ids(THINK_CLOSE)}
        assert not bad.intersection(text_or_ids), "think token in CoT-free ids"
