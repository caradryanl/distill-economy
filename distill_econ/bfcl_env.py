"""BFCL v4 multi-turn: task loading, split, per-episode environment, scoring.

Only the light parts of ``bfcl_eval`` are imported: its data files, the simulated
API classes, and ``state_checker`` / ``response_checker``.  Everything that BFCL
keys on module globals (instance cache, ``eval`` of model strings) is replaced by
per-episode objects, so the same task can be rolled out many times concurrently.
"""
from __future__ import annotations

import ast
import copy
import importlib
import inspect
import json
import os
import random
import re
import signal
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from bfcl_eval.constants.executable_backend_config import (
    CLASS_FILE_PATH_MAPPING,
    MULTI_TURN_FUNC_DOC_FILE_MAPPING,
    STATELESS_CLASSES,
)
from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import (
    response_checker,
    state_checker,
)

ROOT = Path(os.environ.get("DISTILL_ROOT", Path(__file__).resolve().parents[1]))
SPLIT_PATH = ROOT / "data" / "split.json"

CATEGORIES = ["base", "miss_func", "miss_param", "long_context"]
N_PER_CATEGORY = 200
N_TEST_PER_CATEGORY = 60
VAL_PER_CATEGORY = {"base": 12, "miss_func": 13, "miss_param": 12, "long_context": 13}
SPLIT_SEED = 0

# BFCL's standard user sentence for the turn where held-out functions are released (FC mode).
ADDITIONAL_FUNCTION_PROMPT = "I have updated some more functions you can choose from. What about now?"
PYTHON_HINT = " Note that the provided function is in Python 3 syntax."
MAXIMUM_STEP_LIMIT = 20  # BFCL: a turn is force-quit once its step count exceeds this
BLOCKED_NAMES = ("kill", "exit", "quit", "remove", "unlink", "popen", "Popen", "run")
EXEC_TIMEOUT_S = 20.0

GORILLA_TO_OPENAPI = {
    "integer": "integer", "number": "number", "float": "number", "string": "string",
    "boolean": "boolean", "bool": "boolean", "array": "array", "list": "array",
    "dict": "object", "object": "object", "tuple": "array", "any": "string",
    "byte": "integer", "short": "integer", "long": "integer", "double": "number",
    "char": "string", "ArrayList": "array", "Array": "array", "HashMap": "object",
    "Hashtable": "object", "Queue": "array", "Stack": "array", "Any": "string",
    "String": "string", "Bigint": "integer",
}


# --------------------------------------------------------------------------- tools
def _cast_to_openai_type(properties: dict, mapping: dict) -> dict:
    """Mirror of bfcl_eval.model_handler.utils._cast_to_openai_type."""
    for key, value in properties.items():
        if "type" not in value:
            properties[key]["type"] = "string"
        else:
            var_type = value["type"]
            if var_type == "float":
                properties[key]["format"] = "float"
                properties[key]["description"] += " This is a float type value."
            properties[key]["type"] = mapping.get(var_type, "string")

        if properties[key]["type"] in ("array", "object"):
            if "properties" in properties[key]:
                properties[key]["properties"] = _cast_to_openai_type(
                    properties[key]["properties"], mapping
                )
            elif "items" in properties[key]:
                items = properties[key]["items"]
                items["type"] = mapping[items["type"]]
                if items["type"] == "array" and "items" in items:
                    items["items"]["type"] = mapping[items["items"]["type"]]
                elif items["type"] == "object" and "properties" in items:
                    items["properties"] = _cast_to_openai_type(items["properties"], mapping)
    return properties


def convert_to_tools(functions: list[dict]) -> list[dict]:
    """BFCL function docs -> OpenAI tool dicts (mirrors convert_to_tool, OPENAI_COMPLETIONS style)."""
    tools = []
    for item in copy.deepcopy(functions):
        item["name"] = re.sub(r"\.", "_", item["name"])
        item["parameters"]["type"] = "object"
        item["parameters"]["properties"] = _cast_to_openai_type(
            item["parameters"]["properties"], GORILLA_TO_OPENAPI
        )
        tools.append({"type": "function", "function": item})
    return tools


# --------------------------------------------------------------------------- tasks
@dataclass
class Task:
    id: str
    category: str  # "base" | "miss_func" | "miss_param" | "long_context"
    questions: list[list[dict]]  # per user turn; miss_func hold-out turn holds BFCL's standard sentence
    tools: list[dict]  # OpenAI tool dicts available from turn 0
    tools_added: dict[int, list[dict]]  # turn index -> tool dicts released at that turn
    initial_config: dict
    involved_classes: list[str]
    ground_truth: list[list[str]]  # per turn, python call strings
    gt_steps: int
    index: int = -1  # scenario index (0..199); the 4 categories are variants of the same 200 scenarios

    @property
    def long_context(self) -> bool:
        return self.category == "long_context"

    def tools_at(self, turn_idx: int) -> list[dict]:
        """Tools visible during ``turn_idx`` (initial ones plus everything released so far)."""
        out = list(self.tools)
        for t in sorted(self.tools_added):
            if t <= turn_idx:
                out.extend(self.tools_added[t])
        return out


def _data_dir() -> Path:
    import bfcl_eval

    return Path(bfcl_eval.__file__).resolve().parent / "data"


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


@lru_cache(maxsize=None)
def _func_docs(class_name: str) -> tuple:
    docs = _read_jsonl(_data_dir() / "multi_turn_func_doc" / MULTI_TURN_FUNC_DOC_FILE_MAPPING[class_name])
    return tuple(json.dumps(d) for d in docs)


@lru_cache(maxsize=1)
def _load_tasks_cached() -> dict:
    tasks: dict[str, Task] = {}
    for cat in CATEGORIES:
        entries = _read_jsonl(_data_dir() / f"BFCL_v4_multi_turn_{cat}.json")
        answers = {
            a["id"]: a["ground_truth"]
            for a in _read_jsonl(_data_dir() / "possible_answer" / f"BFCL_v4_multi_turn_{cat}.json")
        }
        assert len(entries) == N_PER_CATEGORY, (cat, len(entries))
        for e in entries:
            functions = []
            for cls in e["involved_classes"]:
                functions.extend(json.loads(d) for d in _func_docs(cls))
            for f in functions:  # BFCL appends this hint to every python function doc
                f["description"] = f["description"] + PYTHON_HINT
            # miss_func: pull the held-out docs out of the initial list (BFCL's
            # populate_test_cases_with_predefined_functions)
            held: dict[int, list[dict]] = {}
            for turn_str, names in (e.get("missed_function") or {}).items():
                held[int(turn_str)] = []
                for name in names:
                    for i, f in enumerate(functions):
                        if f["name"] == name:
                            held[int(turn_str)].append(f)
                            functions.pop(i)
                            break
            questions = []
            for t, msgs in enumerate(e["question"]):
                if t in held:
                    assert len(msgs) == 0, f"{e['id']}: hold-out turn {t} has a user message"
                    msgs = [{"role": "user", "content": ADDITIONAL_FUNCTION_PROMPT}]
                questions.append(copy.deepcopy(msgs))
            gt = answers[e["id"]]
            assert len(gt) == len(questions), e["id"]
            tasks[e["id"]] = Task(
                id=e["id"],
                category=cat,
                questions=questions,
                tools=convert_to_tools(functions),
                tools_added={t: convert_to_tools(fs) for t, fs in held.items()},
                initial_config=e["initial_config"],
                involved_classes=list(e["involved_classes"]),
                ground_truth=gt,
                gt_steps=sum(len(turn) for turn in gt),
                index=int(e["id"].rsplit("_", 1)[1]),
            )
    return tasks


def load_tasks() -> dict[str, Task]:
    """All 800 BFCL v4 multi-turn tasks keyed by id. Treat the returned Tasks as read-only."""
    return _load_tasks_cached()


def _make_split() -> dict[str, list[str]]:
    """Seed-0 split. The four categories are variants of the same 200 scenarios (same index =
    same scenario), so the split is drawn over scenario indices and applied to every category:
    60 test indices -> 240 test tasks, 140 train indices -> 560 train tasks, and the val slice
    takes 13 train indices (the first 12 of them for the categories that get 12)."""
    rng = random.Random(SPLIT_SEED)
    idx = list(range(N_PER_CATEGORY))
    rng.shuffle(idx)
    test_idx = sorted(idx[:N_TEST_PER_CATEGORY])
    train_idx = sorted(idx[N_TEST_PER_CATEGORY:])
    val_order = list(train_idx)
    rng.shuffle(val_order)
    split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for cat in CATEGORIES:
        split["test"] += [f"multi_turn_{cat}_{i}" for i in test_idx]
        split["train"] += [f"multi_turn_{cat}_{i}" for i in train_idx]
        split["val"] += [f"multi_turn_{cat}_{i}" for i in sorted(val_order[: VAL_PER_CATEGORY[cat]])]
    return split


def load_split() -> dict[str, list[str]]:
    """{"train": 560 ids, "val": 50 ids (subset of train), "test": 240 ids}. Written once to data/split.json."""
    if SPLIT_PATH.exists():
        with open(SPLIT_PATH) as f:
            return json.load(f)
    split = _make_split()
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = SPLIT_PATH.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "w") as f:
        json.dump(split, f, indent=1)
    os.replace(tmp, SPLIT_PATH)
    return split


# --------------------------------------------------------------------------- environment
class _Timeout(BaseException):
    """BaseException so that the simulated APIs' own ``except Exception`` blocks do not swallow it."""


class _time_limit:
    """SIGALRM guard around one simulated API call (main thread only; elsewhere a no-op)."""

    def __init__(self, seconds: float):
        self.seconds = seconds
        self.active = False

    def _raise(self, signum, frame):
        raise _Timeout()

    def __enter__(self):
        if self.seconds and threading.current_thread() is threading.main_thread():
            try:
                self.prev = signal.signal(signal.SIGALRM, self._raise)
                signal.setitimer(signal.ITIMER_REAL, self.seconds)
                self.active = True
            except ValueError:
                self.active = False
        return self

    def __exit__(self, *exc):
        if self.active:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, self.prev)
        return False


def _stringify(result: Any) -> str:
    # same as bfcl_eval's execute_multi_turn_func_call
    if type(result) == str:
        return result
    if type(result) == dict:
        try:
            return json.dumps(result)
        except Exception:
            return str(result)
    return str(result)


def is_valid_call(call: Any, method_names) -> bool:
    """B6: a JSON object with a known function name and dict arguments."""
    return (
        isinstance(call, dict)
        and isinstance(call.get("name"), str)
        and call["name"] in method_names
        and isinstance(call.get("arguments"), dict)
    )


class BFCLEnv:
    """Fresh simulated-API instances for one episode of one task."""

    def __init__(self, task: Task):
        self.task = task
        self.instances: dict[str, Any] = {}
        self.methods: dict[str, Any] = {}  # public method name -> bound method
        for class_name in task.involved_classes:
            module = importlib.import_module(CLASS_FILE_PATH_MAPPING[class_name])
            inst = getattr(module, class_name)()
            if class_name not in STATELESS_CLASSES:
                inst._load_scenario(
                    copy.deepcopy(task.initial_config.get(class_name, {})),
                    long_context=task.long_context,
                )
            self.instances[class_name] = inst
            for name, method in inspect.getmembers(inst, predicate=inspect.ismethod):
                if not name.startswith("_"):
                    self.methods[name] = method

    # -- execution ---------------------------------------------------------
    def _eval(self, expr: str) -> str:
        try:
            with _time_limit(EXEC_TIMEOUT_S):
                result = eval(expr, {"__builtins__": {}}, dict(self.methods))
            return _stringify(result)
        except _Timeout:
            return "Error during execution: timed out"
        except Exception as e:  # noqa: BLE001 - BFCL reports every failure as a tool result
            return f"Error during execution: {str(e)}"

    def execute_call(self, call: dict) -> str:
        """Run one model call ``{"name": str, "arguments": dict}`` and return BFCL's result string."""
        name = call.get("name") if isinstance(call, dict) else None
        args = call.get("arguments") if isinstance(call, dict) else None
        if not isinstance(name, str):
            return "Error during execution: invalid function call"
        if name in BLOCKED_NAMES:
            return f"Error during execution: Function call {name} is not allowed."
        if name not in self.methods:
            # what BFCL's eval reports for an unknown (identifier) function name
            return f"Error during execution: name '{name}' is not defined"
        if not isinstance(args, dict):
            return "Error during execution: arguments must be a JSON object"
        if not all(isinstance(k, str) and k.isidentifier() for k in args):
            return "Error during execution: invalid syntax (<string>, line 1)"
        expr = f"{name}({','.join(f'{k}={repr(v)}' for k, v in args.items())})"
        return self._eval(expr)

    def execute(self, calls: list[dict]) -> list[str]:
        return [self.execute_call(c) for c in calls]

    def execute_strings(self, call_strings: list[str]) -> list[str]:
        """Run trusted python call strings (ground truth), e.g. ``"sort('a.txt')"``."""
        out = []
        for s in call_strings:
            head = s.split("(")[0].strip()
            if head in BLOCKED_NAMES:
                out.append(f"Error during execution: Function call {head} is not allowed.")
            else:
                out.append(self._eval(s))
        return out

    # -- helpers -----------------------------------------------------------
    def state(self) -> dict:
        """Public attributes of every instance (for logging / tests)."""
        return {
            cls: {k: copy.deepcopy(v) for k, v in vars(inst).items() if not k.startswith("_")}
            for cls, inst in self.instances.items()
        }


def gt_string_to_call(env: BFCLEnv, call_string: str) -> dict:
    """Ground-truth call string -> {"name", "arguments"}; positional args bound via the method signature."""
    node = ast.parse(call_string.strip(), mode="eval").body
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        raise ValueError(f"not a plain call: {call_string}")
    name = node.func.id
    params = [p for p in inspect.signature(env.methods[name]).parameters]
    args: dict[str, Any] = {}
    for i, a in enumerate(node.args):
        args[params[i]] = ast.literal_eval(a)
    for kw in node.keywords:
        args[kw.arg] = ast.literal_eval(kw.value)
    return {"name": name, "arguments": args}


def ground_truth_calls(task: Task) -> list[list[list[dict]]]:
    """Ground truth as model-style calls: per turn, one step per call string."""
    env = BFCLEnv(task)
    return [[[gt_string_to_call(env, s)] for s in turn] for turn in task.ground_truth]


# --------------------------------------------------------------------------- scoring
def evaluate(task: Task, calls_per_turn: list[list[list[dict]]], force_quit: bool = False) -> dict:
    """Score one rollout.

    ``calls_per_turn[t][s]`` is the list of calls the model made in step ``s`` of user turn ``t``.
    Returns ``{"valid", "turn_valid", "error_type", "error_turn"}``.  ``valid`` is BFCL's verdict:
    same number of turns as the ground truth (otherwise force-terminated), every turn with ground
    truth passes the empty-response / state / response checks, and no call is made in a turn whose
    ground truth is empty.  ``turn_valid`` holds the same checks per turn without stopping at the
    first failure; turns the rollout never reached are False.  As in BFCL, a force-quit that
    happens in the last turn is scored normally: only a missing turn counts as force-terminated,
    so ``force_quit`` itself does not change the verdict.
    """
    gt = task.ground_truth
    n_turns = len(gt)
    model_env, gt_env = BFCLEnv(task), BFCLEnv(task)
    all_model_results: list[str] = []
    turn_valid: list[bool] = []
    errors: list[tuple[int, str]] = []

    for t in range(n_turns):
        reached = t < len(calls_per_turn)
        # steps without any call are skipped, like BFCL skips empty decodes
        steps = [s for s in (calls_per_turn[t] if reached else []) if s]
        for step in steps:
            all_model_results.extend(model_env.execute(step))
        gt_results = gt_env.execute_strings(gt[t])

        if not reached:
            turn_valid.append(False)
            errors.append((t, "multi_turn:force_terminated"))
            continue
        if len(gt[t]) == 0:
            ok = len(steps) == 0
            if not ok:
                errors.append((t, "multi_turn:irrelevance_error:decoder_success"))
            turn_valid.append(ok)
            continue
        if len(steps) == 0:
            turn_valid.append(False)
            errors.append((t, "multi_turn:empty_turn_model_response"))
            continue
        state = state_checker(model_env.instances, gt_env.instances)
        if not state["valid"]:
            turn_valid.append(False)
            errors.append((t, state["error_type"]))
            continue
        resp = response_checker(all_model_results, gt_results, t)
        if not resp["valid"]:
            turn_valid.append(False)
            errors.append((t, resp["error_type"]))
            continue
        turn_valid.append(True)

    length_ok = len(calls_per_turn) == n_turns
    valid = length_ok and all(turn_valid)
    if not length_ok:
        error_type, error_turn = "multi_turn:force_terminated", min(len(calls_per_turn), n_turns)
    elif errors:
        error_turn, error_type = errors[0]
    else:
        error_type, error_turn = None, None
    return {
        "valid": bool(valid),
        "turn_valid": turn_valid,
        "error_type": error_type,
        "error_turn": error_turn,
    }


def record_calls(record: dict) -> list[list[list[dict]]]:
    """Trajectory record -> the ``calls_per_turn`` structure that ``evaluate`` takes."""
    return [[step.get("tool_calls") or [] for step in turn["steps"]] for turn in record["turns"]]


def evaluate_record(task: Task, record: dict) -> dict:
    return evaluate(task, record_calls(record), bool(record.get("force_quit")))


# --------------------------------------------------------------------------- metrics
def horizon_bucket(gt_steps: int) -> str:
    return "short" if gt_steps <= 3 else ("mid" if gt_steps <= 6 else "long")


def summarize(records: list[dict], tasks: dict[str, Task] | None = None) -> dict:
    """Table metrics over trajectory records that carry an ``eval`` field (B5-B7).

    Step-level counts use ``n_attempted_calls`` (tool-call attempts in the step) and
    ``n_valid_calls`` (attempts that are a JSON object with a known function name and dict
    arguments); when ``n_valid_calls`` is missing it is recomputed from ``tool_calls``.
    """
    tasks = tasks or load_tasks()
    n = len(records)
    turn_ok = turn_n = steps = attempts = valid_calls = call_steps = 0
    by_cat: dict[str, list[int]] = defaultdict(list)
    by_h: dict[str, list[int]] = defaultdict(list)
    for r in records:
        task = tasks[r["task_id"]]
        ok = int(bool(r["eval"]["valid"]))
        by_cat[task.category].append(ok)
        by_h[horizon_bucket(task.gt_steps)].append(ok)
        tv = list(r["eval"]["turn_valid"])
        turn_n += len(task.ground_truth)
        turn_ok += sum(bool(x) for x in tv[: len(task.ground_truth)])
        names = None
        for turn in r["turns"]:
            for step in turn["steps"]:
                steps += 1
                calls = step.get("tool_calls") or []
                n_valid = step.get("n_valid_calls")
                if n_valid is None:
                    if names is None:
                        names = set(BFCLEnv(task).methods)
                    n_valid = sum(is_valid_call(c, names) for c in calls)
                attempts += int(step.get("n_attempted_calls", len(calls)))
                valid_calls += int(n_valid)
                call_steps += int(n_valid >= 1)

    def pct(a, b):
        return 100.0 * a / b if b else None

    return {
        "n_episodes": n,
        "task_acc": pct(sum(sum(v) for v in by_cat.values()), n),
        "turn_acc": pct(turn_ok, turn_n),
        "valid_json_rate": pct(valid_calls, attempts),
        "tool_call_step_rate": pct(call_steps, steps),
        "mean_steps": steps / n if n else None,
        "n_steps": steps,
        "n_call_attempts": attempts,
        "n_valid_calls": valid_calls,
        "force_quit_rate": pct(sum(bool(r.get("force_quit")) for r in records), n),
        "by_category": {c: {"n": len(v), "task_acc": pct(sum(v), len(v))} for c, v in sorted(by_cat.items())},
        "by_horizon": {h: {"n": len(v), "task_acc": pct(sum(v), len(v))} for h, v in sorted(by_h.items())},
    }


def pass_at_k(records: list[dict]) -> float | None:
    """Percentage of tasks with at least one valid rollout among the records given."""
    best: dict[str, bool] = {}
    for r in records:
        best[r["task_id"]] = best.get(r["task_id"], False) or bool(r["eval"]["valid"])
    return 100.0 * sum(best.values()) / len(best) if best else None
