"""Append-only JSONL cost ledger and the PLAN section 3 cost formulas."""
from __future__ import annotations

import datetime as _dt
import fcntl
import json
import os
import random
import time
from pathlib import Path

ROOT = Path(os.environ.get("DISTILL_ROOT", Path(__file__).resolve().parents[1]))
LEDGER_PATH = ROOT / "runs" / "ledger.jsonl"

# $ per 1M tokens (input, output)
PRICES = {"flash": (0.16, 0.47), "frontier": (2.0, 10.0)}
CACHE_FACTOR = 0.25
GPU_PRICE_PER_HOUR = 2.50

FIELDS = {
    "ts": "", "run": "", "kind": "", "phase": "",
    "fresh_in": 0, "cached_in": 0, "out": 0, "requests": 0,
    "gpu_hours": 0.0, "n_gpus": 0, "wall_s": 0.0, "note": "",
}


def append_ledger(path=None, **fields) -> dict:
    """Append one line. Safe for concurrent writers on NFS: an exclusive flock on a sidecar
    lock file is held around a single O_APPEND write."""
    path = Path(path) if path is not None else LEDGER_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    row = dict(FIELDS)
    row.update(fields)
    if not row["ts"]:
        row["ts"] = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if row["kind"] not in ("teacher", "gpu"):
        raise ValueError(f"ledger kind must be 'teacher' or 'gpu', got {row['kind']!r}")
    data = (json.dumps(row, ensure_ascii=False) + "\n").encode()
    with open(str(path) + ".lock", "a") as lock:
        # Poll with LOCK_NB: a blocking lock on NFS is retried by the client with a long
        # backoff, which makes contended appends take about a second each.
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.005 + 0.02 * random.random())
        try:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                os.write(fd, data)  # close() flushes to the NFS server (close-to-open)
            finally:
                os.close(fd)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
    return row


def read_ledger(path=None) -> list[dict]:
    path = Path(path) if path is not None else LEDGER_PATH
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def usage_to_tokens(prompt_tokens: int, cached_tokens: int, completion_tokens: int) -> dict:
    """API usage -> ledger token fields. Completion tokens already include reasoning tokens."""
    cached = min(int(cached_tokens or 0), int(prompt_tokens or 0))
    return {"fresh_in": int(prompt_tokens or 0) - cached, "cached_in": cached, "out": int(completion_tokens or 0)}


def teacher_cost(fresh_in: float, cached_in: float, out: float, price: str = "flash") -> float:
    """C_T = p_in * fresh + eta_cache * p_in * cached + p_out * out, in dollars. ``out`` includes reasoning tokens."""
    p_in, p_out = PRICES[price]
    return (p_in * fresh_in + CACHE_FACTOR * p_in * cached_in + p_out * out) / 1e6


def gpu_cost(gpu_hours: float, price_per_hour: float = GPU_PRICE_PER_HOUR) -> float:
    """C_S = GPU-hours * $/GPU-hour."""
    return gpu_hours * price_per_hour


def summarize_ledger(rows: list[dict], run: str | None = None, exclude_phases=("eval",)) -> dict:
    """Totals for one run (or all rows): tokens, requests, GPU-hours and dollar costs. Rows whose
    phase is in ``exclude_phases`` are left out (eval time is not part of C_S)."""
    tot = {"fresh_in": 0, "cached_in": 0, "out": 0, "requests": 0, "gpu_hours": 0.0}
    for r in rows:
        if run is not None and r.get("run") != run:
            continue
        if r.get("phase") in exclude_phases:
            continue
        for k in tot:
            tot[k] += r.get(k) or 0
    tot["C_T_flash"] = teacher_cost(tot["fresh_in"], tot["cached_in"], tot["out"], "flash")
    tot["C_T_frontier"] = teacher_cost(tot["fresh_in"], tot["cached_in"], tot["out"], "frontier")
    tot["C_S"] = gpu_cost(tot["gpu_hours"])
    tot["C_flash"] = tot["C_T_flash"] + tot["C_S"]
    tot["C_frontier"] = tot["C_T_frontier"] + tot["C_S"]
    return tot
