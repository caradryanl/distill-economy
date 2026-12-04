"""Evaluate a student checkpoint on a BFCL split through a vLLM server (TP=1, BF16).

    python -m distill_econ.evaluate --model <hf id or checkpoint dir> --name <run name> \
        --split test [--samples 1] [--temperature 0.6] [--gpu <uuid>] [--port 8101]

Writes runs/<name>/eval_<split>[_<tag>].json and the rollouts next to it.
Eval GPU time goes to the ledger with phase "eval" (excluded from C_S).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("DISTILL_ROOT", Path(__file__).resolve().parents[1]))


def start_vllm(model: str, port: int, gpu: str, log_path: Path, max_model_len: int = 32768) -> subprocess.Popen:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = gpu
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model, "--served-model-name", "student",
        "--host", "127.0.0.1", "--port", str(port),
        "--dtype", "bfloat16", "--tensor-parallel-size", "1",
        "--max-model-len", str(max_model_len),
        "--gpu-memory-utilization", "0.85",
        "--enable-prefix-caching", "--max-num-seqs", "256",
    ]
    log = open(log_path, "w")
    return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def wait_ready(port: int, proc: subprocess.Popen, timeout: float = 1200) -> None:
    import httpx

    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode} during startup")
        try:
            if httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=5).status_code == 200:
                return
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError("vLLM did not become ready")


def stop_vllm(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=60)
        except Exception:
            os.killpg(proc.pid, signal.SIGKILL)


def run_eval(base_url: str, tok, split: str, samples: int, temperature: float, top_p: float, top_k: int,
             max_new_tokens: int, seed: int, concurrency: int, limit: int | None = None):
    from .bfcl_env import load_split, load_tasks
    from .student import RolloutCfg, VLLMGenerator, pass_at_k, rollout, rollout_metrics

    tasks = load_tasks()
    ids = load_split()[split]
    if limit:
        ids = ids[:limit]
    gen = VLLMGenerator(base_url, "student", tok, concurrency=concurrency)
    records = []
    t0 = time.time()
    for s in range(samples):
        cfg = RolloutCfg(max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, top_k=top_k,
                         max_steps_per_turn=20, seed=seed + s)
        eps = rollout([(tasks[i], (s,)) for i in ids], gen, tok, cfg)
        records += [ep.record("student", attempt=s) for ep in eps]
    wall = time.time() - t0
    m = rollout_metrics(records, tasks)
    m.update(
        split=split, samples=samples, temperature=temperature, top_p=top_p, top_k=top_k, seed=seed,
        wall_s=round(wall, 1), completion_tokens=gen.completion_tokens,
        # per-request decode speed (what a single stream sees) and aggregate server throughput
        avg_tok_per_s_per_request=round(gen.completion_tokens / max(gen.gen_seconds, 1e-9), 1),
        throughput_tok_per_s=round(gen.completion_tokens / max(wall, 1e-9), 1),
    )
    if samples > 1:
        m["pass_at_k"] = pass_at_k(records)
        m["k"] = samples
    return m, records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="test", choices=["test", "val", "train"])
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--gpu", default=os.environ.get("DISTILL_GPU_UUIDS", "0").split(",")[-1])
    ap.add_argument("--port", type=int, default=8101)
    ap.add_argument("--tag", default="")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--tokenizer", default=None, help="defaults to --model")
    ap.add_argument("--out-root", default=str(ROOT / "runs"), help="results go to <out-root>/<name>/")
    ap.add_argument("--ledger", default=str(ROOT / "runs" / "ledger.jsonl"), help="'' to skip the ledger line")
    a = ap.parse_args()

    from transformers import AutoTokenizer

    from .ledger import append_ledger

    out = Path(a.out_root) / a.name
    out.mkdir(parents=True, exist_ok=True)
    suffix = a.split + (f"_{a.tag}" if a.tag else "")
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model)
    t0 = time.time()
    proc = start_vllm(a.model, a.port, a.gpu, out / f"vllm_{suffix}.log")
    try:
        wait_ready(a.port, proc)
        m, records = run_eval(f"http://127.0.0.1:{a.port}/v1", tok, a.split, a.samples, a.temperature, a.top_p,
                              a.top_k, a.max_new_tokens, a.seed, a.concurrency, a.limit)
    finally:
        stop_vllm(proc)
    wall = time.time() - t0
    m["model"] = a.model
    (out / f"eval_{suffix}.json").write_text(json.dumps(m, indent=2))
    with open(out / f"rollouts_{suffix}.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if a.ledger:
        append_ledger(a.ledger, run=a.name, kind="gpu", phase="eval",
                      gpu_hours=wall / 3600, n_gpus=1, wall_s=wall, note=f"eval {suffix}")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
