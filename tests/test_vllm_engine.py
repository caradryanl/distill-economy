"""Real-model checks for distill_econ.vllm_engine.StudentEngine.

    python tests/test_vllm_engine.py --gpu <uuid> reload      # reload correctness + timings
    python tests/test_vllm_engine.py --gpu <uuid> throughput  # 128 x 6.5K-token prompts, 512 new tokens
    python tests/test_vllm_engine.py --gpu <uuid> coloc       # same, next to a 55 GiB tenant on the GPU
    python tests/test_vllm_engine.py --gpu <uuid> rollout --model Qwen/Qwen3-4B   # 16 tasks x 8, GRPO settings

Needs one free GPU and both Qwen3-4B checkpoints in $HF_HOME.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from distill_econ.vllm_engine import EOT_ID, IM_END_ID, StudentEngine  # noqa: E402

BASE, INSTRUCT = "Qwen/Qwen3-4B-Base", "Qwen/Qwen3-4B"


def snap(repo: str) -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, local_files_only=True)


def fixed_prompts(tok) -> list[list[int]]:
    texts = [
        "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n",
        "<|im_start|>user\nWrite a haiku about autumn rain.<|im_end|>\n<|im_start|>assistant\n",
        "The three laws of thermodynamics are",
        "<|im_start|>user\nList three prime numbers greater than 100.<|im_end|>\n<|im_start|>assistant\n",
    ]
    return [tok.encode(t, add_special_tokens=False) for t in texts]


def greedy(eng, prompts, n=64):
    return eng.generate(prompts, n, 0.0, 1.0, 0, seed=0)


def cmd_reload(a) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    prompts = fixed_prompts(tok)
    base_dir, inst_dir = snap(BASE), snap(INSTRUCT)
    res = {}

    ref = StudentEngine(INSTRUCT, a.gpu, kv_cache_gb=a.kv, log_path=a.log)
    res["cold_start_s_instruct"] = round(ref.start_wall_s, 1)
    want_inst = greedy(ref, prompts)
    ref.close()

    eng = StudentEngine(BASE, a.gpu, kv_cache_gb=a.kv, log_path=a.log)
    res["cold_start_s_base"] = round(eng.start_wall_s, 1)
    res["engine_load_s_base"] = round(eng.info["load_s"], 1)
    res["mem_after_start"] = eng.gpu_memory()
    out_base = greedy(eng, prompts)
    out_base2 = greedy(eng, prompts)  # second call is served from the prefix cache
    assert out_base == out_base2, "greedy output not reproducible on the same weights"

    res["reload_s_nfs_instruct"] = round(eng.reload(inst_dir), 1)
    out_inst = greedy(eng, prompts)  # same prompts: a stale prefix cache would reproduce out_base
    assert out_inst == want_inst, "after reload the engine does not match a fresh engine on the new weights"
    assert out_inst != out_base, "outputs did not change after reload"
    res["reload_s_nfs_base"] = round(eng.reload(base_dir), 1)
    assert greedy(eng, prompts) == out_base, "reloading the original weights did not restore the original outputs"

    shm = f"/dev/shm/stueng_test_{os.getpid()}"
    try:
        t0 = time.time()
        shutil.copytree(inst_dir, shm, symlinks=False)
        res["copy_to_shm_s"] = round(time.time() - t0, 1)
        res["reload_s_shm_instruct"] = round(eng.reload(shm), 1)
        assert greedy(eng, prompts) == want_inst
        res["reload_s_shm_again"] = round(eng.reload(shm), 1)
    finally:
        shutil.rmtree(shm, ignore_errors=True)
    res["mem_after_reloads"] = eng.gpu_memory()

    # stop-token contract
    im = greedy(eng, [tok.encode("<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False)], 256)[0]
    assert im[1] is True and IM_END_ID not in im[0] and EOT_ID not in im[0], im
    cut = greedy(eng, prompts[:1], 3)[0]
    assert cut[1] is False and len(cut[0]) == 3, cut
    # sampling is reproducible for a fixed seed and differs across seeds
    s1 = eng.generate(prompts, 48, 1.0, 1.0, 0, seed=7)
    s2 = eng.generate(prompts, 48, 1.0, 1.0, 0, seed=7)
    s3 = eng.generate(prompts, 48, 1.0, 1.0, 0, seed=8)
    assert s1 == s2 and s1 != s3
    res["stats"] = eng.stats()
    eng.close()
    res["decoded_instruct_first"] = tok.decode(want_inst[0][0])[:160]
    res["decoded_base_first"] = tok.decode(out_base[0][0])[:160]
    print(json.dumps(res, indent=1))
    print("RELOAD OK")


def long_prompts(n=128, prefix=4500, total=6500, seed=0):
    rng = random.Random(seed)
    common = [rng.randrange(1000, 100000) for _ in range(prefix)]
    return [common + [rng.randrange(1000, 100000) for _ in range(total - prefix)] for _ in range(n)]


def run_throughput(a, tag: str) -> dict:
    eng = StudentEngine(a.model, a.gpu, kv_cache_gb=a.kv, log_path=a.log)
    prompts = long_prompts()
    t0 = time.time()
    out = eng.generate(prompts, 512, 1.0, 1.0, 0, seed=1)
    dt = time.time() - t0
    n = sum(len(i) for i, _ in out)
    res = {"tag": tag, "kv_cache_gb": a.kv, "wall_s": round(dt, 1), "new_tokens": n, "total_tok_s": round(n / dt, 1),
           "per_stream_tok_s": round(n / dt / len(prompts), 2), "ended_im_end": sum(e for _, e in out),
           "mem": eng.gpu_memory(), "cold_start_s": round(eng.start_wall_s, 1)}
    # second pass: every prompt prefix is now cached
    t0 = time.time()
    out = eng.generate(prompts, 512, 1.0, 1.0, 0, seed=2)
    dt = time.time() - t0
    n = sum(len(i) for i, _ in out)
    res["second_pass"] = {"wall_s": round(dt, 1), "total_tok_s": round(n / dt, 1)}
    eng.close()
    return res


def cmd_throughput(a) -> None:
    print(json.dumps(run_throughput(a, "alone"), indent=1))


def cmd_coloc(a) -> None:
    """Hold `--tenant-gb` GiB on the same GPU in another process, then start and use the engine."""
    code = ("import torch,sys,time; x=torch.empty(int(float(sys.argv[1])*2**30), dtype=torch.uint8, device='cuda');"
            "x.fill_(1); print('held', flush=True); sys.stdin.read()")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu)
    tenant = subprocess.Popen([sys.executable, "-c", code, str(a.tenant_gb)], env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, text=True)
    try:
        assert tenant.stdout.readline().strip() == "held"
        res = run_throughput(a, f"next to a {a.tenant_gb} GiB tenant")
        print(json.dumps(res, indent=1))
    finally:
        tenant.stdin.close()
        tenant.wait(timeout=60)


def cmd_rollout(a) -> None:
    from transformers import AutoTokenizer

    from distill_econ.bfcl_env import load_split, load_tasks
    from distill_econ.student import RolloutCfg, rollout, rollout_metrics

    tok = AutoTokenizer.from_pretrained(a.model)
    tasks = load_tasks()
    train = load_split()["train"]
    ids = train[:: len(train) // 16][:16]
    eng = StudentEngine(a.model, a.gpu, kv_cache_gb=a.kv, log_path=a.log)
    cfg = RolloutCfg(max_new_tokens=512, temperature=1.0, top_p=1.0, top_k=0, max_steps_per_turn=10,
                     max_ctx_tokens=16000, seed=0)
    t0 = time.time()
    eps = rollout([(tasks[i], (k, g)) for k, i in enumerate(ids) for g in range(8)], eng, tok, cfg)
    dt = time.time() - t0
    recs = [e.record(a.model) for e in eps]
    m = rollout_metrics(recs, tasks)
    st = eng.stats()
    eng.close()
    steps = [s for r in recs for t in r["turns"] for s in t["steps"]]
    res = {"model": a.model, "episodes": len(eps), "wall_s": round(dt, 1), "gen_tokens": st["completion_tokens"],
           "prompt_tokens": st["prompt_tokens"], "generate_calls": st["generate_calls"],
           "gen_tok_s": round(st["completion_tokens"] / dt, 1),
           "steps": len(steps), "steps_ended_with_im_end": sum(s["ended"] for s in steps),
           "quit_reasons": {str(q): sum(1 for r in recs if r["quit_reason"] == q) for q in {r["quit_reason"] for r in recs}},
           "metrics": m}
    print(json.dumps(res, indent=1))
    for r in recs[:2]:
        print("----", r["task_id"], "steps", r["n_steps"], "valid", r["eval"]["valid"])
        print(repr(r["turns"][0]["steps"][0]["raw"][:500]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["reload", "throughput", "coloc", "rollout"])
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--kv", type=float, default=24)
    ap.add_argument("--tenant-gb", type=float, default=55)
    ap.add_argument("--log", default=None)
    a = ap.parse_args()
    {"reload": cmd_reload, "throughput": cmd_throughput, "coloc": cmd_coloc, "rollout": cmd_rollout}[a.cmd](a)
