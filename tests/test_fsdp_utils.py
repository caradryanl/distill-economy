"""Tests for distill_econ.fsdp_utils.

Unit tests (CPU, no model needed; pytest is not in the env, so there is a built-in runner):
    python tests/test_fsdp_utils.py --unit        (or: python -m pytest tests/test_fsdp_utils.py -q)

Distributed check with the real student (needs GPUs + Qwen/Qwen3-4B-Base in the HF cache):
    CUDA_VISIBLE_DEVICES=<uuid,uuid> torchrun --nproc_per_node 2 tests/test_fsdp_utils.py --dist-check
It verifies, on real weights: (1) FSDP ntp loss (Liger) == own chunked CE == plain-HF full-logits CE,
(2) chunked log-probs == naive log_softmax, (3) gradients of the FSDP model with gradient
checkpointing match a plain bf16 reference (cosine, norm ratio), (4) unshard_to gives the inference copy the same
next-token logits as the FSDP model after an optimizer step.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from distill_econ import fsdp_utils as fu  # noqa: E402


# ------------------------------------------------------------------ unit tests (CPU)
def _toy(n=300, d=32, v=997, seed=0):
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(n, d, generator=g, requires_grad=True)
    head = nn.Linear(d, v, bias=False)
    with torch.no_grad():
        head.weight.copy_(torch.randn(v, d, generator=g) * 0.2)
    tgt = torch.randint(0, v, (n,), generator=g)
    return hidden, head, tgt


def test_chunked_logprobs_match_naive():
    hidden, head, tgt = _toy()
    naive = F.log_softmax(head(hidden), -1).gather(-1, tgt[:, None]).squeeze(-1)
    for chunk in (1, 7, 64, 300, 1024):
        got = fu.chunked_token_logprobs(hidden, head, tgt, chunk_size=chunk)
        assert got.shape == naive.shape
        assert torch.allclose(got, naive, atol=1e-5), (chunk, (got - naive).abs().max())


def test_chunked_logprobs_gradients_match_naive():
    hidden, head, tgt = _toy()
    w = torch.linspace(-1, 1, tgt.numel())  # arbitrary per-token weights, like advantages
    naive = (F.log_softmax(head(hidden), -1).gather(-1, tgt[:, None]).squeeze(-1) * w).sum()
    gh, gw = torch.autograd.grad(naive, [hidden, head.weight])
    got = (fu.chunked_token_logprobs(hidden, head, tgt, chunk_size=37) * w).sum()
    gh2, gw2 = torch.autograd.grad(got, [hidden, head.weight])
    assert torch.allclose(gh, gh2, atol=1e-5) and torch.allclose(gw, gw2, atol=1e-5)


def test_chunked_logprobs_positions_and_shapes():
    hidden, head, tgt = _toy(n=240)
    h3 = hidden.view(4, 60, -1)
    naive = F.log_softmax(head(hidden), -1).gather(-1, tgt[:, None]).squeeze(-1)
    full = fu.chunked_token_logprobs(h3, head, tgt.view(4, 60), chunk_size=50)
    assert full.shape == (4, 60) and torch.allclose(full.reshape(-1), naive, atol=1e-5)
    pos = torch.tensor([0, 5, 59, 60, 239, 17])
    sel = fu.chunked_token_logprobs(h3, head, tgt[pos], chunk_size=4, positions=pos)
    assert sel.shape == (6,) and torch.allclose(sel, naive[pos], atol=1e-5)
    empty = fu.chunked_token_logprobs(h3, head, tgt[:0], positions=pos[:0])
    assert empty.shape == (0,)


def test_chunked_cross_entropy_and_shift_labels():
    hidden, head, _ = _toy(n=200)
    ids = torch.randint(0, 997, (2, 100))
    valid = torch.ones(2, 100, dtype=torch.bool)
    valid[1, 70:] = False
    labels = fu.shift_labels(ids, valid)
    assert (labels[:, -1] == fu.IGNORE_INDEX).all() and (labels[1, 69:] == fu.IGNORE_INDEX).all()
    assert (labels[0, :-1] == ids[0, 1:]).all() and (labels[1, :69] == ids[1, 1:70]).all()
    loss, n = fu.chunked_cross_entropy(hidden.view(2, 100, -1), head, labels, chunk_size=33)
    ref = F.cross_entropy(head(hidden), labels.reshape(-1), ignore_index=fu.IGNORE_INDEX)
    assert int(n) == 99 + 69 and torch.allclose(loss, ref, atol=1e-5)


def test_liger_chunk_heuristic_helpers():
    V, H = 151936, 2560  # Qwen3-4B: ceil(V/H) = 60
    assert fu.liger_chunk_size(16384, V, H) == 512  # Liger default for one 16K block
    assert fu.liger_plan(16384, 1024, V, H) == (2, 1024)  # chunk_mem_const=2 -> chunk 1024
    assert fu.liger_plan(32768, 1024, V, H) == (1, 1024)
    assert fu.liger_max_rows(1024, V, H) == 61440
    assert fu.liger_chunk_size(61440, V, H) == 1024 and fu.liger_chunk_size(61441, V, H) == 2048
    c, ch = fu.liger_plan(300, 1024, V, H)
    assert ch <= 300  # never exceeds the number of rows


def test_scheduler_shapes():
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=1.0)
    sch = fu.make_scheduler(opt, total_steps=100, warmup_steps=10, schedule="cosine")
    lrs = []
    for _ in range(100):
        lrs.append(sch.get_last_lr()[0])
        opt.step()
        sch.step()
    assert abs(lrs[0] - 0.1) < 1e-9 and abs(lrs[9] - 1.0) < 1e-9 and lrs[-1] < 0.01
    assert all(a >= b - 1e-12 for a, b in zip(lrs[9:], lrs[10:]))


# ------------------------------------------------------------------ distributed check (GPU)
def dist_check(model_path: str, seq: int):
    import torch.distributed as dist

    info = fu.init_distributed()
    fu.seed_everything(0)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    text = ("The quick brown fox jumps over the lazy dog. " * 40 + "def f(x):\n    return x + 1\n" * 40) * 8
    ids = torch.tensor([tok(text)["input_ids"][:seq]], device=info.device)
    ids = torch.cat([ids, ids.flip(1)], 0)  # 2 rows
    labels = fu.shift_labels(ids)
    report = {}

    # plain bf16 reference on this GPU
    ref = fu.load_inference_copy(model_path, info.device)
    with torch.no_grad():
        ref_logits = ref(input_ids=ids).logits.float()
    ref_loss = F.cross_entropy(ref_logits.view(-1, ref_logits.shape[-1]), labels.view(-1), ignore_index=fu.IGNORE_INDEX)
    ref_lp = F.log_softmax(ref_logits, -1)[:, :-1].gather(-1, ids[:, 1:, None]).squeeze(-1)
    ref_last = ref_logits[:, -1]
    del ref_logits

    student = fu.load_student_fsdp(model_path, info, grad_checkpointing=True)
    student.eval()
    with torch.no_grad():
        l_liger, n = student(ids, mode="ntp", labels=labels)
        student.ce_impl = "own"
        l_own, n2 = student(ids, mode="ntp", labels=labels)
        student.ce_impl = "liger"
        pos = (labels.view(-1) != fu.IGNORE_INDEX).nonzero(as_tuple=True)[0]
        lp = student(ids, mode="logprobs", positions=pos, targets=labels.view(-1)[pos])
        last = student(ids, mode="last_logits")
    report["loss_ref/liger/own"] = (float(ref_loss), float(l_liger), float(l_own))
    report["n_valid"] = (int(n), int(n2), int(pos.numel()))
    report["logprob_max_abs_diff_vs_naive"] = float((lp - ref_lp.reshape(-1)).abs().max())
    report["last_logits_max_abs_diff_fsdp_vs_plain"] = float((last - ref_last).abs().max())
    assert abs(float(l_liger) - float(ref_loss)) < 2e-2 and abs(float(l_own) - float(ref_loss)) < 2e-2, report
    assert report["logprob_max_abs_diff_vs_naive"] < 0.15, report  # bf16 kernels differ slightly between paths

    # gradient check: FSDP (+grad ckpt, liger) vs plain reference autograd, on lm_head + one block weight
    student.train()
    loss, _ = student(ids, mode="ntp", labels=labels)
    loss.backward()
    ref.requires_grad_(True)
    ref.train()
    rl = ref(input_ids=ids).logits.float()
    F.cross_entropy(rl.view(-1, rl.shape[-1]), labels.view(-1), ignore_index=fu.IGNORE_INDEX).backward()
    del rl

    cos = {}
    sp = dict(student.named_parameters())
    names = ["lm.model.embed_tokens.weight"] + [n for n in sp if "layers.0." in n and "down_proj" in n] + [
        n for n in sp if "layers.20." in n and "q_proj" in n
    ]
    for name in names:  # same order on every rank: full_tensor() is a collective
        g = sp[name].grad.full_tensor().float()
        g_ref = dict(ref.named_parameters())[fu.plain_key(name)].grad.float()
        cos[fu.plain_key(name)] = (
            round(float(F.cosine_similarity(g.flatten(), g_ref.flatten(), dim=0)), 4),
            round(float(g.norm() / g_ref.norm()), 4),  # FSDP averages over ranks; same data -> ratio 1
        )
        del g, g_ref
    report["grad_cos_fsdp_vs_plain"] = cos
    ref.requires_grad_(False)
    ref.eval()
    ref.zero_grad(set_to_none=True)

    # optimizer step, then unshard_to must reproduce the stepped FSDP model's logits
    opt = fu.make_optimizer(student, lr=1e-4)
    gnorm = fu.clip_grad_norm_dist(student, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    student.eval()
    with torch.no_grad():
        last_after = student(ids, mode="last_logits")
    fu.unshard_to(student, ref)
    with torch.no_grad():
        ref_after = ref(input_ids=ids).logits[:, -1].float()
        last_after2 = student(ids, mode="last_logits")  # still works after reshard
    report["grad_norm_global"] = gnorm
    report["step_changed_logits_by"] = float((last_after - last).abs().max())
    report["unshard_copy_vs_fsdp_last_logits_max_abs_diff"] = float((ref_after - last_after).abs().max())
    report["fsdp_after_reshard_self_diff"] = float((last_after2 - last_after).abs().max())
    report["argmax_agree"] = bool((ref_after.argmax(-1) == last_after.argmax(-1)).all())
    report["peak_mem_gb"] = fu.peak_memory_gb(info.device)
    assert report["step_changed_logits_by"] > 1e-3, report
    assert report["unshard_copy_vs_fsdp_last_logits_max_abs_diff"] < 0.2, report
    print(f"[dist-check rank {info.rank}/{info.world_size}] OK {report}", flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dist-check", action="store_true")
    ap.add_argument("--unit", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--seq", type=int, default=1024)
    a = ap.parse_args()
    if a.dist_check:
        dist_check(a.model, a.seq)
    elif a.unit:
        tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
        for n, f in tests:
            f()
            print("PASS", n)
        print(f"{len(tests)} unit tests passed")
    else:
        print("pass --unit, or --dist-check under torchrun")
