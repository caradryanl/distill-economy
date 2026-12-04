"""FSDP2 training utilities shared by the Alg-1 (NTP) and GRPO trainers.

Design notes (verified against the installed torch / liger-kernel, see docs/DECISIONS.md A2):

* The student is wrapped in :class:`Student`, and FSDP2 ``fully_shard`` is applied to every
  transformer block and then to the wrapper (the root).  All loss maths that touches
  ``lm_head.weight`` runs *inside* ``Student.forward`` so the root parameter group (embeddings,
  final norm, lm_head) is guaranteed to be all-gathered when it is used.  Never call
  ``student.lm.model(...)`` or ``student.lm.lm_head`` directly from outside: sub-module calls
  bypass the root FSDP hook and would see sharded (1/N-row) weights.
* Master weights are fp32 (sharded DTensors); compute is bf16 through ``MixedPrecisionPolicy``.
* Gradient checkpointing is done by :class:`CheckpointedBlock` (checkpoint *inside* the FSDP
  module), not by ``lm.gradient_checkpointing_enable()``.  The HF layer base class checkpoints
  ``nn.Module.__call__`` itself, which puts the FSDP hooks inside the checkpointed function; the
  first (no-grad) pass then registers no pre-backward hook and every block is all-gathered a third
  time during recomputation.  FSDP2 documents the hook-outside arrangement used here.
* Qwen3-4B(-Base) ties ``lm_head.weight`` to ``model.embed_tokens.weight``; both live in the root
  parameter group as one tensor.
* Every function marked *collective* must be called by all ranks at the same point.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
import socket
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint

IGNORE_INDEX = -100
DEFAULT_CHUNK = 1024


# --------------------------------------------------------------------------------------
# distributed setup
# --------------------------------------------------------------------------------------
@dataclass
class DistInfo:
    rank: int
    world_size: int
    local_rank: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def init_distributed() -> DistInfo:
    """Initialise the default process group.  Works under ``torchrun`` (1..N ranks) and also as a
    plain ``python`` process (single rank), because FSDP2 needs a process group even for N=1."""
    if "RANK" not in os.environ:  # plain python: one rank
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("LOCAL_RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(_free_port()))
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    n_visible = torch.cuda.device_count()
    if n_visible < 1:
        raise RuntimeError("no CUDA device visible")
    if local_rank >= n_visible:
        raise RuntimeError(
            f"local rank {local_rank} but only {n_visible} GPUs visible; set CUDA_VISIBLE_DEVICES "
            "to exactly the GPUs for this job (one per rank)"
        )
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group("nccl", device_id=device)
    return DistInfo(rank=rank, world_size=world, local_rank=local_rank, device=device)


def seed_everything(seed: int, rank: int = 0) -> None:
    """Deterministic seeding.  Model init / data order must use the *same* seed on every rank, so
    only the sampling RNGs are offset by rank (pass rank=0 to keep ranks identical)."""
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    torch.cuda.manual_seed_all(seed + rank)


def all_reduce_scalar(value: float, device: torch.device, op: str = "mean") -> float:
    """Collective.  Reduce a python float over ranks (mean / sum / max)."""
    t = torch.tensor([float(value)], device=device, dtype=torch.float64)
    if op == "max":
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
    else:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        if op == "mean":
            t /= dist.get_world_size()
    return float(t.item())


# --------------------------------------------------------------------------------------
# chunked log-probs / cross-entropy
# --------------------------------------------------------------------------------------
def _chunk_logprob(h: torch.Tensor, weight: torch.Tensor, bias, tgt: torch.Tensor) -> torch.Tensor:
    logits = F.linear(h.to(weight.dtype), weight, bias).float()  # [n, V] in fp32 for a stable softmax
    return logits.gather(-1, tgt[:, None]).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def chunked_token_logprobs(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    target_ids: torch.Tensor,
    chunk_size: int = DEFAULT_CHUNK,
    positions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """log p(target | context) per position without materialising full-sequence logits.

    hidden      [..., D] final hidden states (any leading shape; flattened internally).
    lm_head     the output projection (``nn.Linear``-like: ``.weight`` [V, D], optional ``.bias``).
    target_ids  if ``positions`` is None: same leading shape as ``hidden`` (target for each position);
                else [K] targets for the selected positions.
    positions   optional LongTensor [K] of indices into the *flattened* leading dims of ``hidden``;
                only those positions are projected to the vocabulary.
    Returns fp32 log-probs, shape = leading shape of ``hidden`` (or [K] when ``positions`` is given).

    At most ``chunk_size`` rows of [chunk, V] logits exist at any time, in forward *and* backward:
    when gradients are needed each chunk is wrapped in ``torch.utils.checkpoint`` so its logits are
    recomputed (and freed again) during the backward pass.
    """
    weight = lm_head.weight
    bias = getattr(lm_head, "bias", None)
    lead_shape = hidden.shape[:-1]
    h = hidden.reshape(-1, hidden.shape[-1])
    if positions is not None:
        h = h.index_select(0, positions)
        out_shape = positions.shape
    else:
        out_shape = lead_shape
    tgt = target_ids.reshape(-1)
    if tgt.shape[0] != h.shape[0]:
        raise ValueError(f"{tgt.shape[0]} targets for {h.shape[0]} scored positions")
    needs_grad = torch.is_grad_enabled() and (h.requires_grad or weight.requires_grad)
    outs = []
    for s in range(0, h.shape[0], chunk_size):
        hc, tc = h[s : s + chunk_size], tgt[s : s + chunk_size]
        if needs_grad:
            outs.append(checkpoint(_chunk_logprob, hc, weight, bias, tc, use_reentrant=False))
        else:
            outs.append(_chunk_logprob(hc, weight, bias, tc))
    if not outs:
        return h.new_zeros(out_shape, dtype=torch.float32)
    return torch.cat(outs).reshape(out_shape)


def chunked_cross_entropy(
    hidden: torch.Tensor, lm_head: nn.Module, labels: torch.Tensor, chunk_size: int = DEFAULT_CHUNK
) -> tuple[torch.Tensor, torch.Tensor]:
    """Own chunked mean CE (reference / fallback for Liger).  Returns (mean loss, n valid tokens)."""
    flat = labels.reshape(-1)
    pos = (flat != IGNORE_INDEX).nonzero(as_tuple=True)[0]
    if pos.numel() == 0:
        return hidden.sum() * 0.0, pos.new_zeros(())
    lp = chunked_token_logprobs(hidden, lm_head, flat[pos], chunk_size=chunk_size, positions=pos)
    return -lp.mean(), torch.tensor(pos.numel(), device=hidden.device)


def liger_cross_entropy(
    hidden: torch.Tensor, lm_head: nn.Module, labels: torch.Tensor, chunk_size: int = DEFAULT_CHUNK
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean CE through Liger-Kernel's fused linear + cross-entropy.  Returns (loss, n valid tokens).

    Liger never builds the full [T, V] logits: it projects and scores the sequence in chunks
    (softmax in fp32 inside the Triton kernel) and writes the hidden / weight gradients directly.
    liger-kernel 0.8.5 has no ``chunk_size`` argument; the chunk length is
    ``next_pow2(ceil(BT / ceil(V / (chunk_mem_const * H))))`` and ``chunk_mem_const`` is the only
    knob.  ``liger_plan`` picks the ``chunk_mem_const`` whose chunk is the largest one that does not
    exceed ``chunk_size`` (for a 16,384-token block of Qwen3-4B: chunk_mem_const=2 -> exactly 1024),
    and if even chunk_mem_const=1 would exceed it the rows are split over several calls.
    """
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

    weight = lm_head.weight
    bias = getattr(lm_head, "bias", None)
    h = hidden.reshape(-1, hidden.shape[-1]).to(weight.dtype)
    y = labels.reshape(-1)
    n_valid = (y != IGNORE_INDEX).sum()
    if n_valid.item() == 0:
        return hidden.sum() * 0.0, n_valid
    V, H = weight.shape
    max_rows = liger_max_rows(chunk_size, V, H)
    if h.shape[0] <= max_rows:
        c, _ = liger_plan(h.shape[0], chunk_size, V, H)
        loss = liger_fused_linear_cross_entropy(
            h, weight, y, bias=bias, ignore_index=IGNORE_INDEX, reduction="mean",
            accum_dtype=torch.float32, chunk_mem_const=c,
        )
        return loss.float(), n_valid
    total = None
    for s in range(0, h.shape[0], max_rows):
        ys = y[s : s + max_rows]
        if not (ys != IGNORE_INDEX).any():
            continue
        c, _ = liger_plan(ys.shape[0], chunk_size, V, H)
        part = liger_fused_linear_cross_entropy(
            h[s : s + max_rows], weight, ys, bias=bias, ignore_index=IGNORE_INDEX, reduction="sum",
            accum_dtype=torch.float32, chunk_mem_const=c,
        )
        total = part if total is None else total + part
    return total.float() / n_valid, n_valid


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def liger_chunk_size(n_rows: int, vocab: int, hidden: int, chunk_mem_const: int = 1) -> int:
    """Chunk length (rows of logits alive at once) that liger-kernel 0.8.5 uses for ``n_rows``
    positions; mirrors ``fused_linear_cross_entropy_forward``."""
    inc = _cdiv(vocab, chunk_mem_const * hidden)
    c = _cdiv(n_rows, inc)
    return min(1 << (c - 1).bit_length(), n_rows)


def liger_plan(n_rows: int, chunk_size: int, vocab: int, hidden: int) -> tuple[int, int]:
    """(chunk_mem_const, resulting chunk) with the largest chunk <= ``chunk_size``; falls back to
    chunk_mem_const=1 (the smallest chunk Liger offers) if none fits."""
    best = (1, liger_chunk_size(n_rows, vocab, hidden, 1))
    for c in range(2, _cdiv(vocab, hidden) + 1):
        ch = liger_chunk_size(n_rows, vocab, hidden, c)
        if ch > chunk_size:
            break
        if ch > best[1]:
            best = (c, ch)
    return best


def liger_max_rows(chunk_size: int, vocab: int, hidden: int) -> int:
    """Largest number of rows per Liger call whose chunk_mem_const=1 chunk is <= ``chunk_size``."""
    return chunk_size * _cdiv(vocab, hidden)


# --------------------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------------------
class CheckpointedBlock(nn.Module):
    """Activation checkpointing for one transformer block, placed *under* the FSDP hooks: FSDP
    all-gathers the block in its pre-forward / pre-backward hooks and the recomputation below runs
    with the parameters already unsharded."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.block = block

    def forward(self, hidden_states, **kwargs):
        if self.training and torch.is_grad_enabled() and hidden_states.requires_grad:
            return checkpoint(self.block, hidden_states, use_reentrant=False, **kwargs)
        return self.block(hidden_states, **kwargs)


_BLOCK_KEY = re.compile(r"(layers\.\d+)\.block\.")


def plain_key(name: str) -> str:
    """Student parameter name -> plain HF name (drops the ``lm.`` prefix and the ``.block.`` level
    that :class:`CheckpointedBlock` adds)."""
    if name.startswith("lm."):
        name = name[3:]
    return _BLOCK_KEY.sub(r"\1.", name)


class Student(nn.Module):
    """Root module for FSDP2.  ``forward`` is the only entry point (see module docstring)."""

    def __init__(self, lm: nn.Module, chunk_size: int = DEFAULT_CHUNK, ce_impl: str = "liger"):
        super().__init__()
        self.lm = lm
        self.chunk_size = chunk_size
        self.ce_impl = ce_impl

    def hidden_states(self, input_ids, attention_mask=None, position_ids=None) -> torch.Tensor:
        out = self.lm.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                            use_cache=False)
        return out.last_hidden_state

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        *,
        mode: str = "ntp",
        labels: Optional[torch.Tensor] = None,
        positions: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
    ):
        """mode="ntp":      labels [B, T] already aligned to the *input* positions (labels[b, t] is the
                            token to predict at position t, IGNORE_INDEX to skip; see ``shift_labels``).
                            Returns (mean CE, n valid tokens).
        mode="logprobs":    positions [K] index into the flattened [B*T] positions, targets [K].
                            Returns fp32 log-probs [K].
        mode="last_logits": fp32 logits of the last position of every row, [B, V] (tests / debugging).
        """
        hidden = self.hidden_states(input_ids, attention_mask)
        head = self.lm.lm_head
        if mode == "ntp":
            if self.ce_impl == "liger":
                return liger_cross_entropy(hidden, head, labels, self.chunk_size)
            return chunked_cross_entropy(hidden, head, labels, self.chunk_size)
        if mode == "logprobs":
            return chunked_token_logprobs(hidden, head, targets, self.chunk_size, positions=positions)
        if mode == "last_logits":
            return F.linear(hidden[:, -1].to(head.weight.dtype), head.weight, getattr(head, "bias", None)).float()
        raise ValueError(mode)


def shift_labels(input_ids: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Next-token labels aligned to input positions: labels[:, t] = input_ids[:, t+1]; the last
    position (and every position whose *target* is not ``valid``) is IGNORE_INDEX."""
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    labels[:, :-1] = input_ids[:, 1:]
    if valid is not None:
        tgt_valid = torch.zeros_like(valid, dtype=torch.bool)
        tgt_valid[:, :-1] = valid[:, 1:].bool()
        labels[~tgt_valid] = IGNORE_INDEX
    return labels


def load_student_fsdp(
    model_path: str,
    info: DistInfo,
    *,
    grad_checkpointing: bool = True,
    compute_dtype: torch.dtype = torch.bfloat16,
    chunk_size: int = DEFAULT_CHUNK,
    ce_impl: str = "liger",
    attn_implementation: Optional[str] = None,
    root_cls: Optional[type] = None,
) -> Student:
    """Load the causal LM with fp32 master weights and apply FSDP2 ``fully_shard`` to each
    transformer block and to the root.  Collective (every rank must call it)."""
    from transformers import AutoModelForCausalLM

    kwargs = {}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    lm = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32, **kwargs)
    lm.config.use_cache = False
    if grad_checkpointing:
        for i in range(len(lm.model.layers)):
            lm.model.layers[i] = CheckpointedBlock(lm.model.layers[i])
    # root_cls: a Student subclass with its own forward (e.g. the reward-model backbone in rm.py)
    student = (root_cls or Student)(lm, chunk_size=chunk_size, ce_impl=ce_impl).to(info.device)
    mp = MixedPrecisionPolicy(param_dtype=compute_dtype, reduce_dtype=torch.float32)
    for block in lm.model.layers:
        fully_shard(block, mp_policy=mp)
    fully_shard(student, mp_policy=mp)
    student.train()
    return student


def load_inference_copy(model_path: str, device, dtype: torch.dtype = torch.bfloat16) -> nn.Module:
    """A plain (unsharded) eval-mode HF model, e.g. the rollout copy, the frozen KL reference, or
    the save target of :func:`save_checkpoint`."""
    from transformers import AutoModelForCausalLM

    lm = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
    lm.eval()
    lm.requires_grad_(False)
    return lm


def fsdp_modules(student: nn.Module) -> list[FSDPModule]:
    return [m for m in student.modules() if isinstance(m, FSDPModule)]


@torch.no_grad()
def unshard_to(student: Student, inference_model: Optional[nn.Module]) -> None:
    """Collective.  Copy the current full weights of the FSDP student into ``inference_model`` (a
    plain HF causal LM, any device / dtype), then reshard.  Ranks that pass ``None`` still take part
    in the all-gathers (required) but copy nothing.

    Works one FSDP parameter group at a time, so at most one group is unsharded at once."""
    dst = dict(inference_model.named_parameters()) if inference_model is not None else None
    seen = set()
    owner: dict[str, nn.Module] = {}
    mods = fsdp_modules(student)
    # A parameter belongs to the innermost FSDP module that contains it (blocks before the root).
    for m in sorted(mods, key=lambda m: -sum(1 for _ in m.modules())):  # root first, overwritten by blocks
        pref = _module_prefix(student, m)
        for n, _ in m.named_parameters():
            owner[pref + n] = m
    for m in mods:
        m.unshard()
        if dst is not None:
            pref = _module_prefix(student, m)
            for n, p in m.named_parameters():
                full = pref + n
                if owner[full] is not m or full in seen:
                    continue
                key = plain_key(full)
                d = dst[key]
                if d.shape != p.shape:
                    raise RuntimeError(f"{key}: unsharded {tuple(p.shape)} vs target {tuple(d.shape)}")
                d.copy_(p.detach().to(device=d.device, dtype=d.dtype))
                seen.add(full)
        m.reshard()
    if dst is not None:
        missing = set(dst) - {plain_key(k) for k in seen}
        if missing:
            raise RuntimeError(f"unshard_to did not fill {len(missing)} params, e.g. {sorted(missing)[:3]}")


def _module_prefix(root: nn.Module, target: nn.Module) -> str:
    for name, m in root.named_modules():
        if m is target:
            return name + "." if name else ""
    raise KeyError("module not under root")


def save_checkpoint(student: Student, tokenizer, out_dir: str, info: DistInfo, base_model_path: str) -> None:
    """Collective.  Rank 0 writes a normal HF checkpoint (bf16 safetensors + config + tokenizer)
    that ``AutoModelForCausalLM.from_pretrained`` and vLLM can load."""
    target = None
    if info.is_main:
        from transformers import AutoModelForCausalLM

        target = AutoModelForCausalLM.from_pretrained(base_model_path, dtype=torch.bfloat16)  # CPU
        target.requires_grad_(False)
    unshard_to(student, target)
    if info.is_main:
        os.makedirs(out_dir, exist_ok=True)
        target.save_pretrained(out_dir, safe_serialization=True)
        if tokenizer is not None:
            tokenizer.save_pretrained(out_dir)
        del target
    dist.barrier()


# --------------------------------------------------------------------------------------
# optimisation
# --------------------------------------------------------------------------------------
def make_optimizer(student: nn.Module, lr: float = 2e-5, weight_decay: float = 0.0, betas=(0.9, 0.999)):
    """AdamW over the (sharded, fp32) parameters.  Call after ``load_student_fsdp``."""
    params = [p for p in student.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, betas=betas, eps=1e-8, weight_decay=weight_decay)


def make_scheduler(optimizer, total_steps: int, warmup_steps: int = 0, schedule: str = "cosine", min_ratio: float = 0.0):
    """Linear warmup, then ``cosine`` decay to ``min_ratio`` or ``constant``."""

    def fn(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if schedule == "constant":
            return 1.0
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fn)


def _local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if isinstance(t, DTensor) else t


def clip_grad_norm_dist(student: nn.Module, max_norm: float) -> float:
    """Collective.  Global-norm gradient clipping for sharded gradients.  In FSDP2 each rank holds
    only its dim-0 shard of every gradient (a DTensor), so the squared norms of the local shards
    are summed over ranks before scaling.  Returns the global (pre-clip) norm."""
    grads = [_local(p.grad) for p in student.parameters() if p.grad is not None]
    device = grads[0].device if grads else torch.device("cuda")
    sq = torch.zeros((), device=device, dtype=torch.float64)
    for g in grads:
        sq += g.detach().double().pow(2).sum()
    dist.all_reduce(sq, op=dist.ReduceOp.SUM)
    norm = float(sq.sqrt().item())
    if max_norm is not None and max_norm > 0 and math.isfinite(norm) and norm > max_norm:
        coef = max_norm / (norm + 1e-6)
        for g in grads:
            g.mul_(coef)
    return norm


def peak_memory_gb(device) -> float:
    return torch.cuda.max_memory_allocated(device) / 2**30


def write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
