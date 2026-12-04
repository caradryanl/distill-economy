"""Persistent vLLM student engine with hot weight reload.

`StudentEngine` runs `vllm.LLM` (TP=1, bf16, prefix caching) in its own child
process on one GPU and exposes the same `generate` contract as
`student.HFGenerator`, plus `reload(weights_dir)` to swap in new weights in
place (GRPO: one reload per step instead of an engine restart).

The child is a separate interpreter (`python -m distill_econ.vllm_engine
--serve`), not a fork: the parent is usually a torchrun rank that already owns
a CUDA context and a process group on the same GPU. The child gets its own
CUDA_VISIBLE_DEVICES and none of the parent's distributed variables. Requests
and replies travel over an authenticated unix socket; the child exits when the
socket closes and is killed by the kernel if the parent dies.

Reload semantics (vllm 0.34.0, read from the installed source):
  * `GPUWorker.reload_weights(weights_path=..., is_checkpoint_format=True)`
    re-reads a HF checkpoint directory through the model loader and runs the
    model's own `load_weights`, i.e. the same name mapping / tied-embedding
    handling as a cold start. `is_checkpoint_format=False` is only for tensors
    already in vLLM's internal ("kernel") layout.
  * It does not touch the scheduler: cached prefix blocks computed with the
    old weights stay valid-looking. `reload()` therefore always calls
    `LLM.reset_prefix_cache()` afterwards.
"""
from __future__ import annotations

import os
import pickle
import secrets
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from multiprocessing.connection import Client, Listener

IM_END_ID = 151645  # <|im_end|>
EOT_ID = 151643  # <|endoftext|>

# Variables a torchrun rank carries that must not reach the engine process.
_DIST_ENV_PREFIXES = ("TORCHELASTIC_", "PET_", "OMPI_", "PMI_", "SLURM_STEP")
_DIST_ENV_NAMES = {
    "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK", "ROLE_NAME",
    "GROUP_WORLD_SIZE", "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "NCCL_ASYNC_ERROR_HANDLING",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING",
}


class EngineError(RuntimeError):
    pass


class StudentEngine:
    def __init__(self, model_path: str, gpu: str, *, kv_cache_gb: float = 24, max_model_len: int = 32768,
                 max_num_seqs: int = 256, seed: int = 0, log_path: str | None = None, start_timeout: float = 1800):
        """model_path: HF id or checkpoint dir. gpu: value for the child's CUDA_VISIBLE_DEVICES (UUID or index).
        kv_cache_gb bounds the KV cache explicitly; total footprint is about weights (7.6 GiB for a
        4B bf16 model) + kv_cache_gb + ~2-3 GiB of runtime overhead (see tests/test_vllm_engine.py)."""
        self.model_path, self.gpu = model_path, str(gpu)
        self._cum = {"completion_tokens": 0, "prompt_tokens": 0, "generate_wall_s": 0.0, "generate_calls": 0,
                     "reloads": 0, "reload_wall_s": 0.0}
        # Abstract-namespace unix socket: no file on disk (TMPDIR is on NFS here, where sockets do not work).
        addr = f"\0stueng-{os.getpid()}-{secrets.token_hex(8)}"
        authkey = secrets.token_bytes(32)
        self._listener = Listener(addr, family="AF_UNIX", authkey=authkey)
        env = {k: v for k, v in os.environ.items()
               if k not in _DIST_ENV_NAMES and not k.startswith(_DIST_ENV_PREFIXES)}
        env.update(
            CUDA_VISIBLE_DEVICES=self.gpu,
            VLLM_ENABLE_V1_MULTIPROCESSING="0",  # engine core in this child, so collective_rpc is a plain call
            STUDENT_ENGINE_ADDR=addr[1:],  # without the leading NUL (not allowed in an env value)
            STUDENT_ENGINE_AUTH=authkey.hex(),
            STUDENT_ENGINE_PARENT=str(os.getpid()),
            TOKENIZERS_PARALLELISM="false",
            PYTHONUNBUFFERED="1",
        )
        cfg = dict(model=model_path, kv_cache_gb=kv_cache_gb, max_model_len=max_model_len,
                   max_num_seqs=max_num_seqs, seed=seed)
        self.log_path = log_path or os.path.join(tempfile.gettempdir(), f"student_engine_{os.getpid()}_{secrets.token_hex(3)}.log")
        self._log = open(self.log_path, "ab")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
        t0 = time.time()
        self._proc = subprocess.Popen([sys.executable, "-m", "distill_econ.vllm_engine", "--serve"], env=env,
                                      stdin=subprocess.DEVNULL, stdout=self._log, stderr=subprocess.STDOUT, cwd=root)
        self._conn = None
        try:
            self._conn = self._accept(start_timeout)
            self._conn.send(("init", cfg))
            self.info = self._recv(start_timeout)
        except BaseException:
            self.close()
            raise
        self.start_wall_s = time.time() - t0
        self._cum["start_wall_s"] = self.start_wall_s

    # -- plumbing
    def _accept(self, timeout: float):
        sock = self._listener._listener._socket  # set a timeout so a dead child cannot hang us
        deadline = time.time() + timeout
        while True:
            sock.settimeout(2.0)
            try:
                return self._listener.accept()
            except (TimeoutError, OSError) as e:
                if isinstance(e, OSError) and not isinstance(e, TimeoutError) and "timed out" not in str(e):
                    raise
                if self._proc.poll() is not None:
                    raise EngineError(f"engine process exited with {self._proc.returncode} before connecting; "
                                      f"see {self.log_path}\n{self._log_tail()}")
                if time.time() > deadline:
                    raise EngineError("engine process did not connect in time")

    def _recv(self, timeout: float | None = None):
        deadline = None if timeout is None else time.time() + timeout
        while not self._conn.poll(2.0):
            if self._proc.poll() is not None:
                raise EngineError(f"engine process died (code {self._proc.returncode}); see {self.log_path}\n"
                                  f"{self._log_tail()}")
            if deadline is not None and time.time() > deadline:
                raise EngineError("engine request timed out")
        try:
            status, payload = self._conn.recv()
        except EOFError:
            raise EngineError(f"engine connection closed; see {self.log_path}\n{self._log_tail()}")
        if status != "ok":
            raise EngineError(f"engine error:\n{payload}")
        return payload

    def _log_tail(self, n: int = 30) -> str:
        try:
            with open(self.log_path, "rb") as f:
                return b"\n".join(f.read()[-8000:].splitlines()[-n:]).decode(errors="replace")
        except Exception:
            return ""

    def _call(self, cmd: str, payload=None, timeout: float | None = None):
        if self._conn is None:
            raise EngineError("engine is closed")
        self._conn.send((cmd, payload))
        return self._recv(timeout)

    # -- API
    def generate(self, prompts, max_new_tokens, temperature, top_p, top_k, seed=None):
        """Same contract as student.HFGenerator.generate: token-id prompts in; per prompt
        (generated ids without the stop token, True iff the model itself emitted <|im_end|>)."""
        if not prompts:
            return []
        t0 = time.time()
        out, n_prompt, n_gen = self._call("generate", dict(
            prompts=prompts, max_new_tokens=int(max_new_tokens), temperature=float(temperature),
            top_p=float(top_p), top_k=int(top_k), seed=seed))
        self._cum["generate_wall_s"] += time.time() - t0
        self._cum["generate_calls"] += 1
        self._cum["prompt_tokens"] += n_prompt
        self._cum["completion_tokens"] += n_gen
        return out

    def reload(self, weights_dir: str) -> float:
        """Load a HF checkpoint directory into the live engine in place and drop the prefix cache.
        Returns the wall time in seconds."""
        t0 = time.time()
        self._call("reload", os.path.abspath(weights_dir))
        dt = time.time() - t0
        self._cum["reloads"] += 1
        self._cum["reload_wall_s"] += dt
        return dt

    def gpu_memory(self) -> dict:
        """Memory held by the engine process on its GPU (torch allocator view), in GiB."""
        return self._call("mem")

    def stats(self) -> dict:
        return dict(self._cum)

    def close(self) -> None:
        conn, self._conn = self._conn, None
        if conn is not None:
            try:
                conn.send(("close", None))
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        try:
            self._listener.close()
        except Exception:
            pass
        try:
            self._log.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


# ------------------------------------------------------------------ child process


def _die_with_parent(parent_pid: int) -> None:
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG
    except Exception:
        pass
    if os.getppid() != parent_pid:  # parent already gone before prctl took effect
        os._exit(1)


def _serve() -> None:
    parent = int(os.environ["STUDENT_ENGINE_PARENT"])
    _die_with_parent(parent)
    conn = Client("\0" + os.environ["STUDENT_ENGINE_ADDR"], family="AF_UNIX",
                  authkey=bytes.fromhex(os.environ.pop("STUDENT_ENGINE_AUTH")))
    llm = None
    SamplingParams = None
    while True:
        try:
            cmd, payload = conn.recv()
        except (EOFError, OSError):
            break
        try:
            if cmd == "init":
                import torch
                from vllm import LLM, SamplingParams

                cfg = payload
                t0 = time.time()
                kv_bytes = int(cfg["kv_cache_gb"] * 2**30)
                # The KV cache size is fixed by kv_cache_memory_bytes. gpu_memory_utilization is then only
                # vLLM's start-up check ("free memory >= utilization x total"); its default of 0.92 would
                # refuse to start next to a trainer on the same GPU, so state our real footprint instead.
                free, total = torch.cuda.mem_get_info(0)
                util = min(0.92, (kv_bytes + cfg.get("overhead_gb", 12) * 2**30) / total)
                llm = LLM(
                    model=cfg["model"], dtype="bfloat16", tensor_parallel_size=1, seed=cfg["seed"],
                    max_model_len=cfg["max_model_len"], max_num_seqs=cfg["max_num_seqs"],
                    kv_cache_memory_bytes=kv_bytes, gpu_memory_utilization=util, enable_prefix_caching=True,
                )
                conn.send(("ok", {"load_s": time.time() - t0, "pid": os.getpid(),
                                  "gpu": torch.cuda.get_device_name(0)}))
            elif cmd == "generate":
                from vllm.sampling_params import RequestOutputKind

                p = payload
                greedy = p["temperature"] <= 0
                base = p["seed"]
                params = []
                for i in range(len(p["prompts"])):
                    params.append(SamplingParams(
                        n=1, temperature=0.0 if greedy else p["temperature"],
                        top_p=1.0 if greedy else p["top_p"], top_k=0 if greedy else max(0, p["top_k"]),
                        max_tokens=p["max_new_tokens"],
                        # The model's own EOS differs between the base and instruct checkpoints (and is not
                        # updated by a reload), so EOS handling is switched off and both stop tokens are explicit.
                        ignore_eos=True, stop_token_ids=[IM_END_ID, EOT_ID],
                        seed=None if base is None else (int(base) * 1_000_003 + i) % (2**31 - 1),
                        detokenize=False, skip_special_tokens=False, output_kind=RequestOutputKind.FINAL_ONLY,
                    ))
                outs = llm.generate([{"prompt_token_ids": list(ids)} for ids in p["prompts"]], params, use_tqdm=False)
                res, n_gen = [], 0
                for o in outs:
                    c = o.outputs[0]
                    ids = list(c.token_ids)
                    n_gen += len(ids)
                    stop = c.stop_reason
                    if c.finish_reason == "stop" and ids and ids[-1] in (IM_END_ID, EOT_ID):
                        stop = ids.pop()  # some versions keep the stop token in token_ids
                    res.append((ids, c.finish_reason == "stop" and stop == IM_END_ID))
                conn.send(("ok", (res, sum(len(x) for x in p["prompts"]), n_gen)))
            elif cmd == "reload":
                llm.collective_rpc("reload_weights", kwargs={"weights_path": payload, "is_checkpoint_format": True})
                if not llm.reset_prefix_cache():
                    raise RuntimeError("reset_prefix_cache() returned False after reload")
                conn.send(("ok", None))
            elif cmd == "mem":
                import torch

                free, total = torch.cuda.mem_get_info(0)
                conn.send(("ok", {"allocated_gib": torch.cuda.memory_allocated(0) / 2**30,
                                  "reserved_gib": torch.cuda.memory_reserved(0) / 2**30,
                                  "device_used_gib": (total - free) / 2**30, "device_total_gib": total / 2**30}))
            elif cmd == "close":
                conn.send(("ok", None))
                break
            else:
                conn.send(("err", f"unknown command {cmd!r}"))
        except BaseException:
            try:
                conn.send(("err", traceback.format_exc()))
            except Exception:
                break
    try:
        conn.close()
    finally:
        os._exit(0)  # skip slow interpreter teardown of the engine


if __name__ == "__main__":
    if "--serve" in sys.argv:
        _serve()
