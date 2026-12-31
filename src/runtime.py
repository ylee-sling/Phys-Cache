"""Device selection, precision settings and timing back-ends (CPU and CUDA).

Everything that depends on the accelerator lives here so that the rest of the
code stays device-agnostic:

* ``resolve_device``     ``auto`` / ``cuda`` / ``cpu`` with a graceful CPU fallback
* ``configure_backends`` TF32 tensor-core math for float32 matmuls and convolutions
* ``resolve_amp``        automatic mixed precision: ``bf16`` (recommended on an
                         NVIDIA L4), ``fp16`` (with a gradient scaler) or ``fp32``
* ``Runtime``            the resolved settings plus non-blocking host-to-device moves
* ``EventTimer``         ``torch.cuda.Event`` timing on CUDA, ``time.perf_counter`` on CPU
* ``RolloutProfiler``    per-step and per-phase latency of a cached rollout
* ``MemoryTracker``      peak accelerator memory, overall or split into context and rollout

Mixed precision is applied inside the backbone (``BlockCausalForecaster.set_amp``):
matmuls, convolutions and the cached keys / values run in the reduced precision,
while the residual stream, layer norms, softmax, every finite difference of the
physical diagnostics and all metrics stay in float32.  Float64 is used only by
the offline counterfactual oracle analysis, on a separate copy of the backbone
for which mixed precision is switched off.
"""
from __future__ import annotations

import argparse
import contextlib
import time
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

Tensor = torch.Tensor
AMP_MODES = ("bf16", "fp16", "fp32")
_AMP_DTYPE = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}


# --------------------------------------------------------------------------- #
# Device and precision
# --------------------------------------------------------------------------- #
def resolve_device(name: Optional[str] = "auto") -> torch.device:
    """``auto`` selects CUDA when it is available and the CPU otherwise.

    An explicit CUDA request on a machine without a usable GPU falls back to the
    CPU with a warning instead of failing, so the same command line works on a
    workstation, in CI and on the GPU server.
    """
    name = (name or "auto").lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        warnings.warn(f"device '{name}' requested but CUDA is not available - falling back to the CPU", stacklevel=2)
        return torch.device("cpu")
    return device


def configure_backends(device: torch.device, tf32: bool = True) -> Dict[str, Any]:
    """Enable TF32 tensor-core acceleration on CUDA (Ampere and later, including the L4).

    TF32 rounds the mantissa of float32 matmul / convolution inputs to 10 bits on
    the tensor cores; it only affects float32 kernels, i.e. the ``fp32`` mode and
    the float32 parts of the mixed-precision modes.  Nothing is changed on the CPU.
    """
    info: Dict[str, Any] = {"tf32": False}
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
        torch.backends.cudnn.allow_tf32 = bool(tf32)
        info["tf32"] = bool(tf32)
    return info


def resolve_amp(mode: str, device: torch.device, allow_cpu: bool = False) -> Tuple[str, Optional[torch.dtype]]:
    """Effective mixed-precision mode and autocast dtype for ``device``.

    On CUDA the requested mode is used (``bf16`` falls back to ``fp16`` on GPUs
    without bfloat16 support).  On the CPU the run is float32 unless
    ``allow_cpu`` is set, which the unit tests use to exercise the
    mixed-precision code path with CPU autocast.
    """
    mode = (mode or "fp32").lower()
    if mode not in AMP_MODES:
        raise ValueError(f"unknown AMP mode '{mode}' (choose from {AMP_MODES})")
    if mode == "fp32":
        return "fp32", None
    if device.type == "cuda":
        if mode == "bf16":
            try:
                supported = bool(torch.cuda.is_bf16_supported(including_emulation=False))
            except TypeError:                                            # pragma: no cover - torch without the keyword
                supported = bool(torch.cuda.is_bf16_supported())
            except Exception:                                            # pragma: no cover - unusual driver set-ups
                supported = True
            if not supported:
                warnings.warn("bfloat16 autocast is not supported by this GPU - using fp16", stacklevel=2)
                mode = "fp16"
        return mode, _AMP_DTYPE[mode]
    if device.type == "cpu" and allow_cpu:
        return mode, _AMP_DTYPE[mode]
    return "fp32", None


def make_generator(device: torch.device, seed: int) -> Optional[torch.Generator]:
    """Seeded generator living on ``device`` so that random scores never cross the host-device boundary.

    Returns ``None`` for device types without generator support (random numbers
    are then drawn unseeded on that device).
    """
    try:
        return torch.Generator(device=device).manual_seed(int(seed))
    except RuntimeError:
        return None


def to_device(obj: Any, device: torch.device) -> Any:
    """Move tensors (also inside dicts / lists / tuples) with ``non_blocking=True``."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device) for v in obj)
    return obj


class DeviceBuffers:
    """Mixin for objects that own a few constant tensors (masks, scales, grid metrics).

    The tensors are kept as ordinary attributes; ``_on(name, ref)`` returns the
    attribute on the device and in the dtype of ``ref`` and remembers that copy,
    so repeated use on an accelerator costs no host-to-device transfer.  Call
    ``_invalidate()`` after replacing an attribute (e.g. re-calibration).
    """

    def _at(self, name: str, device: torch.device, dtype: torch.dtype) -> Tensor:
        cache = self.__dict__.setdefault("_device_cache", {})
        key = (name, device, dtype)
        hit = cache.get(key)
        if hit is None:
            hit = getattr(self, name).to(device=device, dtype=dtype)
            cache[key] = hit
        return hit

    def _on(self, name: str, ref: Tensor, dtype: Optional[torch.dtype] = None) -> Tensor:
        dtype = dtype if dtype is not None else (ref.dtype if ref.is_floating_point() else torch.float32)
        return self._at(name, ref.device, dtype)

    def _invalidate(self) -> None:
        self.__dict__["_device_cache"] = {}


@dataclass
class Runtime:
    """Resolved execution settings shared by training, evaluation and profiling."""

    device: torch.device
    amp: str = "fp32"                          # effective mode after fallbacks
    amp_dtype: Optional[torch.dtype] = None
    requested_amp: str = "fp32"
    num_workers: int = 0
    tf32: bool = False

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"

    def autocast(self):
        """Autocast context of the effective mode (a no-op context for ``fp32``)."""
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.amp.autocast(self.device.type, dtype=self.amp_dtype)

    def grad_scaler(self) -> "torch.amp.GradScaler":
        """Gradient scaler: active for fp16 on CUDA only (bf16 and fp32 do not need loss scaling)."""
        return torch.amp.GradScaler(self.device.type if self.is_cuda else "cpu",
                                    enabled=self.is_cuda and self.amp == "fp16")

    def to(self, obj: Any) -> Any:
        return to_device(obj, self.device)

    def prepare_model(self, model: "torch.nn.Module") -> "torch.nn.Module":
        """Move a backbone to the device and switch on its mixed-precision mode."""
        model = model.to(self.device)
        if hasattr(model, "set_amp"):
            model.set_amp(self.amp_dtype)
        return model

    def describe(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {"device": str(self.device), "amp": self.amp, "requested_amp": self.requested_amp,
                                "tf32": self.tf32, "num_workers": self.num_workers, "torch": str(torch.__version__)}
        if self.is_cuda:
            idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            major, minor = torch.cuda.get_device_capability(idx)
            info.update({"gpu": str(props.name), "compute_capability": f"{major}.{minor}",
                         "vram_gb": round(props.total_memory / 2 ** 30, 2), "cuda": str(torch.version.cuda)})
        return info


def make_runtime(device: Optional[str] = "auto", amp: str = "bf16", num_workers: int = 0, tf32: bool = True,
                 allow_cpu_amp: bool = False) -> Runtime:
    dev = resolve_device(device)
    flags = configure_backends(dev, tf32)
    mode, dtype = resolve_amp(amp, dev, allow_cpu=allow_cpu_amp)
    return Runtime(dev, mode, dtype, (amp or "fp32").lower(), max(0, int(num_workers)), flags["tf32"])


def add_runtime_args(parser: argparse.ArgumentParser, num_workers: int = 0) -> None:
    """``--device``, ``--amp``, ``--num-workers`` and ``--no-tf32`` shared by all scripts."""
    group = parser.add_argument_group("execution")
    group.add_argument("--device", default="auto",
                       help="auto (CUDA if available, else CPU), cuda, cuda:N or cpu")
    group.add_argument("--amp", default="bf16", choices=AMP_MODES,
                       help="mixed precision on CUDA: bf16 (recommended on an NVIDIA L4), fp16 (with GradScaler) "
                            "or fp32; CPU runs are always float32")
    group.add_argument("--num-workers", type=int, default=num_workers,
                       help="DataLoader worker processes (pinned memory and persistent workers are used on CUDA)")
    group.add_argument("--no-tf32", action="store_true", help="disable TF32 tensor-core math on CUDA")


def runtime_from_args(args: argparse.Namespace) -> Runtime:
    return make_runtime(args.device, args.amp, args.num_workers, tf32=not args.no_tf32)


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #
class EventTimer:
    """Time stamps that are exact on both back-ends.

    CUDA kernels run asynchronously, so wall-clock stamps taken on the host do
    not measure them.  On CUDA a stamp is a ``torch.cuda.Event(enable_timing=True)``
    recorded on the current stream; elapsed times are read after one
    ``torch.cuda.synchronize()`` (``Event.elapsed_time`` requires both events to
    have completed).  On the CPU a stamp is ``time.perf_counter()``.

    ``event_factory`` replaces ``torch.cuda.Event`` in the unit tests.
    """

    def __init__(self, device: torch.device, event_factory: Optional[Callable[[], Any]] = None):
        self.device = device
        self.use_events = device.type == "cuda" or event_factory is not None
        self._factory = event_factory

    def stamp(self) -> Any:
        if not self.use_events:
            return time.perf_counter()
        event = self._factory() if self._factory is not None else torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def synchronize(self) -> None:
        """Wait until every queued kernel (and therefore every recorded event) has completed."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def elapsed_ms(self, start: Any, end: Any) -> float:
        if not self.use_events:
            return (end - start) * 1e3
        return float(start.elapsed_time(end))


class _NullPhase:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class NullProfiler:
    """Profiler stand-in with zero overhead; the engine uses it when nothing is being measured."""

    enabled = False
    _phase = _NullPhase()

    def phase(self, name: str) -> _NullPhase:
        return self._phase

    def begin_step(self, kind: str) -> None:
        pass

    def end_step(self) -> None:
        pass


NULL_PROFILER = NullProfiler()


class _Phase:
    def __init__(self, prof: "RolloutProfiler", name: str):
        self.prof, self.name = prof, name

    def __enter__(self):
        prof = self.prof
        self.index = len(prof._phases)
        parent = prof._stack[-1] if prof._stack else -1
        prof._phases.append([prof._kind, self.name, prof.timer.stamp(), None, parent])
        prof._stack.append(self.index)
        return self

    def __exit__(self, *exc):
        prof = self.prof
        prof._phases[self.index][3] = prof.timer.stamp()
        prof._stack.pop()
        return False


class RolloutProfiler:
    """Latency of one cached rollout, split by step and by cache-management phase.

    The rollout engine brackets every temporal block with ``begin_step`` /
    ``end_step`` (kind ``"context"`` for the observed history, ``"rollout"`` for
    autoregressive steps) and wraps its phases in ``with profiler.phase(name)``:

        model        frozen backbone forward (attention over the cache, MLPs, decoder)
        diagnostics  physical diagnostics and score metadata of the entering tokens
        attention    aggregation of attention weights, max-normalisation and EMA
        topk         utility, protected window and Top-K ranking
        gather       compaction of keys, values and token metadata
        filters      projection of fed-back fields (and noise injection)

    Phases may be nested (the attention aggregation happens inside the backbone
    step); each phase is charged its exclusive time.  Only stamps are taken
    inside the rollout: the elapsed times are resolved by ``summary()`` after a
    single synchronisation, so measuring does not insert host-device round
    trips between kernels.
    """

    enabled = True
    PHASES = ("model", "diagnostics", "attention", "topk", "gather", "filters")

    def __init__(self, device: torch.device, event_factory: Optional[Callable[[], Any]] = None):
        self.timer = EventTimer(device, event_factory)
        self.reset()

    def reset(self) -> None:
        self._steps: List[Tuple[str, Any, Any]] = []
        self._phases: List[List[Any]] = []          # [kind, name, start, end, parent index]
        self._stack: List[int] = []
        self._kind = "context"
        self._open: Optional[Any] = None

    def begin_step(self, kind: str) -> None:
        self._kind = kind
        self._open = self.timer.stamp()

    def end_step(self) -> None:
        self._steps.append((self._kind, self._open, self.timer.stamp()))
        self._open = None

    def phase(self, name: str) -> _Phase:
        return _Phase(self, name)

    def summary(self) -> Dict[str, Any]:
        """Milliseconds per step kind and per phase (resolved after synchronisation)."""
        self.timer.synchronize()
        el = self.timer.elapsed_ms
        ctx = [el(a, b) for kind, a, b in self._steps if kind == "context"]
        roll = [el(a, b) for kind, a, b in self._steps if kind == "rollout"]
        out: Dict[str, Any] = {"context_step_ms": ctx, "rollout_step_ms": roll,
                               "context_ms": float(sum(ctx)), "rollout_ms": float(sum(roll)),
                               "total_ms": float(sum(ctx) + sum(roll)), "phases_ms": {}}
        elapsed = [el(rec[2], rec[3]) for rec in self._phases]
        exclusive = list(elapsed)
        for i, rec in enumerate(self._phases):
            if rec[4] >= 0:
                exclusive[rec[4]] -= elapsed[i]
        for kind in ("context", "rollout"):
            per: Dict[str, float] = {name: 0.0 for name in self.PHASES}
            for rec, ms in zip(self._phases, exclusive):
                if rec[0] == kind:
                    per[rec[1]] = per.get(rec[1], 0.0) + max(0.0, ms)
            per["other"] = max(0.0, out[f"{kind}_ms"] - sum(per.values()))
            out["phases_ms"][kind] = per
        return out


# --------------------------------------------------------------------------- #
# Accelerator memory
# --------------------------------------------------------------------------- #
class _CudaMemory:
    """The ``torch.cuda`` memory counters of one device (replaced by a fake in the unit tests)."""

    def __init__(self, device: torch.device):
        self.device = device

    def synchronize(self) -> None:
        torch.cuda.synchronize(self.device)

    def empty_cache(self) -> None:
        torch.cuda.empty_cache()

    def reset_peak_memory_stats(self) -> None:
        torch.cuda.reset_peak_memory_stats(self.device)

    def memory_allocated(self) -> int:
        return torch.cuda.memory_allocated(self.device)

    def memory_reserved(self) -> int:
        return torch.cuda.memory_reserved(self.device)

    def max_memory_allocated(self) -> int:
        return torch.cuda.max_memory_allocated(self.device)

    def max_memory_reserved(self) -> int:
        return torch.cuda.max_memory_reserved(self.device)


def _memory_backend(device: torch.device, backend: Any = None) -> Any:
    if backend is not None:
        return backend
    return _CudaMemory(device) if device.type == "cuda" else None


def reset_peak_memory(device: torch.device, backend: Any = None) -> None:
    """``torch.cuda.empty_cache()`` followed by ``torch.cuda.reset_peak_memory_stats()`` (no-op on the CPU).

    Releasing the cached blocks first makes the *reserved* peak of the next
    phase reflect what that phase needs rather than what an earlier phase left
    in the allocator.
    """
    mem = _memory_backend(device, backend)
    if mem is not None:
        mem.synchronize()
        mem.empty_cache()
        mem.reset_peak_memory_stats()


def memory_snapshot(device: torch.device, backend: Any = None) -> Dict[str, Optional[float]]:
    """Current and peak accelerator memory in MiB; ``None`` on the CPU, where no such counter exists."""
    mem = _memory_backend(device, backend)
    if mem is None:
        return {"allocated_mb": None, "reserved_mb": None, "peak_allocated_mb": None, "peak_reserved_mb": None}
    mem.synchronize()
    mb = 1.0 / 2 ** 20
    return {"allocated_mb": mem.memory_allocated() * mb, "reserved_mb": mem.memory_reserved() * mb,
            "peak_allocated_mb": mem.max_memory_allocated() * mb, "peak_reserved_mb": mem.max_memory_reserved() * mb}


def host_peak_rss_mb() -> Optional[float]:
    """Peak resident set size of this process in MiB (coarse reference for CPU runs; never reset)."""
    try:
        import resource
        import sys
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / 2 ** 20 if sys.platform == "darwin" else peak / 2 ** 10
    except Exception:                                                    # pragma: no cover - non-POSIX hosts
        return None


class MemoryTracker:
    """Peak accelerator memory of a cached rollout.

    ``run_rollout`` calls ``start()`` right before the first context block,
    ``boundary()`` after the context has been set up (the cache holds the
    observed history) and before the first autoregressive step, and ``stop()``
    after the last step.

    split_phases=False   one uninterrupted measurement: the peak counters are
                         reset at ``start()`` only, so ``overall`` is the peak of
                         context processing and rollout together.
    split_phases=True    the counters are additionally reset at ``boundary()``
                         (``empty_cache`` + ``reset_peak_memory_stats``), which
                         isolates the peak of the autoregressive rollout from
                         the peak of the context prefill.

    All values are MiB as reported by ``torch.cuda.max_memory_allocated`` /
    ``max_memory_reserved``; they include everything that lives on the device -
    model weights, input fields, activations, attention matrices, the KV buffers
    and the cache metadata.  On the CPU every value is ``None``.
    """

    def __init__(self, device: torch.device, split_phases: bool = False, backend: Any = None):
        self.device, self.split_phases, self.backend = device, split_phases, backend
        self.baseline: Optional[Dict[str, Optional[float]]] = None
        self.context: Optional[Dict[str, Optional[float]]] = None
        self.rollout: Optional[Dict[str, Optional[float]]] = None
        self.overall: Optional[Dict[str, Optional[float]]] = None

    def start(self) -> None:
        reset_peak_memory(self.device, self.backend)
        self.baseline = memory_snapshot(self.device, self.backend)

    def boundary(self) -> None:
        if self.split_phases:
            self.context = memory_snapshot(self.device, self.backend)
            reset_peak_memory(self.device, self.backend)

    def stop(self) -> None:
        snap = memory_snapshot(self.device, self.backend)
        if self.split_phases:
            self.rollout = snap
        else:
            self.overall = snap

    def report(self) -> Dict[str, Optional[float]]:
        def pick(snap: Optional[Dict[str, Optional[float]]], key: str) -> Optional[float]:
            return None if snap is None else snap[key]

        out: Dict[str, Optional[float]] = {"baseline_allocated_mb": pick(self.baseline, "allocated_mb"),
                                           "baseline_reserved_mb": pick(self.baseline, "reserved_mb")}
        if self.split_phases:
            out.update({"context_peak_allocated_mb": pick(self.context, "peak_allocated_mb"),
                        "context_peak_reserved_mb": pick(self.context, "peak_reserved_mb"),
                        "rollout_peak_allocated_mb": pick(self.rollout, "peak_allocated_mb"),
                        "rollout_peak_reserved_mb": pick(self.rollout, "peak_reserved_mb")})
        else:
            out.update({"overall_peak_allocated_mb": pick(self.overall, "peak_allocated_mb"),
                        "overall_peak_reserved_mb": pick(self.overall, "peak_reserved_mb"),
                        "final_allocated_mb": pick(self.overall, "allocated_mb")})
        return out
