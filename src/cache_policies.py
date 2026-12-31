"""KV cache policies and the cached autoregressive rollout engine.

PhysCache (paper Sections 2.5-2.7, Eqs. 16-24) plus the baselines and controls
of Section 3.4, all running on the *same frozen backbone* through one engine:

    RolloutEngine.feed(X_t)                       one block-causal step
        1. physics metadata p_i for the N entering tokens (computed once, stored)
        2. frozen backbone step on A_t = C_{t-1} U I_t            (Eqs. 5-9)
        3. attention relevance u_i(t), max-normalisation, EMA     (Eqs. 16-19)
        4. C_t = M_t U TopK(A_t \\ M_t, B - |M_t|; s(t))           (Eqs. 21-24)

Keys, values, positional information and score metadata of evicted tokens are
discarded jointly.  The engine only ever receives the observed context and the
model's own predictions, so no policy can access future ground truth.

Accelerators.  Every tensor the engine and the policies create lives on the
device of the backbone: scores, token metadata, random keys (device-side
generators) and the selection itself (float32 sorts).  Nothing is read back to
the host inside a rollout, so there is no CPU-GPU round trip between steps.
For inference the keys and values are held in a preallocated ``StaticKVCache``.

Token bookkeeping.  The per-token metadata dict holds tensors of shape
[batch, n_tokens] (or [batch, n_tokens, 2] for positions):
    time      1-indexed step s at which the token entered
    patch     spatial patch index p
    phys      physical importance p_i (Eq. 15), fixed at entry
    attn      EMA attention relevance a_i(t) (Eqs. 18-19)
    attn_cum  accumulated raw attention relevance (H2O heavy-hitter score)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import torch

from .diagnostics import PhysicalDiagnostics
from .model import AnyKVCache, BlockCausalForecaster, KVCache, Normalizer
from .runtime import NULL_PROFILER, make_generator

Tensor = torch.Tensor
Meta = Dict[str, Tensor]
_BIG = 3.0e38                     # finite float32 stand-in for +-inf utilities


class _DeviceRandom:
    """Seeded uniform numbers drawn directly on the device they are used on."""

    seed = 0

    def _reset_random(self) -> None:
        self._gen: Optional[torch.Generator] = None
        self._gen_device: Optional[torch.device] = None

    def _rand(self, shape, device: torch.device) -> Tensor:
        if getattr(self, "_gen", None) is None or self._gen_device != device:
            self._gen, self._gen_device = make_generator(device, self.seed), device
        return torch.rand(tuple(shape), generator=self._gen, device=device)


# --------------------------------------------------------------------------- #
# Budgets and the budget-constrained selection rule
# --------------------------------------------------------------------------- #
def budget_from_ratio(r: float, n_full: int, w: int, n_tokens: int) -> int:
    """B = floor(r * N_full) (Eq. 52), checked against B >= w N (Eqs. 22 / 53)."""
    B = int(math.floor(r * n_full + 1e-9))
    if B < w * n_tokens:
        raise ValueError(f"budget B={B} violates B >= w*N = {w * n_tokens} (r={r})")
    return B


def select_protected_topk(score: Tensor, times: Tensor, t: int, budget: int, w: int,
                          validate: bool = True) -> Tensor:
    """Eq. 24: indices of C_t = M_t U TopK(A_t \\ M_t, B - |M_t|; s(t)).

    score, times : [batch, n] utility s_i(t) and entry step of every candidate
    Returns sorted indices [batch, min(n, budget)].  The w most recent temporal
    blocks M_t (Eq. 21) are always kept; ties are broken by recency.

    ``validate`` checks on the fly that the protected window fits into the
    budget, which reads one number back from the device.  The rollout engine
    verifies B >= w N once when it is created and switches the check off.
    """
    n = score.shape[1]
    if n <= budget:
        return torch.arange(n, device=score.device).expand(score.shape[0], n)
    protected = times >= t - w + 1
    if validate and int(protected.sum(dim=1).max()) > budget:
        raise ValueError("budget smaller than the protected recent window (B < w N)")
    s = torch.nan_to_num(score.float(), nan=0.0, posinf=_BIG, neginf=-_BIG)
    s = s.masked_fill(protected, float("inf"))
    # stable two-pass sort: recency first, then utility -> equal utilities keep the recency order
    by_recency = torch.argsort(times, dim=1, descending=True, stable=True)
    by_score = torch.argsort(s.gather(1, by_recency), dim=1, descending=True, stable=True)
    keep = by_recency.gather(1, by_score[:, :budget])
    return keep.sort(dim=1).values


def gather_meta(meta: Meta, idx: Tensor) -> Meta:
    out = {}
    for k, v in meta.items():
        ix = idx if v.dim() == 2 else idx.unsqueeze(-1).expand(*idx.shape, v.shape[-1])
        out[k] = torch.gather(v, 1, ix)
    return out


def shuffled_phys(p: Tensor, key: Tensor, eligible: Tensor) -> Tensor:
    """Shuffled-physics control (Eqs. 49-50): p_i^shuffle = p_{pi(i)}.

    Among the eligible historical tokens the multiset of physical scores is
    preserved exactly, but scores are re-assigned according to the rank of a
    persistent random key drawn when each token entered the cache.  The
    permutation therefore stays consistent over time and carries no physical
    information.
    """
    neg = torch.full_like(p, float("-inf"))
    sorted_p = torch.where(eligible, p, neg).sort(dim=1, descending=True).values
    rank = torch.where(eligible, key, neg).argsort(dim=1, descending=True).argsort(dim=1)
    return torch.where(eligible, sorted_p.gather(1, rank), p)


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
@dataclass
class StepContext:
    t: int                        # 1-indexed step of the block entering the cache
    x_cur: Tensor                 # [B, C, H, W] field entering at step t (physical units)
    x_prev: Optional[Tensor]      # field of step t-1 (None at the first step)
    vel: Optional[Tensor]         # external wind at step t [B, 2, h, w]; None if the wind is part of the state
    vel_prev: Optional[Tensor]    # external wind at step t-1
    is_forecast: bool             # True if x_cur is a model prediction
    n_tokens: int                 # N, tokens per temporal block
    w: int                        # protected recent blocks
    validate: bool = True         # run the on-the-fly budget check of the selection rule


class CachePolicy:
    """Base class.  A policy assigns a utility to every candidate token; the
    engine applies recent-token protection and the budget (Eq. 24)."""

    name = "policy"
    needs_attention = False       # whether attention weights must be materialised and aggregated
    rho = 0.0                     # EMA coefficient of Eq. 18 (only used if needs_attention)

    def reset(self) -> None:      # called at the start of every rollout
        pass

    def new_block_meta(self, ctx: StepContext) -> Meta:
        """Extra metadata for the N entering tokens (e.g. the physics score)."""
        return {}

    def update_meta(self, meta: Meta, ctx: StepContext) -> Meta:
        """Hook to evolve metadata of all candidates before selection."""
        return meta

    def utility(self, meta: Meta, ctx: StepContext) -> Tensor:
        raise NotImplementedError

    def select(self, meta: Meta, ctx: StepContext, budget: int) -> Tensor:
        return select_protected_topk(self.utility(meta, ctx), meta["time"], ctx.t, budget, ctx.w,
                                     validate=ctx.validate)

    def project(self, x: Tensor) -> Tensor:
        """Optional projection of a predicted field before it is fed back."""
        return x


class FullCache(CachePolicy):
    """Uncompressed reference: every historical key / value is retained.

    ``materialize_attention=True`` makes the backbone build the explicit
    attention matrix (and aggregate it) although the policy does not use it;
    the profiler uses this variant to separate the cost of attention
    materialisation from the fused attention kernel.
    """
    name = "Full KV Cache"

    def __init__(self, materialize_attention: bool = False):
        self.needs_attention = bool(materialize_attention)
        if materialize_attention:
            self.name = "Full KV Cache (explicit attention)"

    def utility(self, meta: Meta, ctx: StepContext) -> Tensor:
        return meta["time"].float()


class SlidingWindow(CachePolicy):
    """Keep the most recent B tokens."""
    name = "Sliding Window"

    def utility(self, meta: Meta, ctx: StepContext) -> Tensor:
        return meta["time"].float()


class RandomEviction(_DeviceRandom, CachePolicy):
    """Protect M_t, keep a uniformly random subset of the older candidates."""
    name = "Random Eviction"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self._reset_random()

    def reset(self) -> None:
        self._reset_random()

    def utility(self, meta: Meta, ctx: StepContext) -> Tensor:
        return self._rand(meta["time"].shape, meta["time"].device)


class H2O(CachePolicy):
    """H2O adaptation: accumulated-attention heavy hitters + the recent window M_t."""
    name = "H2O"
    needs_attention = True

    def utility(self, meta: Meta, ctx: StepContext) -> Tensor:
        return meta["attn_cum"]


class StreamingLLM(CachePolicy):
    """StreamingLLM adaptation: initial "sink" temporal block + most recent tokens.

    The sink block (s = 1) is ranked above all other unprotected tokens; if the
    budget left after M_t is smaller than one block, only part of the sink fits.
    """
    name = "StreamingLLM"

    def utility(self, meta: Meta, ctx: StepContext) -> Tensor:
        t = meta["time"].float()
        return t + (meta["time"] == 1).float() * 1e6


class PhysCache(_DeviceRandom, CachePolicy):
    """PhysCache: s_i(t) = lambda * p_i + (1 - lambda) * a_i(t)   (Eq. 20).

    lam = 0  -> matched attention-only cache (Eq. 47)
    lam = 1  -> physics-only cache           (Eq. 48)
    shuffle  -> shuffled-physics control     (Eqs. 49-50)

    Optional symbolic components (see `src/symbolic_filters.py`):
        regime_gate : per-token diagnostic weights and an age-aware lambda schedule
        transport   : causal reachability gate multiplying the utility
        projection  : projection of predicted fields before they are fed back
    A pre-diagnostic spectral filter is attached to the `PhysicalDiagnostics`
    object itself (`diag.pre_filter`).
    """
    needs_attention = True

    def __init__(self, diag: PhysicalDiagnostics, lam: float = 0.5,
                 weights: Sequence[float] = (1 / 3, 1 / 3, 1 / 3), rho: float = 0.5,
                 shuffle: bool = False, seed: int = 0, name: Optional[str] = None,
                 regime_gate=None, transport=None, projection=None, always_score: bool = False):
        if not 0.0 <= lam <= 1.0:
            raise ValueError("lambda must lie in [0, 1]")
        if not 0.0 <= rho < 1.0:
            raise ValueError("rho must lie in [0, 1)")
        w = torch.tensor(weights, dtype=torch.float64)
        if (w < 0).any() or float(w.sum()) <= 0:
            raise ValueError("diagnostic weights must be non-negative and not all zero")
        self.diag = diag
        self.lam = float(lam)
        self.weights = tuple((w / w.sum()).tolist())
        self.rho = float(rho)
        self.shuffle = shuffle
        self.seed = seed
        self._reset_random()
        self.regime_gate = regime_gate
        self.transport = transport
        self.projection = projection
        self.always_score = always_score
        self._activity: Optional[Tensor] = None
        self.needs_attention = self.lam < 1.0 or (regime_gate is not None)
        self.name = name or ("PhysCache" if not shuffle else "Shuffled Physics")

    @property
    def uses_physics(self) -> bool:
        return (self.lam > 0.0 or self.always_score or self.regime_gate is not None
                or self.transport is not None)

    def reset(self) -> None:
        self._reset_random()
        self._activity = None

    def new_block_meta(self, ctx: StepContext) -> Meta:
        B, N = ctx.x_cur.shape[0], ctx.n_tokens
        dev, dtype = ctx.x_cur.device, ctx.x_cur.dtype
        meta: Meta = {}
        if self.uses_physics:
            nd = self.diag.normalize(self.diag.raw(ctx.x_cur, ctx.x_prev, ctx.vel))
            weights = self.weights
            if self.regime_gate is not None:
                weights = self.regime_gate.token_weights(self.weights, ctx)
            meta["phys"] = self.diag.combine(nd, weights)                      # Eq. 15, stored once
            self._activity = nd["spat"]
        else:
            meta["phys"] = torch.zeros(B, N, device=dev, dtype=dtype)
        if self.shuffle:
            meta["key"] = self._rand((B, N), dev).to(dtype)
        if self.transport is not None:
            meta["pos"] = self.transport.initial_positions(B, N, dev, dtype)
        return meta

    def update_meta(self, meta: Meta, ctx: StepContext) -> Meta:
        if self.transport is not None:
            meta = dict(meta)
            meta["pos"] = self.transport.advance(meta["pos"], ctx)
        return meta

    def utility(self, meta: Meta, ctx: StepContext) -> Tensor:
        p, a = meta["phys"], meta["attn"]
        if self.shuffle:
            p = shuffled_phys(p, meta["key"], meta["time"] < ctx.t - ctx.w + 1)
        lam: object = self.lam
        if self.regime_gate is not None:
            lam = self.regime_gate.lam((ctx.t - meta["time"]).to(p.dtype), self.lam)
        s = lam * p + (1.0 - lam) * a                                           # Eq. 20
        if self.transport is not None:
            s = s * self.transport.gate(meta, ctx, self._activity)
        return s

    def project(self, x: Tensor) -> Tensor:
        return x if self.projection is None else self.projection(x)


# --------------------------------------------------------------------------- #
# Rollout engine
# --------------------------------------------------------------------------- #
class RolloutEngine:
    """Frozen backbone + one cache policy, advanced one temporal block at a time.

    capacity : number of token slots to preallocate for the keys / values.  When
               given, the engine uses a ``StaticKVCache`` that is written and
               compacted in place (inference); otherwise the functional
               ``KVCache`` that grows by concatenation (needed by the oracle
               analysis, which copies and masks the cache).
    profiler : optional ``runtime.RolloutProfiler`` receiving the phase timings.
    """

    def __init__(self, model: BlockCausalForecaster, norm: Normalizer, policy: CachePolicy,
                 budget: Optional[int] = None, w: int = 2, eps: float = 1e-12,
                 capacity: Optional[int] = None, profiler=None):
        if budget is not None and budget < w * model.N:
            raise ValueError(f"budget B={budget} violates B >= w*N = {w * model.N} (Eq. 22)")
        self.model, self.norm, self.policy = model, norm, policy
        self.budget, self.w, self.eps = budget, w, eps
        self.capacity = capacity
        self.profiler = NULL_PROFILER if profiler is None else profiler
        self.N = model.N
        self.t = 0
        self.cache: Optional[AnyKVCache] = None
        self.meta: Meta = {}
        self.x_prev: Optional[Tensor] = None
        self.vel_prev: Optional[Tensor] = None
        self.removed: Optional[Tensor] = None       # [B, m] token ids, -1 padded (oracle analysis only)
        self.occupancy: List[int] = []
        self.candidates: List[int] = []
        self.kv_bytes: List[int] = []

    @staticmethod
    def token_ids(meta: Meta, n_tokens: int) -> Tensor:
        return (meta["time"] - 1) * n_tokens + meta["patch"]

    def _key_mask(self) -> Optional[Tensor]:
        if self.removed is None or self.cache is None or self.cache.n_tokens == 0:
            return None
        ids = self.token_ids(self.meta, self.N)
        return ~(ids.unsqueeze(-1) == self.removed.to(ids.device).unsqueeze(1)).any(dim=-1)

    @torch.no_grad()
    def feed(self, x_in: Tensor, vel: Optional[Tensor] = None, is_forecast: bool = False) -> Tensor:
        """Process the next block and update the cache.  Returns X_hat_{t+1} (physical units).

        ``vel`` is the external wind of the simulated benchmark; it is ``None`` when
        the wind is part of the state (atmospheric fields).
        """
        prof = self.profiler
        dtype = self.model.pos_space.dtype
        x_in = x_in.to(dtype)
        vel = None if vel is None else vel.to(dtype)
        B, N = x_in.shape[0], self.N
        self.t += 1
        t = self.t
        ctx = StepContext(t, x_in, self.x_prev, vel, self.vel_prev, is_forecast, N, self.w, validate=False)
        if self.cache is None:
            self.cache = self.model.empty_cache(B, capacity=self.capacity)

        # (1) metadata of the entering tokens; p_i is computed once and stored
        new: Meta = {
            "time": torch.full((B, N), t, dtype=torch.long, device=x_in.device),
            "patch": torch.arange(N, device=x_in.device).expand(B, N).clone(),
            "attn": torch.zeros(B, N, dtype=dtype, device=x_in.device),
            "attn_cum": torch.zeros(B, N, dtype=dtype, device=x_in.device),
        }
        with prof.phase("diagnostics"):
            new.update(self.policy.new_block_meta(ctx))

        # (2) frozen backbone step on the candidate set A_t = C_{t-1} U I_t
        with prof.phase("model"):
            out = self.model.step(self.norm.encode(x_in), t - 1, self.cache, self._key_mask(),
                                  need_relevance=self.policy.needs_attention, profiler=prof)
            cache = self.cache.commit(N) if self.cache.is_static else self.cache.append(out.k_new, out.v_new)
            pred = self.norm.decode(out.pred)
        meta = {k: torch.cat([self.meta[k], v], dim=1) if self.meta else v for k, v in new.items()}
        n = cache.n_tokens
        self.candidates.append(n)

        # (3) aggregated attention relevance and its EMA (Eqs. 16-19)
        if self.policy.needs_attention:
            with prof.phase("attention"):
                u = out.relevance                                                   # Eq. 16
                u_tilde = u / (u.max(dim=1, keepdim=True).values + self.eps)        # Eq. 17
                rho = self.policy.rho
                a_old = rho * meta["attn"][:, : n - N] + (1.0 - rho) * u_tilde[:, : n - N]   # Eq. 18
                meta["attn"] = torch.cat([a_old, u_tilde[:, n - N:]], dim=1)        # Eq. 19 for new tokens
                meta["attn_cum"] = meta["attn_cum"] + u

        # (4) budget-constrained cache update (Eqs. 21-24)
        with prof.phase("filters"):
            meta = self.policy.update_meta(meta, ctx)
        if self.budget is not None and n > self.budget:
            with prof.phase("topk"):
                idx = self.policy.select(meta, ctx, self.budget)
            with prof.phase("gather"):
                cache = cache.gather(idx)
                meta = gather_meta(meta, idx)
        self.cache, self.meta = cache, meta
        self.x_prev, self.vel_prev = x_in, vel
        self.occupancy.append(cache.n_tokens)
        self.kv_bytes.append(cache.nbytes)
        return pred

    def meta_bytes(self) -> int:
        """Bytes of the per-token cache-management metadata (per sequence)."""
        return sum(v[0].numel() * v.element_size() for v in self.meta.values())

    def expand(self, m: int) -> None:
        """Replicate a batch-1 state m times (used to batch counterfactual rollouts)."""
        def rep(v: Tensor) -> Tensor:
            return v.expand(m, *v.shape[1:]).contiguous()
        assert self.cache is not None and self.cache.k.shape[0] == 1
        self.cache = KVCache(rep(self.cache.k), rep(self.cache.v))
        self.meta = {k: rep(v) for k, v in self.meta.items()}
        self.x_prev = None if self.x_prev is None else rep(self.x_prev)
        self.vel_prev = None if self.vel_prev is None else rep(self.vel_prev)


def forecast_wind(vel_ctx: Optional[Tensor], t: int, period: Optional[int]) -> Optional[Tensor]:
    """Wind used by the cache manager at step t (1-indexed), from context wind only.

    For observed steps this is the observed wind.  For forecast steps (t > L)
    the observed wind is extended with its known period (v_t = v_{t - mP}); with
    ``period=None`` the last observed wind is held.  Future wind is never read.
    ``vel_ctx=None`` (wind is part of the state) returns ``None``.
    """
    if vel_ctx is None:
        return None
    L = vel_ctx.shape[1]
    if t <= L:
        return vel_ctx[:, t - 1]
    if period is None or period > L:
        return vel_ctx[:, L - 1]
    m = math.ceil((t - L) / period)
    return vel_ctx[:, t - m * period - 1]


@dataclass
class RolloutResult:
    preds: Tensor                       # [B, K, C, H, W] forecasts X_hat_{L+1..L+K} (physical units)
    occupancy: List[int]                # retained tokens per layer after each processed block
    candidates: List[int]               # |A_t| at each step (transient)
    kv_bytes: List[int]                 # persistent K/V bytes per sequence after each step
    latency_ctx: List[float] = field(default_factory=list)    # host seconds per context step (CPU timing only)
    latency_roll: List[float] = field(default_factory=list)   # host seconds per autoregressive step
    engine: Optional[RolloutEngine] = None


@torch.no_grad()
def run_rollout(model: BlockCausalForecaster, norm: Normalizer, policy: CachePolicy, x_ctx: Tensor,
                vel_ctx: Optional[Tensor], K: int, budget: Optional[int] = None, w: int = 2,
                wind_period: Optional[int] = None, noise_sigma: float = 0.0,
                noise_seed: int = 0, profiler=None, static_cache: bool = True, memory=None) -> RolloutResult:
    """Process the observed context chronologically, then roll out K steps autoregressively.

    x_ctx   : [B, L, C, H, W] observed fields (physical units) - the only ground truth passed in
    vel_ctx : [B, L, 2, h, w] wind at the observed steps (used by physics-aware policies only);
              ``None`` when the wind is part of the state
    noise_sigma : std (in units of the channel std) of white Gaussian noise added to every
                  field entering the model - observations and fed-back predictions alike.
                  The reported forecasts are the predictions before noise injection.
    profiler    : optional ``runtime.RolloutProfiler``; without it the host-side
                  ``latency_ctx`` / ``latency_roll`` stamps are only meaningful on the CPU.
    static_cache: hold keys / values in a preallocated buffer of (L + K - 1) N slots
                  (full cache) or B + N slots (budgeted cache) instead of growing tensors.
    memory      : optional ``runtime.MemoryTracker``; it is started before the first context
                  block, told when the context has been set up (before the first
                  autoregressive step) and stopped after the last step.

    The inputs are moved to the device of the backbone (non-blocking); everything
    that happens afterwards stays on that device.
    """
    device = model.pos_space.device
    x_ctx = x_ctx.to(device, non_blocking=True)
    vel_ctx = None if vel_ctx is None else vel_ctx.to(device, non_blocking=True)
    prof = NULL_PROFILER if profiler is None else profiler
    B, L = x_ctx.shape[:2]
    policy.reset()
    n_full = (L + K - 1) * model.N
    capacity = None
    if static_cache:
        capacity = n_full if budget is None else min(n_full, budget + model.N)
    engine = RolloutEngine(model, norm, policy, budget, w, capacity=capacity, profiler=prof)
    noise = None
    if noise_sigma > 0:
        gen = torch.Generator().manual_seed(noise_seed) if device.type == "cpu" else make_generator(device, noise_seed)
        noise = noise_sigma * torch.randn((B, L + K - 1, *x_ctx.shape[2:]), generator=gen, device=device)
        noise = noise.to(x_ctx) * norm.stats(x_ctx)[1]
    preds: List[Tensor] = []
    lat_ctx: List[float] = []
    lat_roll: List[float] = []
    raw_pred: Optional[Tensor] = None
    if memory is not None:
        memory.start()
    for t in range(1, L + K):
        if memory is not None and t == L + 1:
            memory.boundary()
        tic = time.perf_counter()
        prof.begin_step("context" if t <= L else "rollout")
        if t <= L:
            x_in = x_ctx[:, t - 1]
            if noise is not None:
                x_in = x_in + noise[:, t - 1]
        else:
            with prof.phase("filters"):
                x_in = raw_pred if noise is None else raw_pred + noise[:, t - 1]
                x_in = policy.project(x_in)
        raw_pred = engine.feed(x_in, forecast_wind(vel_ctx, t, wind_period), is_forecast=t > L)
        if t >= L:
            with prof.phase("filters"):
                preds.append(policy.project(raw_pred))
        prof.end_step()
        (lat_ctx if t <= L else lat_roll).append(time.perf_counter() - tic)
    if memory is not None:
        if K == 1:
            memory.boundary()
        memory.stop()
    return RolloutResult(torch.stack(preds, dim=1).to(x_ctx.dtype), engine.occupancy, engine.candidates,
                         engine.kv_bytes, lat_ctx, lat_roll, engine)
