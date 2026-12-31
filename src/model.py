"""Block-causal spatiotemporal Transformer with an explicit KV cache.

Implements the causal forecaster of paper Section 2.4 (Eqs. 2-9) and the two
backbone training objectives of Section 2.8 (Eqs. 25-28).

Two numerically equivalent execution paths are provided:

* ``forward_sequence`` - teacher-forced pass over several time steps at once,
  using a block-causal mask (a token at step t sees every token of steps
  <= t, never a later step).  Used for the observed context during training.
* ``step``             - one autoregressive step: the N current patch tokens
  attend to ``A_t = C_{t-1} U I_t`` (retained cache + current block, Eq. 5).
  It returns the new layer-specific keys / values and the aggregated attention
  relevance u_i(t) of Eq. 16, which every attention-based cache policy needs.

The same retained token *indices* are shared by all layers while the cached
K / V tensors are layer specific (``KVCache.k`` / ``.v`` are
``[batch, layers, heads, tokens, head_dim]``).

Accelerator support.  The backbone runs on whatever device its parameters live
on.  ``set_amp(torch.bfloat16 | torch.float16 | None)`` switches automatic mixed
precision on for both execution paths: convolutions, linear layers, attention
matmuls and the cached keys / values use the reduced precision, the residual
stream, layer norms and softmax stay in float32, and every prediction leaves
the model in the dtype of its input.  For inference the cache can be a
preallocated ``StaticKVCache`` that is written and compacted in place.
"""
from __future__ import annotations

import contextlib
import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import pde_sim
from .data import ReplacementBatchSampler, TrajectoryDataset, endless, make_loader
from .pde_sim import PDEConfig
from .runtime import NULL_PROFILER, Runtime, make_generator

Tensor = torch.Tensor


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
class Normalizer:
    """Channel-wise standardisation with training-set statistics.

    ``mean`` / ``std`` keep the statistics as given.  Copies on the device and in
    the dtype of the fields being normalised are created once and reused, so
    normalising on an accelerator involves no host-to-device transfer per call.
    """

    def __init__(self, mean: Tensor, std: Tensor):
        self.mean = mean.view(-1, 1, 1).clone()
        self.std = std.view(-1, 1, 1).clone()
        self._cache: Dict[Tuple[torch.device, torch.dtype], Tuple[Tensor, Tensor]] = {}

    def to(self, ref: Tensor) -> "Normalizer":
        return Normalizer(self.mean.to(ref).flatten(), self.std.to(ref).flatten())

    def stats(self, ref: Tensor) -> Tuple[Tensor, Tensor]:
        """(mean, std) broadcastable to ``[..., C, H, W]`` on the device and in the dtype of ``ref``."""
        key = (ref.device, ref.dtype)
        hit = self._cache.get(key)
        if hit is None:
            hit = (self.mean.to(ref), self.std.to(ref))
            self._cache[key] = hit
        return hit

    def encode(self, x: Tensor) -> Tensor:
        mean, std = self.stats(x)
        return (x - mean) / std

    def decode(self, z: Tensor) -> Tensor:
        mean, std = self.stats(z)
        return z * std + mean


@dataclass
class ModelConfig:
    C: int = 2
    H: int = 32
    W: int = 32
    patch: int = 4
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 3
    mlp_ratio: float = 2.0
    max_T: int = 32
    halo: int = 2          # halo (grid cells) seen by the patch encoder; 0 = plain linear patch embedding
    # Lateral boundaries: "periodic" (doubly periodic box) or "latlon" (periodic in longitude = last axis,
    # closed in latitude = second-to-last axis; used for global atmospheric fields).
    bc: str = "periodic"
    # Structured attention initialisation (see `init_stencil_attention`); () disables it.
    stencil_lags: Tuple[Tuple[int, ...], ...] = ((0, 1, 2, 3), (1, 2, 7, 8), (0, 1, 7, 8))
    stencil_gain: float = 2.0

    @property
    def n_tokens(self) -> int:
        return (self.H // self.patch) * (self.W // self.patch)

    def to_dict(self) -> Dict:
        return asdict(self)


class KVCache:
    """Persistent key / value store: ``[batch, layers, heads, tokens, head_dim]``.

    Functional variant: ``append`` and ``gather`` return new caches.  It is
    differentiable and is the one used for training and for the oracle analysis.
    """

    is_static = False

    def __init__(self, k: Tensor, v: Tensor):
        self.k = k
        self.v = v

    @property
    def n_tokens(self) -> int:
        return self.k.shape[3]

    @property
    def nbytes(self) -> int:
        """Bytes held by the retained key and value tensors (per sequence)."""
        per_seq = self.k[0].numel() + self.v[0].numel()
        return per_seq * self.k.element_size()

    def append(self, k_new: Tensor, v_new: Tensor) -> "KVCache":
        return KVCache(torch.cat([self.k, k_new], dim=3), torch.cat([self.v, v_new], dim=3))

    def gather(self, idx: Tensor) -> "KVCache":
        """Keep tokens ``idx`` ([batch, n_keep]) in every layer and head."""
        B, D, A, _, dh = self.k.shape
        ix = idx.view(B, 1, 1, -1, 1).expand(B, D, A, idx.shape[1], dh)
        return KVCache(torch.gather(self.k, 3, ix), torch.gather(self.v, 3, ix))


class StaticKVCache:
    """Preallocated key / value store for inference.

    The buffers are ``[batch, layers, heads, capacity, head_dim]``; the first
    ``n_tokens`` slots hold the retained tokens.  A new temporal block is written
    in place behind them (``write`` + ``commit``) and eviction compacts the
    retained tokens to the front (``gather``), so the persistent keys and values
    exist exactly once in accelerator memory: growing the cache never
    re-allocates it and attention reads it through views.  Not differentiable
    (in-place writes); use ``KVCache`` when gradients are needed.
    """

    is_static = True

    def __init__(self, k_buf: Tensor, v_buf: Tensor, n_tokens: int = 0):
        self._k, self._v, self._n = k_buf, v_buf, int(n_tokens)

    @property
    def k(self) -> Tensor:
        return self._k[:, :, :, : self._n]

    @property
    def v(self) -> Tensor:
        return self._v[:, :, :, : self._n]

    @property
    def n_tokens(self) -> int:
        return self._n

    @property
    def capacity(self) -> int:
        return self._k.shape[3]

    @property
    def nbytes(self) -> int:
        """Bytes of the retained keys and values (per sequence) - the persistent KV storage."""
        _, D, A, _, dh = self._k.shape
        return 2 * D * A * self._n * dh * self._k.element_size()

    @property
    def allocated_bytes(self) -> int:
        """Bytes of the preallocated buffers (per sequence), including the transient slots of one block."""
        return (self._k[0].numel() + self._v[0].numel()) * self._k.element_size()

    def layer(self, l: int, n_total: int) -> Tuple[Tensor, Tensor]:
        """Views of the first ``n_total`` keys / values of layer ``l``: ``[batch, heads, n_total, head_dim]``."""
        return self._k[:, l, :, :n_total], self._v[:, l, :, :n_total]

    def write(self, l: int, k_new: Tensor, v_new: Tensor) -> None:
        """Store the keys / values of the entering block of layer ``l`` behind the retained tokens."""
        end = self._n + k_new.shape[2]
        if end > self.capacity:
            raise RuntimeError(f"KV buffer overflow: {end} tokens > capacity {self.capacity}")
        self._k[:, l, :, self._n:end] = k_new
        self._v[:, l, :, self._n:end] = v_new

    def commit(self, n_new: int) -> "StaticKVCache":
        """Make the ``n_new`` tokens written by ``write`` part of the cache."""
        self._n += n_new
        return self

    def append(self, k_new: Tensor, v_new: Tensor) -> "StaticKVCache":
        """Interface parity with ``KVCache``: write ``[batch, layers, heads, n_new, head_dim]`` and commit."""
        for l in range(self._k.shape[1]):
            self.write(l, k_new[:, l], v_new[:, l])
        return self.commit(k_new.shape[3])

    def gather(self, idx: Tensor) -> "StaticKVCache":
        """Keep tokens ``idx`` ([batch, n_keep], ascending) in every layer and head, compacting in place."""
        B, D, A, _, dh = self._k.shape
        m = idx.shape[1]
        ix = idx.view(B, 1, m, 1).expand(B, A, m, dh)
        for l in range(D):                                  # one layer at a time bounds the transient copy
            self._k[:, l, :, :m] = torch.gather(self._k[:, l, :, : self._n], 2, ix)
            self._v[:, l, :, :m] = torch.gather(self._v[:, l, :, : self._n], 2, ix)
        self._n = m
        return self


AnyKVCache = Union[KVCache, StaticKVCache]


@dataclass
class StepOutput:
    pred: Tensor                 # [B, C, H, W]  normalised prediction X_hat_{t+1}
    k_new: Optional[Tensor]      # [B, D, A, N, dh]; None when the block was written into a StaticKVCache
    v_new: Optional[Tensor]      # [B, D, A, N, dh]
    relevance: Optional[Tensor]  # [B, n_cache + N]  u_i(t) of Eq. 16


# --------------------------------------------------------------------------- #
# Transformer
# --------------------------------------------------------------------------- #
class Block(nn.Module):
    """Pre-norm Transformer block with explicit attention weights."""

    def __init__(self, d: int, heads: int, mlp_ratio: float):
        super().__init__()
        assert d % heads == 0
        self.heads, self.dh = heads, d // heads
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)    # k = W_K h   (Eq. 3)
        self.wv = nn.Linear(d, d, bias=False)    # v = W_V h   (Eq. 3)
        self.wo = nn.Linear(d, d)
        hidden = int(d * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))

    def _split(self, x: Tensor) -> Tensor:
        B, n, _ = x.shape
        return x.view(B, n, self.heads, self.dh).transpose(1, 2)

    def qkv(self, h: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        hn = self.ln1(h)
        return self._split(self.wq(hn)), self._split(self.wk(hn)), self._split(self.wv(hn))

    def attend(self, h: Tensor, q: Tensor, k_all: Tensor, v_all: Tensor, mask: Optional[Tensor],
               need_weights: bool = True) -> Tuple[Tensor, Optional[Tensor]]:
        """Eqs. 6-8.  ``mask`` (bool, True = may attend) broadcasts to [B, A, nq, nk].

        With ``need_weights=False`` a fused attention kernel is used and no
        attention matrix is materialised (training and score-free policies).
        """
        if need_weights:
            logits = q @ k_all.transpose(-1, -2) / math.sqrt(self.dh)      # Eq. 7
            if mask is not None:
                logits = logits.masked_fill(~mask, float("-inf"))
            attn = torch.softmax(logits, dim=-1)                           # Eq. 6
            o = attn @ v_all                                               # Eq. 8
        else:
            attn = None
            o = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask)
        B, _, nq, _ = o.shape
        h = h + self.wo(o.transpose(1, 2).reshape(B, nq, -1))
        h = h + self.mlp(self.ln2(h))
        return h, attn


def fourier_space_embedding(gy: int, gx: int, d: int, periodic_y: bool = True) -> Tensor:
    """Plane-wave features of the patch grid in the first d/2 dimensions.

    With ``periodic_y=False`` (latitude-longitude grids) the meridional phase
    covers half a period over the grid, so the first and the last row of patches
    - the two polar caps - do not look like neighbours.
    """
    d_s = d // 2
    ks = [(kx, ky) for kx in range(0, gx // 2 + 1) for ky in range(-(gy // 2) + 1, gy // 2 + 1)
          if (kx, ky) != (0, 0) and not (kx == 0 and ky < 0)]
    ks = sorted(ks, key=lambda k: (k[0] ** 2 + k[1] ** 2, k))[: d_s // 2]
    py, px = torch.meshgrid(torch.arange(gy), torch.arange(gx), indexing="ij")
    y_period = float(gy) if periodic_y else 2.0 * float(gy)
    emb = torch.zeros(gy * gx, d)
    for j, (kx, ky) in enumerate(ks):
        phase = 2.0 * math.pi * (kx * px / gx + ky * py / y_period).flatten()
        emb[:, 2 * j] = torch.cos(phase)
        emb[:, 2 * j + 1] = torch.sin(phase)
    return emb


def sinusoidal_time_embedding(max_T: int, d: int) -> Tensor:
    """Sinusoids with geometrically spaced periods in dimensions [d/2, 3d/4)."""
    d_s, d_t = d // 2, d // 4
    n_freq = d_t // 2
    periods = 2.0 * (float(max_T)) ** (torch.arange(n_freq) / max(1, n_freq - 1))
    t = torch.arange(max_T).unsqueeze(1)
    emb = torch.zeros(max_T, d)
    emb[:, d_s:d_s + 2 * n_freq:2] = torch.cos(2.0 * math.pi * t / periods)
    emb[:, d_s + 1:d_s + 2 * n_freq:2] = torch.sin(2.0 * math.pi * t / periods)
    return emb


class BlockCausalForecaster(nn.Module):
    """Patch encoder -> block-causal Transformer -> physical decoder."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.bc not in ("periodic", "latlon"):
            raise ValueError(f"unknown boundary type '{cfg.bc}'")
        if cfg.H % cfg.patch or cfg.W % cfg.patch:
            raise ValueError(f"grid {cfg.H} x {cfg.W} is not divisible by the patch size {cfg.patch}")
        self.cfg = cfg
        self.amp_dtype: Optional[torch.dtype] = None      # autocast dtype of both execution paths; None = off
        P, d = cfg.patch, cfg.d_model
        self.N = cfg.n_tokens
        # E_theta: one token per patch; with halo > 0 the encoder also sees a halo of
        # `halo` cells around its patch (needed to resolve sub-patch advection).
        self.encoder = nn.Conv2d(cfg.C, d, kernel_size=P + 2 * cfg.halo, stride=P)
        # e_p^space and e_t^time (Eq. 2): learnable, initialised with Fourier /
        # sinusoidal features living in disjoint sub-spaces of the token embedding.
        self.pos_space = nn.Parameter(fourier_space_embedding(cfg.H // P, cfg.W // P, d,
                                                              periodic_y=cfg.bc == "periodic"))
        self.pos_time = nn.Parameter(sinusoidal_time_embedding(cfg.max_T, d))
        self.blocks = nn.ModuleList(Block(d, cfg.n_heads, cfg.mlp_ratio) for _ in range(cfg.n_layers))
        self.ln_out = nn.LayerNorm(d)
        self.decoder = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, cfg.C * P * P))  # D_psi
        nn.init.zeros_(self.decoder[-1].weight)       # start from persistence: X_hat_{t+1} = X_t
        nn.init.zeros_(self.decoder[-1].bias)
        if cfg.stencil_lags:
            self.init_stencil_attention(cfg.stencil_lags, cfg.stencil_gain)

    @torch.no_grad()
    def init_stencil_attention(self, lags: Tuple[Tuple[int, ...], ...], gain: float) -> None:
        """Initialise attention heads as local spatiotemporal stencils (initialisation only).

        Head h of layer l starts by attending to its own patch neighbourhood at time lag
        ``lags[l][h]``.  This uses the shift property of the Fourier position features:
        with q = g [phi(p); psi(t)] and k = g [phi(p'); R(lag) psi(t')], where R rotates
        every sinusoid pair by its phase advance over ``lag`` steps,

            q . k = g^2 ( sum_j cos(k_j . (p - p')) + sum_m cos(theta_m (t - t' - lag)) ),

        which peaks at p' = p and t' = t - lag.  The attention is still exactly the
        dot-product attention of Eqs. 6-7 and W_Q, W_K remain ordinary free parameters;
        the initialisation (in the spirit of ConViT) only removes the long plateau before
        cross-time attention emerges in a ~0.1M-parameter model trained for minutes on CPU.
        """
        d, dh = self.cfg.d_model, self.cfg.d_model // self.cfg.n_heads
        d_s, n_freq = d // 2, (d // 4) // 2
        n_sp, n_tm = dh // 4, dh // 4                       # sinusoid pairs per head: space / time
        periods = 2.0 * (float(self.cfg.max_T)) ** (torch.arange(n_freq) / max(1, n_freq - 1))
        freq_idx = torch.linspace(0, n_freq - 1, n_tm).round().long().tolist()
        for l, blk in enumerate(self.blocks):
            if l >= len(lags):
                break
            wq = torch.randn(d, d) * 0.02
            wk = torch.randn(d, d) * 0.02
            for h, lag in enumerate(lags[l][: self.cfg.n_heads]):
                r0 = h * dh
                for j in range(2 * n_sp):                   # lowest spatial wavevectors (cos, sin)
                    wq[r0 + j, j] = gain
                    wk[r0 + j, j] = gain
                for m, jf in enumerate(freq_idx):
                    th = 2.0 * math.pi * lag / float(periods[jf])
                    a, b, r = d_s + 2 * jf, d_s + 2 * jf + 1, r0 + 2 * n_sp + 2 * m
                    wq[r, a] = gain
                    wq[r + 1, b] = gain
                    wk[r, a], wk[r, b] = gain * math.cos(th), -gain * math.sin(th)
                    wk[r + 1, a], wk[r + 1, b] = gain * math.sin(th), gain * math.cos(th)
            blk.wq.weight.copy_(wq)
            blk.wk.weight.copy_(wk)

    # ---- device and precision ------------------------------------------------ #
    @property
    def device(self) -> torch.device:
        return self.pos_space.device

    @property
    def kv_dtype(self) -> torch.dtype:
        """dtype of the cached keys / values: the autocast dtype if mixed precision is on."""
        return self.amp_dtype if self.amp_dtype is not None else self.pos_space.dtype

    def set_amp(self, dtype: Optional[torch.dtype]) -> "BlockCausalForecaster":
        """Switch automatic mixed precision on (``torch.bfloat16`` / ``torch.float16``) or off (``None``)."""
        if dtype is not None and dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("mixed precision supports torch.bfloat16 and torch.float16")
        self.amp_dtype = dtype
        return self

    def _autocast(self):
        if self.amp_dtype is None:
            return contextlib.nullcontext()
        return torch.amp.autocast(self.pos_space.device.type, dtype=self.amp_dtype)

    # ---- patch <-> grid ---------------------------------------------------- #
    def patchify(self, x: Tensor) -> Tensor:
        """[B, C, H, W] -> [B, N, C*P*P]; patch index p = py * (W/P) + px."""
        B, C, H, W = x.shape
        P = self.cfg.patch
        x = x.view(B, C, H // P, P, W // P, P).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, self.N, C * P * P)

    def unpatchify(self, y: Tensor) -> Tensor:
        B = y.shape[0]
        C, H, W, P = self.cfg.C, self.cfg.H, self.cfg.W, self.cfg.patch
        y = y.view(B, H // P, W // P, C, P, P).permute(0, 3, 1, 4, 2, 5)
        return y.reshape(B, C, H, W)

    def embed(self, x: Tensor, t_idx: int) -> Tensor:
        """Eq. 2: z_{t,p} = E_theta(X_t|P_p) + e_p^space + e_t^time."""
        halo = self.cfg.halo
        if halo > 0 and self.cfg.bc == "latlon":
            x = F.pad(x, (halo, halo, 0, 0), mode="circular")         # periodic in longitude
            x = F.pad(x, (0, 0, halo, halo), mode="replicate")        # closed in latitude
        elif halo > 0:
            x = F.pad(x, (halo,) * 4, mode="circular")
        tok = self.encoder(x).flatten(2).transpose(1, 2)          # [B, N, d], p = py * (W/P) + px
        return tok + self.pos_space + self.pos_time[t_idx]

    def decode(self, h: Tensor, x_t: Tensor) -> Tensor:
        """Eq. 9 with a residual connection: X_hat_{t+1} = X_t + D_psi(H_t)."""
        return x_t + self.unpatchify(self.decoder(self.ln_out(h)))

    def empty_cache(self, batch: int, ref: Optional[Tensor] = None, capacity: Optional[int] = None) -> AnyKVCache:
        """Empty cache in the key / value dtype of the backbone.

        With ``capacity`` (tokens) a preallocated ``StaticKVCache`` is returned;
        otherwise the functional ``KVCache``.
        """
        p = self.pos_space if ref is None else ref
        dtype = self.kv_dtype if ref is None else ref.dtype
        shape = (batch, self.cfg.n_layers, self.cfg.n_heads, capacity or 0, self.cfg.d_model // self.cfg.n_heads)
        if capacity is not None:
            return StaticKVCache(p.new_zeros(shape, dtype=dtype), p.new_zeros(shape, dtype=dtype))
        return KVCache(p.new_zeros(shape, dtype=dtype), p.new_zeros(shape, dtype=dtype))

    # ---- teacher-forced pass over several steps ------------------------------ #
    def forward_sequence(self, x_seq: Tensor, t0: int = 0, return_kv: bool = False,
                         prefix: Optional[KVCache] = None):
        """``x_seq``: [B, T, C, H, W] (normalised).  Returns predictions for the
        next field at every step, [B, T, C, H, W], and optionally the KV cache
        holding all blocks.

        ``prefix`` holds the keys / values of earlier blocks (time indices
        < ``t0``); every token of ``x_seq`` attends to all of them in addition
        to the block-causal part of the sequence itself.  The prefix is used as
        given - if it was computed without gradients, no gradient flows into
        the earlier blocks (see ``prefill``).
        """
        B, T = x_seq.shape[:2]
        N = self.N
        times = torch.arange(T, device=x_seq.device).repeat_interleave(N)
        mask = times[None, :] <= times[:, None]                              # key time <= query time
        n_p = 0 if prefix is None else prefix.n_tokens
        if n_p:
            mask = torch.cat([mask.new_ones(T * N, n_p), mask], dim=1)
        mask = mask.view(1, 1, T * N, n_p + T * N)
        ks, vs = [], []
        with self._autocast():
            h = torch.cat([self.embed(x_seq[:, j], t0 + j) for j in range(T)], dim=1)
            for l, blk in enumerate(self.blocks):
                q, k, v = blk.qkv(h)
                if n_p:
                    k_all = torch.cat([prefix.k[:, l].to(k.dtype), k], dim=2)
                    v_all = torch.cat([prefix.v[:, l].to(v.dtype), v], dim=2)
                else:
                    k_all, v_all = k, v
                h, _ = blk.attend(h, q, k_all, v_all, mask, need_weights=False)
                ks.append(k_all)
                vs.append(v_all)
            flat = h.reshape(B * T, N, -1)
            pred = self.decode(flat, x_seq.reshape(B * T, *x_seq.shape[2:])).view_as(x_seq)
        pred = pred.to(x_seq.dtype)
        if return_kv:
            return pred, KVCache(torch.stack(ks, dim=1), torch.stack(vs, dim=1))
        return pred

    @torch.no_grad()
    def prefill(self, x_seq: Tensor, t0: int = 0, chunk: int = 8) -> Optional[KVCache]:
        """Keys / values of the blocks of ``x_seq`` [B, P, C, H, W], computed without gradients.

        The sequence is processed ``chunk`` blocks at a time, each chunk
        attending to everything before it, so the attention matrices stay
        small however long the history is.  Used by the truncated-gradient
        training of long contexts; returns ``None`` for an empty sequence.
        """
        cache: Optional[KVCache] = None
        for j in range(0, x_seq.shape[1], max(1, chunk)):
            _, cache = self.forward_sequence(x_seq[:, j:j + chunk], t0 + j, return_kv=True, prefix=cache)
        return cache

    # ---- one autoregressive step with a (possibly compressed) cache ---------- #
    def step(self, x_t: Tensor, t_idx: int, cache: AnyKVCache, key_mask: Optional[Tensor] = None,
             need_relevance: bool = True, profiler: Any = None) -> StepOutput:
        """Process block ``t_idx`` against the candidate set ``A_t = C_{t-1} U I_t``.

        ``key_mask`` ([B, n_cache] bool, True = usable) removes cached tokens
        from every layer and head; it is only used by the offline counterfactual
        oracle analysis (Eq. 56), never by a cache policy.

        With a ``StaticKVCache`` the keys / values of the entering block are
        written into the preallocated buffer and attention reads the candidate
        set through views (no concatenation); the caller then ``commit``s the
        block.  With a ``KVCache`` they are returned in ``StepOutput``.
        """
        prof = NULL_PROFILER if profiler is None else profiler
        B = x_t.shape[0]
        n_c = cache.n_tokens
        static = cache.is_static
        mask = None
        if key_mask is not None:
            full = torch.cat([key_mask, key_mask.new_ones(B, self.N)], dim=1)
            mask = full.view(B, 1, 1, n_c + self.N).expand(B, 1, self.N, n_c + self.N)
        ks, vs = [], []
        with self._autocast():
            h = self.embed(x_t, t_idx)
            relevance = h.new_zeros(B, n_c + self.N) if need_relevance else None
            for l, blk in enumerate(self.blocks):
                q, k, v = blk.qkv(h)
                if static:
                    cache.write(l, k, v)
                    k_all, v_all = cache.layer(l, n_c + self.N)
                else:
                    k_all = torch.cat([cache.k[:, l], k], dim=2)
                    v_all = torch.cat([cache.v[:, l], v], dim=2)
                    ks.append(k)
                    vs.append(v)
                h, attn = blk.attend(h, q, k_all, v_all, mask, need_weights=need_relevance)
                if need_relevance:
                    with prof.phase("attention"):
                        relevance = relevance + attn.mean(dim=(1, 2))     # mean over heads and queries
            if need_relevance:
                relevance = relevance / len(self.blocks)              # mean over layers  (Eq. 16)
            pred = self.decode(h, x_t)
        pred = pred.to(x_t.dtype)
        if static:
            return StepOutput(pred, None, None, relevance)
        return StepOutput(pred, torch.stack(ks, dim=1), torch.stack(vs, dim=1), relevance)

    # ---- differentiable full-cache rollout (training only) ------------------- #
    def rollout_train(self, x_ctx: Tensor, K: int, t0: int = 0,
                      prefix: Optional[KVCache] = None) -> Tuple[Tensor, Tensor]:
        """Teacher-forced context pass followed by a K-step autoregressive rollout
        with the full cache.  Returns (context one-step predictions [B, L-1, ...],
        rollout predictions [B, K, ...]).  ``t0`` is the time index of the first
        frame of ``x_ctx``; ``prefix`` optionally holds earlier blocks (see
        ``forward_sequence``), in which case ``x_ctx`` is the differentiable tail
        of the context."""
        L = x_ctx.shape[1]
        pred_ctx, cache = self.forward_sequence(x_ctx, t0, return_kv=True, prefix=prefix)
        preds = [pred_ctx[:, -1]]
        for j in range(1, K):
            out = self.step(preds[-1], t0 + L + j - 1, cache, need_relevance=False)
            cache = cache.append(out.k_new, out.v_new)
            preds.append(out.pred)
        return pred_ctx[:, :-1], torch.stack(preds, dim=1)


# --------------------------------------------------------------------------- #
# Backbone training (Section 2.8)
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    tf_steps: int = 600          # teacher-forced warm-up steps (one-step loss on observed prefixes)
    ro_steps: int = 300          # rollout steps optimising Eq. 25 on K-step autoregressive rollouts
    batch: int = 8
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup: int = 40
    grad_clip: float = 1.0
    L: int = 10                  # observed context length
    K: int = 15                  # rollout horizon
    tf_min_len: int = 6          # shortest observed prefix used in the warm-up
    ramp_frac: float = 0.4       # fraction of the rollout phase used to ramp the rollout length to K
    ctx_weight: float = 1.0      # weight of the teacher-forced one-step term on context frames
    input_noise: float = 0.02    # std of Gaussian input noise in the warm-up (normalised units)
    beta_s: float = 0.0          # spatial-gradient regulariser   (Eq. 27)
    beta_r: float = 0.0          # governing-equation regulariser (Eq. 28)
    augment: bool = True         # periodic shifts, flips, transpose (symmetries of the PDE family)
    seed: int = 0
    random_t0: bool = False      # draw the time index of the first frame at random (training windows shorter
                                 # than the context used at inference still visit every time embedding)
    grad_frames: int = 0         # > 0: truncated-gradient training of long contexts - only the last
                                 # `grad_frames` observed frames (and the rollout) carry gradients; the
                                 # earlier history enters through keys / values computed without gradients
    prefix_chunk: int = 8        # blocks per no-gradient chunk of that earlier history

    @property
    def steps(self) -> int:
        return self.tf_steps + self.ro_steps

    def to_dict(self) -> Dict:
        return asdict(self)


def augment_batch(fields: Tensor, vel: Tensor, gen: torch.Generator) -> Tuple[Tensor, Tensor]:
    """Random symmetry of the periodic ARD family, applied to fields and wind.

    fields [B, T, C, H, W]; vel [B, T, 2, h, w] with (h, w) = (H, W) or (1, 1).
    Per-sample periodic shifts plus one flip / transpose draw per batch.  The
    draws come from the host generator; the tensor operations run on the device
    of ``fields``.
    """
    B = fields.shape[0]
    uniform = vel.shape[-1] == 1 and vel.shape[-2] == 1
    f_out, v_out = [], []
    for b in range(B):
        sx = int(torch.randint(0, fields.shape[-1], (1,), generator=gen))
        sy = int(torch.randint(0, fields.shape[-2], (1,), generator=gen))
        f_out.append(torch.roll(fields[b], shifts=(sy, sx), dims=(-2, -1)))
        v_out.append(vel[b] if uniform else torch.roll(vel[b], shifts=(sy, sx), dims=(-2, -1)))
    f, v = torch.stack(f_out), torch.stack(v_out)
    U, V = v[..., 0, :, :], v[..., 1, :, :]
    if bool(torch.randint(0, 2, (1,), generator=gen)):           # x -> -x
        f = torch.flip(f, dims=(-1,))
        U, V = -torch.flip(U, dims=(-1,)), torch.flip(V, dims=(-1,))
    if bool(torch.randint(0, 2, (1,), generator=gen)):           # y -> -y
        f = torch.flip(f, dims=(-2,))
        U, V = torch.flip(U, dims=(-2,)), -torch.flip(V, dims=(-2,))
    if fields.shape[-1] == fields.shape[-2] and bool(torch.randint(0, 2, (1,), generator=gen)):  # x <-> y
        f = f.transpose(-1, -2)
        U, V = V.transpose(-1, -2), U.transpose(-1, -2)
    return f.contiguous(), torch.stack([U, V], dim=-3).contiguous()


def _physics_terms(pred: Tensor, target: Tensor, x_prev: Tensor, vel: Optional[Tensor], norm: Normalizer,
                   pde: Any, tcfg: TrainConfig) -> Dict[str, Tensor]:
    """L_spat (Eq. 27) and L_pde (Eq. 28) in channel-normalised units.

    ``pred`` / ``target`` are normalised fields [B, n, C, H, W]; ``x_prev`` holds
    the physical-unit field preceding each prediction; ``vel`` the wind at the
    time of each predicted frame.  ``pde`` is the ``PDEConfig`` of the simulated
    system or any physics object with a ``train_terms`` method (e.g.
    ``diagnostics.AtmosphericPhysics`` for latitude-longitude fields).  The
    terms are evaluated in float32 whatever the autocast mode of the backbone.
    """
    if not isinstance(pde, PDEConfig):
        return pde.train_terms(pred, target, x_prev, vel, norm, tcfg)
    out: Dict[str, Tensor] = {}
    if tcfg.beta_s > 0:
        out["spat"] = (pde_sim.grad(pred, pde.dx) - pde_sim.grad(target, pde.dx)).pow(2).mean()
    if tcfg.beta_r > 0:
        res = pde_sim.pde_residual(norm.decode(pred), x_prev, vel, pde)
        out["pde"] = (res * pde.dt_frame / norm.stats(res)[1]).pow(2).mean()
    return out


def _total(losses: Dict[str, Tensor], tcfg: TrainConfig) -> Tensor:
    total = losses["data"]
    total = total + tcfg.ctx_weight * losses.get("ctx", 0.0)
    return total + tcfg.beta_s * losses.get("spat", 0.0) + tcfg.beta_r * losses.get("pde", 0.0)


def teacher_forced_losses(model: BlockCausalForecaster, norm: Normalizer, pde: Any, fields: Tensor,
                          vel: Optional[Tensor], tcfg: TrainConfig, gen: Optional[torch.Generator] = None,
                          t0: int = 0) -> Dict[str, Tensor]:
    """Warm-up objective: one-step predictions from an observed prefix (full history).

    ``fields``: [B, T', C, H, W] physical units; predictions are made for frames 1..T'-1.
    ``gen`` draws the input noise and must live on the device of ``fields``.
    """
    z = norm.encode(fields)
    z_in = z[:, :-1]
    if tcfg.input_noise > 0:
        z_in = z_in + tcfg.input_noise * torch.randn(z_in.shape, generator=gen, device=z_in.device, dtype=z_in.dtype)
    P = _prefix_frames(z_in.shape[1], tcfg)
    if P == 0:
        pred = model.forward_sequence(z_in, t0)
    else:                                         # history without gradients, loss on the last frames
        prefix = model.prefill(z_in[:, :P], t0, tcfg.prefix_chunk)
        pred = model.forward_sequence(z_in[:, P:], t0 + P, prefix=prefix)
    target = z[:, 1 + P:]
    losses = {"data": (pred - target).pow(2).mean()}
    losses.update(_physics_terms(pred, target, fields[:, P:-1], None if vel is None else vel[:, 1 + P:],
                                 norm, pde, tcfg))
    losses["total"] = _total(losses, tcfg)
    return losses


def _prefix_frames(n_frames: int, tcfg: TrainConfig) -> int:
    """Number of leading frames processed without gradients (0 = gradients through the whole window)."""
    return max(0, n_frames - tcfg.grad_frames) if tcfg.grad_frames > 0 else 0


def rollout_losses(model: BlockCausalForecaster, norm: Normalizer, pde: Any, fields: Tensor,
                   vel: Optional[Tensor], tcfg: TrainConfig, K_cur: int, t0: int = 0) -> Dict[str, Tensor]:
    """Eq. 25: L_train = L_data + beta_s L_spat + beta_r L_pde on a rollout of length ``K_cur``.

    ``fields``: [B, >= L + K_cur, C, H, W] physical units.  The residual of
    Eq. 28 is evaluated on consecutive predicted fields, starting from the
    latest observed field.  All terms are in channel-normalised units.
    """
    L = tcfg.L
    z = norm.encode(fields)
    P = _prefix_frames(L, tcfg)
    prefix = model.prefill(z[:, :P], t0, tcfg.prefix_chunk) if P else None
    pred_ctx, pred_roll = model.rollout_train(z[:, P:L], K_cur, t0 + P, prefix)
    target = z[:, L:L + K_cur]
    losses = {"data": (pred_roll - target).pow(2).mean()}                         # Eq. 26
    if tcfg.ctx_weight > 0 and L - P > 1:
        losses["ctx"] = (pred_ctx - z[:, P + 1:L]).pow(2).mean()
    x_prev = torch.cat([fields[:, L - 1:L], norm.decode(pred_roll[:, :-1])], dim=1)
    losses.update(_physics_terms(pred_roll, target, x_prev, None if vel is None else vel[:, L:L + K_cur],
                                 norm, pde, tcfg))
    losses["total"] = _total(losses, tcfg)
    return losses


def train_backbone(model: BlockCausalForecaster, norm: Normalizer, pde: Any,
                   train: Union[Dict[str, Tensor], Iterable[Dict[str, Tensor]], None], tcfg: TrainConfig,
                   log: Optional[Callable[[str], None]] = print, log_every: int = 50,
                   runtime: Optional[Runtime] = None) -> List[Dict[str, float]]:
    """Train the forecasting backbone; the caller freezes it afterwards (Eq. 29).

    Phase 1 (``tf_steps``): teacher-forced one-step warm-up on observed prefixes
    that always start at the first frame of a training window (the model is
    never trained with a truncated history).  Phase 2 (``ro_steps``): the
    rollout objective of Eqs. 25-28 with context length L and a rollout length
    ramped up to K.

    ``train`` is either a split of stored trajectories (``{"fields": [n, T, C,
    H, W], "vel": ...}``), which is wrapped in a ``DataLoader`` that samples
    trajectories with replacement, or any iterable of batches ``{"fields": [B,
    T, C, H, W], ...}`` such as a ``DataLoader`` over ERA5 windows.  Batches are
    moved to the device of the model with non-blocking copies.  The backbone's
    own mixed-precision mode (``model.set_amp``) applies to every forward pass;
    with fp16 on CUDA the loss is scaled by a ``GradScaler``.

    With ``runtime.num_workers == 0`` on the CPU this reproduces the original
    in-memory training loop bit for bit.
    """
    device = model.pos_space.device
    if runtime is None:
        runtime = Runtime(device, "fp32", None, "fp32", 0, False)
        if model.amp_dtype is not None:
            runtime.amp, runtime.amp_dtype = ("bf16" if model.amp_dtype == torch.bfloat16 else "fp16"), model.amp_dtype
    gen = torch.Generator().manual_seed(tcfg.seed)                  # host draws: batches, augmentation, lengths
    noise_gen = gen if device.type == "cpu" else make_generator(device, tcfg.seed)      # device draws: input noise
    if isinstance(train, dict):
        dataset = TrajectoryDataset(train)
        loader = make_loader(dataset, batch_sampler=ReplacementBatchSampler(len(dataset), tcfg.batch, gen),
                             num_workers=runtime.num_workers, device=device, seed=tcfg.seed)
    else:
        loader = train
    batches = endless(loader)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, betas=(0.9, 0.99), weight_decay=tcfg.weight_decay)
    scaler = runtime.grad_scaler()

    def lr_at(step: int) -> float:
        if step < tcfg.warmup:
            return tcfg.lr * (step + 1) / tcfg.warmup
        prog = (step - tcfg.warmup) / max(1, tcfg.steps - tcfg.warmup)
        return tcfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    history: List[Dict[str, float]] = []
    model.train()
    t_start = time.time()
    ramp = max(1, int(tcfg.ramp_frac * tcfg.ro_steps))
    for step in range(tcfg.steps):
        batch = next(batches)
        f = batch["fields"].to(device, non_blocking=True)
        v = batch["vel"].to(device, non_blocking=True) if batch.get("vel") is not None else None
        T = f.shape[1]
        if tcfg.augment:
            f, v = augment_batch(f, v, gen)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        if step < tcfg.tf_steps:
            T_cur = int(torch.randint(tcfg.tf_min_len, T + 1, (1,), generator=gen))
            t0 = int(torch.randint(0, model.cfg.max_T - T_cur + 2, (1,), generator=gen)) if tcfg.random_t0 else 0
            losses = teacher_forced_losses(model, norm, pde, f[:, :T_cur], None if v is None else v[:, :T_cur],
                                           tcfg, noise_gen, t0)
            phase, K_cur = "tf", T_cur - 1
        else:
            K_cur = min(tcfg.K, 2 + ((tcfg.K - 2) * (step - tcfg.tf_steps)) // ramp)
            t0 = (int(torch.randint(0, model.cfg.max_T - (tcfg.L + K_cur) + 2, (1,), generator=gen))
                  if tcfg.random_t0 else 0)
            losses = rollout_losses(model, norm, pde, f, v, tcfg, K_cur, t0)
            phase = "ro"
        opt.zero_grad(set_to_none=True)
        scaler.scale(losses["total"]).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        if step % log_every == 0 or step == tcfg.steps - 1:
            rec = {"step": step, "phase": phase, "len": K_cur, "time_s": time.time() - t_start,
                   **{k: float(val.detach()) for k, val in losses.items()}}
            if device.type == "cuda":
                rec["peak_mem_mb"] = torch.cuda.max_memory_allocated(device) / 2 ** 20
            history.append(rec)
            if log is not None:
                log("  step {step:4d} [{phase} len={len:2d}]  ".format(**rec)
                    + "  ".join(f"{k}={rec[k]:.4f}" for k in losses) + f"  [{rec['time_s']:.0f}s]"
                    + (f"  peak {rec['peak_mem_mb']:.0f} MiB" if "peak_mem_mb" in rec else ""))
    model.eval()
    return history


def freeze(model: nn.Module) -> nn.Module:
    """Theta_PhysCache = Theta_Full = Theta*  (Eq. 29): no parameter is ever updated again."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
