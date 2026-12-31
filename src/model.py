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
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import pde_sim
from .pde_sim import PDEConfig

Tensor = torch.Tensor


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
class Normalizer:
    """Channel-wise standardisation with training-set statistics."""

    def __init__(self, mean: Tensor, std: Tensor):
        self.mean = mean.view(-1, 1, 1).clone()
        self.std = std.view(-1, 1, 1).clone()

    def to(self, ref: Tensor) -> "Normalizer":
        return Normalizer(self.mean.to(ref).flatten(), self.std.to(ref).flatten())

    def encode(self, x: Tensor) -> Tensor:
        return (x - self.mean.to(x)) / self.std.to(x)

    def decode(self, z: Tensor) -> Tensor:
        return z * self.std.to(z) + self.mean.to(z)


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
    halo: int = 2          # periodic halo (grid cells) seen by the patch encoder; 0 = plain linear patch embedding
    # Structured attention initialisation (see `init_stencil_attention`); () disables it.
    stencil_lags: Tuple[Tuple[int, ...], ...] = ((0, 1, 2, 3), (1, 2, 7, 8), (0, 1, 7, 8))
    stencil_gain: float = 2.0

    @property
    def n_tokens(self) -> int:
        return (self.H // self.patch) * (self.W // self.patch)

    def to_dict(self) -> Dict:
        return asdict(self)


class KVCache:
    """Persistent key / value store: ``[batch, layers, heads, tokens, head_dim]``."""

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


@dataclass
class StepOutput:
    pred: Tensor                 # [B, C, H, W]  normalised prediction X_hat_{t+1}
    k_new: Tensor                # [B, D, A, N, dh]
    v_new: Tensor                # [B, D, A, N, dh]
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


def fourier_space_embedding(gy: int, gx: int, d: int) -> Tensor:
    """Plane-wave features of the periodic patch grid in the first d/2 dimensions."""
    d_s = d // 2
    ks = [(kx, ky) for kx in range(0, gx // 2 + 1) for ky in range(-(gy // 2) + 1, gy // 2 + 1)
          if (kx, ky) != (0, 0) and not (kx == 0 and ky < 0)]
    ks = sorted(ks, key=lambda k: (k[0] ** 2 + k[1] ** 2, k))[: d_s // 2]
    py, px = torch.meshgrid(torch.arange(gy), torch.arange(gx), indexing="ij")
    emb = torch.zeros(gy * gx, d)
    for j, (kx, ky) in enumerate(ks):
        phase = 2.0 * math.pi * (kx * px / gx + ky * py / gy).flatten()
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
        self.cfg = cfg
        P, d = cfg.patch, cfg.d_model
        self.N = cfg.n_tokens
        # E_theta: one token per patch; with halo > 0 the encoder also sees a periodic
        # halo of `halo` cells around its patch (needed to resolve sub-patch advection).
        self.encoder = nn.Conv2d(cfg.C, d, kernel_size=P + 2 * cfg.halo, stride=P)
        # e_p^space and e_t^time (Eq. 2): learnable, initialised with periodic Fourier /
        # sinusoidal features living in disjoint sub-spaces of the token embedding.
        self.pos_space = nn.Parameter(fourier_space_embedding(cfg.H // P, cfg.W // P, d))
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
        if self.cfg.halo > 0:
            x = F.pad(x, (self.cfg.halo,) * 4, mode="circular")
        tok = self.encoder(x).flatten(2).transpose(1, 2)          # [B, N, d], p = py * (W/P) + px
        return tok + self.pos_space + self.pos_time[t_idx]

    def decode(self, h: Tensor, x_t: Tensor) -> Tensor:
        """Eq. 9 with a residual connection: X_hat_{t+1} = X_t + D_psi(H_t)."""
        return x_t + self.unpatchify(self.decoder(self.ln_out(h)))

    def empty_cache(self, batch: int, ref: Optional[Tensor] = None) -> KVCache:
        p = self.pos_space if ref is None else ref
        shape = (batch, self.cfg.n_layers, self.cfg.n_heads, 0, self.cfg.d_model // self.cfg.n_heads)
        return KVCache(p.new_zeros(shape), p.new_zeros(shape))

    # ---- teacher-forced pass over several steps ------------------------------ #
    def forward_sequence(self, x_seq: Tensor, t0: int = 0, return_kv: bool = False):
        """``x_seq``: [B, T, C, H, W] (normalised).  Returns predictions for the
        next field at every step, [B, T, C, H, W], and optionally the KV cache
        holding all T blocks."""
        B, T = x_seq.shape[:2]
        N = self.N
        h = torch.cat([self.embed(x_seq[:, j], t0 + j) for j in range(T)], dim=1)
        times = torch.arange(T, device=x_seq.device).repeat_interleave(N)
        mask = (times[None, :] <= times[:, None]).view(1, 1, T * N, T * N)   # key time <= query time
        ks, vs = [], []
        for blk in self.blocks:
            q, k, v = blk.qkv(h)
            h, _ = blk.attend(h, q, k, v, mask, need_weights=False)
            ks.append(k)
            vs.append(v)
        flat = h.reshape(B * T, N, -1)
        pred = self.decode(flat, x_seq.reshape(B * T, *x_seq.shape[2:])).view_as(x_seq)
        if return_kv:
            return pred, KVCache(torch.stack(ks, dim=1), torch.stack(vs, dim=1))
        return pred

    # ---- one autoregressive step with a (possibly compressed) cache ---------- #
    def step(self, x_t: Tensor, t_idx: int, cache: KVCache, key_mask: Optional[Tensor] = None,
             need_relevance: bool = True) -> StepOutput:
        """Process block ``t_idx`` against the candidate set ``A_t = C_{t-1} U I_t``.

        ``key_mask`` ([B, n_cache] bool, True = usable) removes cached tokens
        from every layer and head; it is only used by the offline counterfactual
        oracle analysis (Eq. 56), never by a cache policy.
        """
        B = x_t.shape[0]
        n_c = cache.n_tokens
        h = self.embed(x_t, t_idx)
        mask = None
        if key_mask is not None:
            full = torch.cat([key_mask, key_mask.new_ones(B, self.N)], dim=1)
            mask = full.view(B, 1, 1, n_c + self.N).expand(B, 1, self.N, n_c + self.N)
        relevance = h.new_zeros(B, n_c + self.N) if need_relevance else None
        ks, vs = [], []
        for l, blk in enumerate(self.blocks):
            q, k, v = blk.qkv(h)
            k_all = torch.cat([cache.k[:, l], k], dim=2)
            v_all = torch.cat([cache.v[:, l], v], dim=2)
            h, attn = blk.attend(h, q, k_all, v_all, mask, need_weights=need_relevance)
            if need_relevance:
                relevance = relevance + attn.mean(dim=(1, 2))     # mean over heads and queries
            ks.append(k)
            vs.append(v)
        if need_relevance:
            relevance = relevance / len(self.blocks)              # mean over layers  (Eq. 16)
        return StepOutput(self.decode(h, x_t), torch.stack(ks, dim=1), torch.stack(vs, dim=1), relevance)

    # ---- differentiable full-cache rollout (training only) ------------------- #
    def rollout_train(self, x_ctx: Tensor, K: int) -> Tuple[Tensor, Tensor]:
        """Teacher-forced context pass followed by a K-step autoregressive rollout
        with the full cache.  Returns (context one-step predictions [B, L-1, ...],
        rollout predictions [B, K, ...])."""
        L = x_ctx.shape[1]
        pred_ctx, cache = self.forward_sequence(x_ctx, 0, return_kv=True)
        preds = [pred_ctx[:, -1]]
        for j in range(1, K):
            out = self.step(preds[-1], L + j - 1, cache, need_relevance=False)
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

    @property
    def steps(self) -> int:
        return self.tf_steps + self.ro_steps

    def to_dict(self) -> Dict:
        return asdict(self)


def augment_batch(fields: Tensor, vel: Tensor, gen: torch.Generator) -> Tuple[Tensor, Tensor]:
    """Random symmetry of the periodic ARD family, applied to fields and wind.

    fields [B, T, C, H, W]; vel [B, T, 2, h, w] with (h, w) = (H, W) or (1, 1).
    Per-sample periodic shifts plus one flip / transpose draw per batch.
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


def _physics_terms(pred: Tensor, target: Tensor, x_prev: Tensor, vel: Tensor, norm: Normalizer,
                   pde: PDEConfig, tcfg: TrainConfig) -> Dict[str, Tensor]:
    """L_spat (Eq. 27) and L_pde (Eq. 28) in channel-normalised units.

    ``pred`` / ``target`` are normalised fields [B, n, C, H, W]; ``x_prev`` holds
    the physical-unit field preceding each prediction; ``vel`` the wind at the
    time of each predicted frame.
    """
    out: Dict[str, Tensor] = {}
    if tcfg.beta_s > 0:
        out["spat"] = (pde_sim.grad(pred, pde.dx) - pde_sim.grad(target, pde.dx)).pow(2).mean()
    if tcfg.beta_r > 0:
        res = pde_sim.pde_residual(norm.decode(pred), x_prev, vel, pde)
        out["pde"] = (res * pde.dt_frame / norm.std.to(res)).pow(2).mean()
    return out


def _total(losses: Dict[str, Tensor], tcfg: TrainConfig) -> Tensor:
    total = losses["data"]
    total = total + tcfg.ctx_weight * losses.get("ctx", 0.0)
    return total + tcfg.beta_s * losses.get("spat", 0.0) + tcfg.beta_r * losses.get("pde", 0.0)


def teacher_forced_losses(model: BlockCausalForecaster, norm: Normalizer, pde: PDEConfig, fields: Tensor,
                          vel: Tensor, tcfg: TrainConfig, gen: Optional[torch.Generator] = None) -> Dict[str, Tensor]:
    """Warm-up objective: one-step predictions from an observed prefix (full history).

    ``fields``: [B, T', C, H, W] physical units; predictions are made for frames 1..T'-1.
    """
    z = norm.encode(fields)
    z_in = z[:, :-1]
    if tcfg.input_noise > 0:
        z_in = z_in + tcfg.input_noise * torch.randn(z_in.shape, generator=gen)
    pred = model.forward_sequence(z_in)
    target = z[:, 1:]
    losses = {"data": (pred - target).pow(2).mean()}
    losses.update(_physics_terms(pred, target, fields[:, :-1], vel[:, 1:], norm, pde, tcfg))
    losses["total"] = _total(losses, tcfg)
    return losses


def rollout_losses(model: BlockCausalForecaster, norm: Normalizer, pde: PDEConfig, fields: Tensor,
                   vel: Tensor, tcfg: TrainConfig, K_cur: int) -> Dict[str, Tensor]:
    """Eq. 25: L_train = L_data + beta_s L_spat + beta_r L_pde on a rollout of length ``K_cur``.

    ``fields``: [B, >= L + K_cur, C, H, W] physical units.  The residual of
    Eq. 28 is evaluated on consecutive predicted fields, starting from the
    latest observed field.  All terms are in channel-normalised units.
    """
    L = tcfg.L
    z = norm.encode(fields)
    pred_ctx, pred_roll = model.rollout_train(z[:, :L], K_cur)
    target = z[:, L:L + K_cur]
    losses = {"data": (pred_roll - target).pow(2).mean()}                         # Eq. 26
    if tcfg.ctx_weight > 0 and L > 1:
        losses["ctx"] = (pred_ctx - z[:, 1:L]).pow(2).mean()
    x_prev = torch.cat([fields[:, L - 1:L], norm.decode(pred_roll[:, :-1])], dim=1)
    losses.update(_physics_terms(pred_roll, target, x_prev, vel[:, L:L + K_cur], norm, pde, tcfg))
    losses["total"] = _total(losses, tcfg)
    return losses


def train_backbone(model: BlockCausalForecaster, norm: Normalizer, pde: PDEConfig, train: Dict[str, Tensor],
                   tcfg: TrainConfig, log: Optional[Callable[[str], None]] = print,
                   log_every: int = 50) -> List[Dict[str, float]]:
    """Train the forecasting backbone; the caller freezes it afterwards (Eq. 29).

    Phase 1 (``tf_steps``): teacher-forced one-step warm-up on observed prefixes
    that always start at the first frame (the model is never trained with a
    truncated history).  Phase 2 (``ro_steps``): the rollout objective of
    Eqs. 25-28 with context length L and a rollout length ramped up to K.
    """
    gen = torch.Generator().manual_seed(tcfg.seed)
    fields, vel = train["fields"], train["vel"]
    n, T = fields.shape[:2]
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, betas=(0.9, 0.99), weight_decay=tcfg.weight_decay)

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
        idx = torch.randint(0, n, (tcfg.batch,), generator=gen)
        f, v = fields[idx], vel[idx]
        if tcfg.augment:
            f, v = augment_batch(f, v, gen)
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        if step < tcfg.tf_steps:
            T_cur = int(torch.randint(tcfg.tf_min_len, T + 1, (1,), generator=gen))
            losses = teacher_forced_losses(model, norm, pde, f[:, :T_cur], v[:, :T_cur], tcfg, gen)
            phase, K_cur = "tf", T_cur - 1
        else:
            K_cur = min(tcfg.K, 2 + ((tcfg.K - 2) * (step - tcfg.tf_steps)) // ramp)
            losses = rollout_losses(model, norm, pde, f, v, tcfg, K_cur)
            phase = "ro"
        opt.zero_grad(set_to_none=True)
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        opt.step()
        if step % log_every == 0 or step == tcfg.steps - 1:
            rec = {"step": step, "phase": phase, "len": K_cur, "time_s": time.time() - t_start,
                   **{k: float(val.detach()) for k, val in losses.items()}}
            history.append(rec)
            if log is not None:
                log("  step {step:4d} [{phase} len={len:2d}]  ".format(**rec)
                    + "  ".join(f"{k}={rec[k]:.4f}" for k in losses) + f"  [{rec['time_s']:.0f}s]")
    model.eval()
    return history


def freeze(model: nn.Module) -> nn.Module:
    """Theta_PhysCache = Theta_Full = Theta*  (Eq. 29): no parameter is ever updated again."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
