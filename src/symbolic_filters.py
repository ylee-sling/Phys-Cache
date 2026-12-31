"""Four training-free *symbolic filter* extensions of PhysCache.

Each module is an explicit, closed-form rule derived from the governing
equation; none has trainable parameters and all are calibrated from training
data only.  They are composable and plug into `cache_policies.PhysCache`:

  1. DynamicRegimeSymbolicGate        weight level
       regime-dependent diagnostic weights w_m(Pe_i, Da_i) and an age-aware
       mixing schedule lambda(t - s) replacing the static scalars of Eqs. 15 / 20.
  2. SpectralDiagnosticFilter         before the diagnostics
       Butterworth low-pass in Fourier space applied to X_s before any finite
       difference of Eqs. 10-12 is taken.
  3. UpstreamTransportSymbolicFilter  structural / causal
       Lagrangian reachability gate that multiplies s_i(t) before TopK.
  4. PhysicalProjectionFilter         rollout state
       projection of every prediction onto physical bounds and the resolved
       spectral band before it is fed back and scored.

Usage:
    spec = SpectralDiagnosticFilter(H, W).calibrate(train_fields, mean, std)
    diag = PhysicalDiagnostics(pde, patch, std, pre_filter=spec).calibrate(train_fields, train_vel)
    policy = PhysCache(diag, lam, weights, rho,
                       regime_gate=DynamicRegimeSymbolicGate(pde, patch, std).calibrate(...),
                       transport=UpstreamTransportSymbolicFilter(pde, patch),
                       projection=PhysicalProjectionFilter(H, W).calibrate(...))
"""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch

from . import pde_sim
from .diagnostics import patch_mean
from .pde_sim import PDEConfig

Tensor = torch.Tensor


# --------------------------------------------------------------------------- #
# Shared spectral helpers
# --------------------------------------------------------------------------- #
def wavenumber_grid(H: int, W: int) -> Tensor:
    """|k| on the FFT layout of an H x W periodic grid (integer wavenumbers)."""
    ky = torch.fft.fftfreq(H, d=1.0 / H)
    kx = torch.fft.fftfreq(W, d=1.0 / W)
    return torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)


def butterworth_mask(H: int, W: int, k_c: float, order: int) -> Tensor:
    """Butterworth magnitude response M(k) = 1 / sqrt(1 + (|k| / k_c)^(2 n)); M(0) = 1."""
    return 1.0 / torch.sqrt(1.0 + (wavenumber_grid(H, W) / k_c) ** (2 * order))


def mean_power(fields: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """Training-set mean spectral power of standardised fields, [H, W], with k = 0 removed."""
    z = (fields - mean.view(-1, 1, 1)) / std.view(-1, 1, 1)
    power = torch.fft.fft2(z.double()).abs().pow(2).mean(dim=tuple(range(z.dim() - 2)))
    power[0, 0] = 0.0
    return power


def calibrate_cutoff(power: Tensor, energy: float, order: int) -> float:
    """Smallest cutoff k_c whose Butterworth filter retains `energy` of the training spectral energy."""
    H, W = power.shape
    total = float(power.sum())

    def retained(k_c: float) -> float:
        return float((butterworth_mask(H, W, k_c, order).double() ** 2 * power).sum()) / total

    lo, hi = 0.25, float(wavenumber_grid(H, W).max()) * 4.0
    if retained(hi) < energy:
        return hi
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if retained(mid) >= energy:
            hi = mid
        else:
            lo = mid
    return hi


def apply_mask(x: Tensor, mask: Tensor) -> Tensor:
    """F^{-1}( M(kx, ky) * F(x) ) on the last two axes."""
    return torch.fft.ifft2(torch.fft.fft2(x) * mask.to(device=x.device, dtype=x.dtype)).real.to(x.dtype)


# --------------------------------------------------------------------------- #
# 1. Weight-level symbolic gate
# --------------------------------------------------------------------------- #
class DynamicRegimeSymbolicGate:
    """Regime-dependent diagnostic weights and an age-aware lambda schedule.

    Local dimensionless regime indicators per patch:

        Pe_i = ||v||_2 * L_patch / (D_mean + eps)                (transport vs diffusion)
        Da_i = ||F(u, c)||_2 / (||D Lap X||_2 + eps)             (reaction vs diffusion)

    Symbolic rule.  With g_adv = sigmoid(beta * log(Pe_i / Pe_ref)) and
    g_rxn = sigmoid(beta * log(Da_i / Da_ref)), weight mass delta * (g_adv - g_rxn)
    is moved from the temporal diagnostic to the spatial and residual diagnostics
    (advection / front dominated), or the other way round (reaction dominated):

        (w_temp, w_spat, w_pde) <- normalise( clip( w + delta (g_adv - g_rxn) (-1, 1/2, 1/2), 0 ) )

    Age-aware mixing (replaces the static lambda of Eq. 20):

        lambda(t - s) = lam_min + (lam_max - lam_min) (1 - exp(-(t - s) / tau_age))

    so older tokens, whose short-term attention has decayed, lean on the physical
    prior.  Because a context token's age grows with the forecast step, the
    schedule is implicitly horizon-aware.
    """

    def __init__(self, pde: PDEConfig, patch: int, chan_scale: Tensor, delta: float = 0.3,
                 beta: float = 2.0, lam_span: float = 0.25, tau_age: float = 4.0,
                 lam_min: Optional[float] = None, lam_max: Optional[float] = None,
                 use_regime: bool = True, use_schedule: bool = True, eps: float = 1e-8):
        self.pde, self.patch = pde, patch
        self.scale = chan_scale.detach().clone().view(-1, 1, 1)
        self.delta, self.beta = delta, beta
        self.lam_span, self.tau_age = lam_span, tau_age
        self.lam_min, self.lam_max = lam_min, lam_max
        self.use_regime, self.use_schedule = use_regime, use_schedule
        self.eps = eps
        self.pe_ref: Optional[float] = None
        self.da_ref: Optional[float] = None

    @torch.no_grad()
    def indicators(self, x: Tensor, vel: Tensor) -> Tuple[Tensor, Tensor]:
        """(Pe_i, Da_i), each [B, N], for fields x [B, C, H, W] and wind [B, 2, h, w]."""
        B, _, H, W = x.shape
        scale = self.scale.to(x)
        speed = vel.to(x).pow(2).sum(dim=1).sqrt().expand(B, H, W)
        pe = patch_mean(speed, self.patch) * (self.patch * self.pde.dx) / (self.pde.D_mean + self.eps)
        react = patch_mean((pde_sim.reaction(x, self.pde) / scale).pow(2).sum(dim=1).sqrt(), self.patch)
        diff = patch_mean((pde_sim.diffusion(x, self.pde) / scale).pow(2).sum(dim=1).sqrt(), self.patch)
        floor = 1e-3 * (self.da_floor if hasattr(self, "da_floor") else 1.0)
        return pe, react / (diff + floor)

    @torch.no_grad()
    def calibrate(self, fields: Tensor, vel: Tensor) -> "DynamicRegimeSymbolicGate":
        """Reference regime values from training data: median Pe and the ratio of the
        mean reaction to the mean diffusion magnitude."""
        n, T = fields.shape[:2]
        x = fields.reshape(n * T, *fields.shape[2:])
        v = vel.reshape(n * T, *vel.shape[2:])
        scale = self.scale.to(x)
        react = (pde_sim.reaction(x, self.pde) / scale).pow(2).sum(dim=1).sqrt().mean()
        diff = (pde_sim.diffusion(x, self.pde) / scale).pow(2).sum(dim=1).sqrt().mean()
        self.da_floor = float(diff)
        self.da_ref = float(react / diff)
        pe, _ = self.indicators(x, v)
        self.pe_ref = float(pe.median())
        return self

    def token_weights(self, base: Sequence[float], ctx) -> Tensor:
        """Per-token diagnostic weights [B, N, 3] on the probability simplex."""
        B, N = ctx.x_cur.shape[0], ctx.n_tokens
        w0 = torch.tensor(base, dtype=ctx.x_cur.dtype, device=ctx.x_cur.device).view(1, 1, 3)
        if not self.use_regime:
            return w0.expand(B, N, 3)
        if self.pe_ref is None:
            raise RuntimeError("DynamicRegimeSymbolicGate.calibrate() must be called first")
        pe, da = self.indicators(ctx.x_cur, ctx.vel)
        g_adv = torch.sigmoid(self.beta * torch.log((pe + self.eps) / self.pe_ref))
        g_rxn = torch.sigmoid(self.beta * torch.log((da + self.eps) / self.da_ref))
        shift = (self.delta * (g_adv - g_rxn)).unsqueeze(-1)
        direction = torch.tensor([-1.0, 0.5, 0.5], dtype=w0.dtype, device=w0.device).view(1, 1, 3)
        w = (w0 + shift * direction).clamp_min(0.0)
        return w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    def lam(self, age: Tensor, lam_base: float):
        """lambda(t - s); returns the scalar base value if the schedule is disabled."""
        if not self.use_schedule:
            return lam_base
        lo = max(0.0, lam_base - self.lam_span) if self.lam_min is None else self.lam_min
        hi = min(1.0, lam_base + self.lam_span) if self.lam_max is None else self.lam_max
        return lo + (hi - lo) * (1.0 - torch.exp(-age / self.tau_age))


# --------------------------------------------------------------------------- #
# 2. Pre-diagnostic spectral filter
# --------------------------------------------------------------------------- #
class SpectralDiagnosticFilter:
    """Butterworth low-pass applied to X_s before the finite differences of Eqs. 10-12.

    The cutoff k_c is the smallest wavenumber for which the filter retains a
    fraction `energy` (default 99 %) of the training-set spectral energy of the
    standardised fields; the domain mean (k = 0) passes unchanged.  Rollout
    noise, which is spectrally white, is removed above k_c before the gradient,
    Laplacian and residual operators can amplify it.
    """

    def __init__(self, H: int, W: int, energy: float = 0.99, order: int = 4):
        self.H, self.W, self.energy, self.order = H, W, energy, order
        self.k_c: Optional[float] = None
        self.mask: Optional[Tensor] = None

    def calibrate(self, fields: Tensor, mean: Tensor, std: Tensor) -> "SpectralDiagnosticFilter":
        self.k_c = calibrate_cutoff(mean_power(fields, mean, std), self.energy, self.order)
        self.mask = butterworth_mask(self.H, self.W, self.k_c, self.order)
        return self

    def __call__(self, x: Tensor) -> Tensor:
        if self.mask is None:
            raise RuntimeError("SpectralDiagnosticFilter.calibrate() must be called first")
        return apply_mask(x, self.mask)


# --------------------------------------------------------------------------- #
# 3. Structural / causal transport filter
# --------------------------------------------------------------------------- #
class UpstreamTransportSymbolicFilter:
    """Lagrangian causal-reachability gate on the cache utility.

    A historical token i = (s, p) starts at its patch centre x_p and is carried
    along the characteristics of the advection field,

        x_hat_p(t) = ( x_p + int_s^t v dt' ) mod L_domain,

    (for a uniform, constant wind this is x_p + v (t - s) dt), with a diffusive
    influence radius r_diff(t - s) = c sqrt(D_mean (t - s) dt) + L_patch.  Its
    reachability is the kernel-weighted current activity around x_hat_p(t),

        reach_i(t) = sum_q K(|x_hat_p(t) - x_q| / r_diff) act_q / sum_q K(...),

    where act_q is the normalised spatial-gradient activity of the current query
    patches and K is Gaussian with periodic distances.  The utility is gated as

        s_i(t) <- s_i(t) * ( floor + (1 - floor) * reach_i / max_j reach_j ),

    so tokens whose material has been transported into quiescent regions are
    pruned first.  Only wind values up to the current step are used.
    """

    def __init__(self, pde: PDEConfig, patch: int, c_diff: float = 1.0, floor: float = 0.25):
        self.pde, self.patch = pde, patch
        self.c_diff, self.floor = c_diff, floor
        gx, gy = pde.W // patch, pde.H // patch
        py, px = torch.meshgrid(torch.arange(gy), torch.arange(gx), indexing="ij")
        half = 0.5 * (patch - 1) * pde.dx
        self.centers = torch.stack([px.flatten() * patch * pde.dx + half,
                                    py.flatten() * patch * pde.dx + half], dim=-1).double()   # [N, 2] (x, y)

    def initial_positions(self, B: int, N: int, device, dtype) -> Tensor:
        return self.centers.to(device=device, dtype=dtype).unsqueeze(0).expand(B, N, 2).clone()

    def velocity_at(self, vel: Tensor, pos: Tensor) -> Tensor:
        """Wind at positions pos [B, n, 2] -> [B, n, 2]; bilinear and periodic for non-uniform fields."""
        B, n = pos.shape[:2]
        if vel.shape[-1] == 1 and vel.shape[-2] == 1:
            return vel.reshape(B, 1, 2).expand(B, n, 2).to(pos)
        H, W = vel.shape[-2:]
        fx, fy = pos[..., 0] / self.pde.dx, pos[..., 1] / self.pde.dx
        x0, y0 = torch.floor(fx).long(), torch.floor(fy).long()
        wx, wy = (fx - x0).unsqueeze(1), (fy - y0).unsqueeze(1)
        flat = vel.to(pos).reshape(B, 2, H * W)

        def at(yy: Tensor, xx: Tensor) -> Tensor:
            idx = ((yy % H) * W + (xx % W)).unsqueeze(1).expand(B, 2, n)
            return torch.gather(flat, 2, idx)

        v = ((1 - wx) * (1 - wy) * at(y0, x0) + wx * (1 - wy) * at(y0, x0 + 1)
             + (1 - wx) * wy * at(y0 + 1, x0) + wx * wy * at(y0 + 1, x0 + 1))
        return v.transpose(1, 2)

    def advance(self, pos: Tensor, ctx) -> Tensor:
        """Move every previously stored token one frame along the characteristics
        (trapezoidal in time); the N tokens entering now sit at their patch centres."""
        if ctx.vel_prev is None or pos.shape[1] <= ctx.n_tokens:
            return pos
        old = pos[:, : -ctx.n_tokens]
        v = 0.5 * (self.velocity_at(ctx.vel_prev, old) + self.velocity_at(ctx.vel, old))
        old = old + v * self.pde.dt_frame
        Lx, Ly = self.pde.domain
        old = torch.stack([old[..., 0] % Lx, old[..., 1] % Ly], dim=-1)
        return torch.cat([old, pos[:, -ctx.n_tokens:]], dim=1)

    def reachability(self, pos: Tensor, age: Tensor, activity: Tensor) -> Tensor:
        """reach_i in [0, 1]: pos [B, n, 2], age [B, n] (frames), activity [B, N] in [0, 1]."""
        Lx, Ly = self.pde.domain
        c = self.centers.to(pos)
        dx = (pos[:, :, None, 0] - c[None, None, :, 0] + 0.5 * Lx) % Lx - 0.5 * Lx
        dy = (pos[:, :, None, 1] - c[None, None, :, 1] + 0.5 * Ly) % Ly - 0.5 * Ly
        r = self.c_diff * torch.sqrt(self.pde.D_mean * age.clamp_min(0) * self.pde.dt_frame) + self.patch * self.pde.dx
        kern = torch.exp(-(dx ** 2 + dy ** 2) / (2.0 * r.unsqueeze(-1) ** 2))
        return (kern * activity.unsqueeze(1)).sum(-1) / kern.sum(-1).clamp_min(1e-12)

    def gate(self, meta, ctx, activity: Optional[Tensor]) -> Tensor:
        """Multiplicative gate in [floor, 1] for every candidate token: [B, n]."""
        pos = meta["pos"]
        if activity is None:
            return torch.ones(pos.shape[:2], dtype=pos.dtype, device=pos.device)
        age = (ctx.t - meta["time"]).to(pos.dtype)
        reach = self.reachability(pos, age, activity.to(pos))
        reach = reach / reach.max(dim=1, keepdim=True).values.clamp_min(1e-12)
        return self.floor + (1.0 - self.floor) * reach


# --------------------------------------------------------------------------- #
# 4. Rollout output projection
# --------------------------------------------------------------------------- #
class PhysicalProjectionFilter:
    """Pi_phys: projection of a predicted field before it re-enters the rollout.

    (a) spectral tail projection - a high-order Butterworth filter whose cutoff
        retains `energy` (default 99.9 %) of the training spectral energy, i.e.
        only the unresolved / aliased tail is attenuated;
    (b) clipping to the physical state bounds [X_min, X_max] observed per
        channel in the training set (widened by `margin` of the range).
    """

    def __init__(self, H: int, W: int, energy: float = 0.999, order: int = 8, margin: float = 0.02):
        self.H, self.W, self.energy, self.order, self.margin = H, W, energy, order, margin
        self.k_c: Optional[float] = None
        self.mask: Optional[Tensor] = None
        self.lo: Optional[Tensor] = None
        self.hi: Optional[Tensor] = None

    def calibrate(self, fields: Tensor, mean: Tensor, std: Tensor) -> "PhysicalProjectionFilter":
        self.k_c = calibrate_cutoff(mean_power(fields, mean, std), self.energy, self.order)
        self.mask = butterworth_mask(self.H, self.W, self.k_c, self.order)
        lo = fields.amin(dim=(0, 1, 3, 4))
        hi = fields.amax(dim=(0, 1, 3, 4))
        pad = self.margin * (hi - lo)
        self.lo, self.hi = (lo - pad).view(-1, 1, 1), (hi + pad).view(-1, 1, 1)
        return self

    def __call__(self, x: Tensor) -> Tensor:
        if self.mask is None:
            raise RuntimeError("PhysicalProjectionFilter.calibrate() must be called first")
        y = apply_mask(x, self.mask)
        return torch.maximum(torch.minimum(y, self.hi.to(y)), self.lo.to(y))
