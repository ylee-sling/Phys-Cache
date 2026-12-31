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
from .diagnostics import AtmosphericPhysics, LatLonGrid, patch_mean
from .pde_sim import PDEConfig
from .runtime import DeviceBuffers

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


def sphere_extend(x: Tensor, grid: LatLonGrid, sign: Optional[Tensor] = None) -> Tensor:
    """Double-Fourier-sphere extension of latitude-longitude fields: [..., C, H, W] -> [..., C, H', W].

    Walking over a pole along a meridian continues on the meridian 180 degrees
    away, so a global field becomes doubly periodic when the rows are followed
    by the same rows in reverse order, shifted by half the circle.  Pole rows,
    which would be duplicated, are left out of the mirrored half, and the
    mirrored half of vector components (``sign`` = -1 for those channels, +1
    for scalars; shape [C]) changes sign.  ``H' = 2 H`` minus the number of pole
    rows.  Requires an even number of longitudes.
    """
    if grid.W % 2:
        raise ValueError("the spherical spectral filters need an even number of longitudes")
    lo = 1 if grid.pole_first else 0
    hi = x.shape[-2] - (1 if grid.pole_last else 0)
    mirror = torch.flip(torch.roll(x[..., lo:hi, :], grid.W // 2, dims=-1), dims=(-2,))
    if sign is not None:
        mirror = mirror * sign.to(device=x.device, dtype=x.dtype).view(-1, 1, 1)
    return torch.cat([x, mirror], dim=-2)


def sphere_rows(grid: LatLonGrid) -> int:
    """Number of rows H' of the extended field."""
    return 2 * grid.H - int(grid.pole_first) - int(grid.pole_last)


# --------------------------------------------------------------------------- #
# 1. Weight-level symbolic gate
# --------------------------------------------------------------------------- #
class DynamicRegimeSymbolicGate(DeviceBuffers):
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
        scale = self._on("scale", x)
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
        scale = self._on("scale", x)
        react = (pde_sim.reaction(x, self.pde) / scale).pow(2).sum(dim=1).sqrt().mean()
        diff = (pde_sim.diffusion(x, self.pde) / scale).pow(2).sum(dim=1).sqrt().mean()
        self.da_floor = float(diff)
        self.da_ref = float(react / diff)
        pe, _ = self.indicators(x, v)
        self.pe_ref = float(pe.median())
        return self

    def _const(self, values: Sequence[float], ref: Tensor) -> Tensor:
        """A [1, 1, 3] constant on the device / dtype of ``ref``, created once."""
        store = self.__dict__.setdefault("_consts", {})
        key = (tuple(float(v) for v in values), ref.device, ref.dtype)
        hit = store.get(key)
        if hit is None:
            hit = torch.tensor(key[0], dtype=ref.dtype, device=ref.device).view(1, 1, 3)
            store[key] = hit
        return hit

    def _ctx_indicators(self, ctx) -> Tuple[Tensor, Tensor]:
        return self.indicators(ctx.x_cur, ctx.vel)

    def token_weights(self, base: Sequence[float], ctx) -> Tensor:
        """Per-token diagnostic weights [B, N, 3] on the probability simplex."""
        B, N = ctx.x_cur.shape[0], ctx.n_tokens
        w0 = self._const(base, ctx.x_cur)
        if not self.use_regime:
            return w0.expand(B, N, 3)
        if self.pe_ref is None:
            raise RuntimeError("DynamicRegimeSymbolicGate.calibrate() must be called first")
        pe, da = self._ctx_indicators(ctx)
        g_adv = torch.sigmoid(self.beta * torch.log((pe + self.eps) / self.pe_ref))
        g_rxn = torch.sigmoid(self.beta * torch.log((da + self.eps) / self.da_ref))
        shift = (self.delta * (g_adv - g_rxn)).unsqueeze(-1)
        direction = self._const((-1.0, 0.5, 0.5), w0)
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
class SpectralDiagnosticFilter(DeviceBuffers):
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
        self._invalidate()
        return self

    def __call__(self, x: Tensor) -> Tensor:
        if self.mask is None:
            raise RuntimeError("SpectralDiagnosticFilter.calibrate() must be called first")
        return apply_mask(x, self._on("mask", x))


# --------------------------------------------------------------------------- #
# 3. Structural / causal transport filter
# --------------------------------------------------------------------------- #
class UpstreamTransportSymbolicFilter(DeviceBuffers):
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
        return self._at("centers", device, dtype).unsqueeze(0).expand(B, N, 2).clone()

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
        c = self._on("centers", pos)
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
class PhysicalProjectionFilter(DeviceBuffers):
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
        self._invalidate()
        return self

    def __call__(self, x: Tensor) -> Tensor:
        if self.mask is None:
            raise RuntimeError("PhysicalProjectionFilter.calibrate() must be called first")
        y = apply_mask(x, self._on("mask", x))
        return torch.maximum(torch.minimum(y, self._on("hi", y)), self._on("lo", y))


# =========================================================================== #
# Latitude-longitude variants (global atmospheric fields X = [T, U, V, ...])
# =========================================================================== #
def _channel_signs(n_channels: int, vector_channels: Sequence[int]) -> Tensor:
    sign = torch.ones(n_channels)
    for c in vector_channels:
        sign[c] = -1.0
    return sign


def _as_frames(fields: Tensor) -> Tensor:
    """[n, C, H, W] or [n, T, C, H, W] -> [m, C, H, W]."""
    return fields if fields.dim() == 4 else fields.reshape(-1, *fields.shape[-3:])


class SphericalLowPass(DeviceBuffers):
    """Latitude-aware Butterworth low-pass for fields on a latitude-longitude grid.

    Response B(x) = 1 / sqrt(1 + x^(2 n)), applied separably:

        meridional  B(k_y / k_c)                      k_y = waves around a full meridian circle,
                                                      on the double-Fourier-sphere extension
        zonal       B(m / max(1, k_c cos(lat)))       m = waves around the latitude circle

    Scaling the zonal cutoff with cos(lat) keeps the *physical* cutoff wavelength
    (2 pi a / k_c) the same at every latitude: the grid cells of an equiangular
    grid shrink towards the poles, and a fixed zonal wavenumber cutoff would let
    through ever smaller scales there, which the 1 / cos(lat) factor of the
    eastward derivative then amplifies.  At the poles only the zonal mean and
    (partly) wavenumber one remain.  The two one-dimensional filters conserve
    zonal means and the unweighted meridional mean; the small change they cause
    in the area-weighted global mean of a channel is added back, so the global
    mean of every channel passes exactly.
    """

    def __init__(self, grid: LatLonGrid, order: int, vector_channels: Sequence[int] = (1, 2)):
        self.grid, self.order = grid, int(order)
        self.vector_channels = tuple(vector_channels)
        self.k_c: Optional[float] = None
        self.resp_y: Optional[Tensor] = None           # [H', 1]
        self.resp_x: Optional[Tensor] = None           # [H, W // 2 + 1]
        self.sign: Optional[Tensor] = None             # [C]

    def set_cutoff(self, k_c: float, n_channels: int) -> "SphericalLowPass":
        g = self.grid
        self.k_c = float(k_c)
        ky = torch.fft.fftfreq(sphere_rows(g), d=1.0 / sphere_rows(g)).abs().double()
        self.resp_y = (1.0 / torch.sqrt(1.0 + (ky / self.k_c) ** (2 * self.order))).view(-1, 1)
        m = torch.arange(g.W // 2 + 1, dtype=torch.float64).view(1, -1)
        m_c = (self.k_c * g.coslat.double()).clamp_min(1.0)                    # [H, 1]
        self.resp_x = 1.0 / torch.sqrt(1.0 + (m / m_c) ** (2 * self.order))
        self.sign = _channel_signs(n_channels, self.vector_channels)
        self._invalidate()
        return self

    def __call__(self, x: Tensor) -> Tensor:
        if self.k_c is None:
            raise RuntimeError("the low-pass filter has no cutoff yet (calibrate first)")
        g = self.grid
        ext = sphere_extend(x, g, self._on("sign", x))
        y = torch.fft.ifft(torch.fft.fft(ext, dim=-2) * self._on("resp_y", x), dim=-2).real[..., : g.H, :]
        y = torch.fft.irfft(torch.fft.rfft(y, dim=-1) * self._on("resp_x", x), n=g.W, dim=-1).to(x.dtype)
        return y + (g.area_mean(x) - g.area_mean(y))[..., None, None]

    def retained(self, z: Tensor) -> float:
        """Fraction of the area-weighted variance (global mean removed) that passes the filter."""
        g = self.grid
        zz = z - g.area_mean(z)[..., None, None]
        total = float(g.area_mean(zz.double().pow(2)).sum())
        return float(g.area_mean(self(zz).double().pow(2)).sum()) / max(total, 1e-300)

    def calibrate(self, frames: Tensor, mean: Tensor, std: Tensor, energy: float) -> "SphericalLowPass":
        """Smallest cutoff k_c that retains ``energy`` of the variance of the standardised training fields."""
        frames = _as_frames(frames)
        z = (frames - mean.view(-1, 1, 1).to(frames)) / std.view(-1, 1, 1).to(frames)
        n_ch = z.shape[1]
        lo, hi = 0.25, float(max(sphere_rows(self.grid), self.grid.W)) * 2.0
        if self.set_cutoff(hi, n_ch).retained(z) >= energy:
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if self.set_cutoff(mid, n_ch).retained(z) >= energy:
                    hi = mid
                else:
                    lo = mid
        return self.set_cutoff(hi, n_ch)


class SphericalSpectralDiagnosticFilter(SpectralDiagnosticFilter):
    """`SpectralDiagnosticFilter` on the sphere: the pre-diagnostic low-pass is a
    `SphericalLowPass` whose cutoff retains `energy` of the training variance of
    the standardised fields (global mean excluded), as in the Cartesian filter."""

    def __init__(self, grid: LatLonGrid, energy: float = 0.99, order: int = 4,
                 vector_channels: Sequence[int] = (1, 2)):
        super().__init__(grid.H, grid.W, energy, order)
        self.grid = grid
        self.lowpass = SphericalLowPass(grid, order, vector_channels)

    def calibrate(self, fields: Tensor, mean: Tensor, std: Tensor) -> "SphericalSpectralDiagnosticFilter":
        self.lowpass.calibrate(fields, mean, std, self.energy)
        self.k_c = self.lowpass.k_c
        return self

    def __call__(self, x: Tensor) -> Tensor:
        if self.k_c is None:
            raise RuntimeError("SphericalSpectralDiagnosticFilter.calibrate() must be called first")
        return self.lowpass(x)


class SphericalProjectionFilter(PhysicalProjectionFilter):
    """`PhysicalProjectionFilter` on the sphere: spectral-tail projection with a
    `SphericalLowPass`, then clipping to the per-channel bounds of the training period."""

    def __init__(self, grid: LatLonGrid, energy: float = 0.999, order: int = 8, margin: float = 0.02,
                 vector_channels: Sequence[int] = (1, 2)):
        super().__init__(grid.H, grid.W, energy, order, margin)
        self.grid = grid
        self.lowpass = SphericalLowPass(grid, order, vector_channels)

    def calibrate(self, fields: Tensor, mean: Tensor, std: Tensor,
                  bounds: Optional[Tuple[Tensor, Tensor]] = None) -> "SphericalProjectionFilter":
        """``bounds`` = (min, max) per channel over the whole training period; if
        omitted they are taken from ``fields`` (which may be a subsample)."""
        frames = _as_frames(fields)
        self.lowpass.calibrate(frames, mean, std, self.energy)
        self.k_c = self.lowpass.k_c
        lo, hi = bounds if bounds is not None else (frames.amin(dim=(0, 2, 3)), frames.amax(dim=(0, 2, 3)))
        lo, hi = lo.detach().float().cpu(), hi.detach().float().cpu()
        pad = self.margin * (hi - lo)
        self.lo, self.hi = (lo - pad).view(-1, 1, 1), (hi + pad).view(-1, 1, 1)
        self._invalidate()
        return self

    def __call__(self, x: Tensor) -> Tensor:
        if self.k_c is None:
            raise RuntimeError("SphericalProjectionFilter.calibrate() must be called first")
        y = self.lowpass(x)
        return torch.maximum(torch.minimum(y, self._on("hi", y)), self._on("lo", y))


class AtmosphericRegimeGate(DynamicRegimeSymbolicGate):
    """`DynamicRegimeSymbolicGate` for the effective advection-diffusion model of Eq. 13.

    Regime indicators per patch, both from the state itself:

        Pe_i = ||v||_2 * L_patch / kappa                        (transport vs diffusion)
        St_i = |T_s - T_{s-1}| / (dt |v . grad T| + floor)      (local change vs transport)

    St plays the role of the Damkoehler number of the simulated system: where the
    local temperature change is much larger than what the wind carries in, the
    change is forced locally (radiation, surface fluxes) and weight moves to the
    temporal diagnostic; where transport dominates it moves to the spatial and
    residual diagnostics.  The symbolic rule and the age-aware lambda schedule
    are those of the base class.  At the first step (no previous field) St is
    neutral.
    """

    def __init__(self, physics: AtmosphericPhysics, patch: int, chan_scale: Tensor, **kwargs):
        super().__init__(None, patch, chan_scale, **kwargs)
        self.physics = physics
        grid, cfg = physics.grid, physics.cfg
        self._pe_scale = patch * grid.radius * grid.dlam / (cfg.kappa if cfg.kappa > 0 else 1.0)
        self.da_floor = 1.0

    @torch.no_grad()
    def state_indicators(self, x: Tensor, x_prev: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        """(Pe_i, St_i), each [B, N], for states x, x_prev [B, C, H, W]."""
        phys = self.physics
        u, v = phys.wind(x)
        pe = patch_mean((u.pow(2) + v.pow(2)).sqrt(), self.patch) * self._pe_scale
        if x_prev is None:
            return pe, torch.full_like(pe, float(self.da_ref if self.da_ref is not None else 1.0))
        T = phys.temperature(x)
        adv = patch_mean((phys._adv * phys.grid.advect(u, v, T, unit="radian")).abs(), self.patch)
        chg = patch_mean((T - phys.temperature(x_prev)).abs(), self.patch)
        return pe, chg / (adv + 1e-3 * self.da_floor)

    def _ctx_indicators(self, ctx) -> Tuple[Tensor, Tensor]:
        return self.state_indicators(ctx.x_cur, ctx.x_prev)

    @torch.no_grad()
    def calibrate(self, frames: Tensor, prev: Optional[Tensor] = None) -> "AtmosphericRegimeGate":
        """Reference regime values from training fields: median Pe and median St; the
        floor of St is 0.1 % of the mean advective change.

        ``frames`` [T, C, H, W] is either a series of consecutive fields, or - with
        ``prev`` [T, C, H, W] - a sample of fields together with the field that
        precedes each of them (a sample spread over the training period).
        """
        cur, prev = (frames[1:], frames[:-1]) if prev is None else (frames, prev)
        phys = self.physics
        u, v = phys.wind(cur)
        adv = (phys._adv * phys.grid.advect(u, v, phys.temperature(cur), unit="radian")).abs()
        self.da_floor = float(adv.mean())
        pe, st = self.state_indicators(cur, prev)
        self.pe_ref = float(pe.median())
        self.da_ref = float(st.median())
        return self


class SphericalTransportFilter(UpstreamTransportSymbolicFilter):
    """`UpstreamTransportSymbolicFilter` on the sphere, driven by the wind of the state.

    A token starts at its patch centre (lon, lat) and is carried along the
    observed / predicted 10-m wind: d lon / dt = U / (a cos(lat)), d lat / dt = V / a
    (trapezoidal in time, bilinear in space, periodic in longitude, clamped at the
    poles).  Reachability is the kernel-weighted current activity around the
    traced position, with great-circle distances and the diffusive radius
    r = c sqrt(kappa (t - s) dt) + L_patch.  Only fields up to the current step
    are used.  Positions are stored as (lon, lat) in radians.
    """

    def __init__(self, physics: AtmosphericPhysics, patch: int, c_diff: float = 1.0, floor: float = 0.25,
                 chunk: int = 4096):
        self.pde = None
        self.physics, self.grid, self.patch = physics, physics.grid, patch
        self.c_diff, self.floor, self.chunk = c_diff, floor, chunk
        g = self.grid
        lat = torch.tensor(g.lat_deg, dtype=torch.float64).deg2rad()
        lon = torch.tensor(g.lon_deg, dtype=torch.float64).deg2rad()
        lat_c = lat.view(g.H // patch, patch).mean(dim=1)
        lon_c = lon.view(g.W // patch, patch).mean(dim=1)
        yy, xx = torch.meshgrid(lat_c, lon_c, indexing="ij")
        self.centers = torch.stack([xx.flatten(), yy.flatten()], dim=-1)          # [N, 2] (lon, lat)
        self._lat0, self._lon0 = float(lat[0]), float(lon[0])
        self._lat_lo, self._lat_hi = float(lat.min()), float(lat.max())
        self._cos_min = math.cos(math.radians(g.metric_lat_cap))
        self._patch_angle = patch * g.dlam

    def velocity_at(self, vel: Tensor, pos: Tensor) -> Tensor:
        """Angular displacement per frame interval at positions pos [B, n, 2]: (d lon, d lat) in radians.

        ``vel`` is the wind [B, 2, H, W] in m s^-1 (U eastward, V northward).
        """
        g = self.grid
        B, n = pos.shape[:2]
        H, W = vel.shape[-2:]
        fx = (pos[..., 0] - self._lon0) / g.dlam
        fy = ((pos[..., 1] - self._lat0) / g.dphi).clamp(0.0, H - 1.0)
        x0, y0 = torch.floor(fx).long(), torch.floor(fy).long().clamp(max=H - 2)
        wx, wy = (fx - x0).unsqueeze(1), (fy - y0).unsqueeze(1)
        flat = vel.to(pos).reshape(B, 2, H * W)

        def at(yy: Tensor, xx: Tensor) -> Tensor:
            idx = (yy * W + (xx % W)).unsqueeze(1).expand(B, 2, n)
            return torch.gather(flat, 2, idx)

        w = ((1 - wx) * (1 - wy) * at(y0, x0) + wx * (1 - wy) * at(y0, x0 + 1)
             + (1 - wx) * wy * at(y0 + 1, x0) + wx * wy * at(y0 + 1, x0 + 1))      # [B, 2, n] m/s
        scale = self.physics.cfg.dt_seconds / g.radius
        dlon = w[:, 0] * scale / torch.cos(pos[..., 1]).clamp_min(self._cos_min)
        return torch.stack([dlon, w[:, 1] * scale], dim=-1)

    def advance(self, pos: Tensor, ctx) -> Tensor:
        if ctx.x_prev is None or pos.shape[1] <= ctx.n_tokens:
            return pos
        iu, iv = self.physics.cfg.wind_channels
        v_prev = ctx.x_prev[:, [iu, iv]]
        v_cur = ctx.x_cur[:, [iu, iv]]
        old = pos[:, : -ctx.n_tokens]
        step = 0.5 * (self.velocity_at(v_prev, old) + self.velocity_at(v_cur, old))
        lon = (old[..., 0] + step[..., 0]) % (2.0 * math.pi)
        lat = (old[..., 1] + step[..., 1]).clamp(self._lat_lo, self._lat_hi)
        return torch.cat([torch.stack([lon, lat], dim=-1), pos[:, -ctx.n_tokens:]], dim=1)

    def reachability(self, pos: Tensor, age: Tensor, activity: Tensor) -> Tensor:
        """reach_i in [0, 1]: pos [B, n, 2] (lon, lat), age [B, n] (frames), activity [B, N] in [0, 1]."""
        cfg, g = self.physics.cfg, self.grid
        c = self._on("centers", pos)
        cos_c = torch.cos(c[:, 1])
        r = self.c_diff * torch.sqrt(cfg.kappa * age.clamp_min(0) * cfg.dt_seconds) / g.radius + self._patch_angle
        out = []
        for i0 in range(0, pos.shape[1], self.chunk):                       # bounds the [B, chunk, N] kernel
            p = pos[:, i0:i0 + self.chunk]
            dlon = p[:, :, None, 0] - c[None, None, :, 0]
            dlat = p[:, :, None, 1] - c[None, None, :, 1]
            hav = torch.sin(0.5 * dlat) ** 2 + torch.cos(p[:, :, None, 1]) * cos_c * torch.sin(0.5 * dlon) ** 2
            dist = 2.0 * torch.asin(hav.clamp(0.0, 1.0).sqrt())             # great-circle angle
            kern = torch.exp(-dist ** 2 / (2.0 * r[:, i0:i0 + self.chunk].unsqueeze(-1) ** 2))
            out.append((kern * activity.unsqueeze(1)).sum(-1) / kern.sum(-1).clamp_min(1e-12))
        return torch.cat(out, dim=1)
