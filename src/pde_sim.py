"""Self-contained 2D advection-reaction-diffusion (ARD) benchmark.

The simulated system combines a PDEBench-style two-species reaction-diffusion
model (paper Eq. 44) with an atmospheric-style advection field v = [U, V]
(paper Eq. 13):

    du/dt + v . grad(u) = D_u Lap(u) + F_u(u, c)
    dc/dt + v . grad(c) = D_c Lap(c) + F_c(u, c)

with Gray-Scott kinetics

    F_u(u, c) = -u c^2 + F (1 - u),      F_c(u, c) = u c^2 - (F + k) c.

`u` is the substrate and `c` is the chemical species called ``v_chem`` in the
task description (renamed to avoid a clash with the velocity ``v``).  The rest
state (u, c) = (1, 0) is linearly stable, so the background stays quiescent
while localized spots are advected, grow and split.

Transport field.  v(t) = v_mean + a * sin(2 pi t / T_wind + phi) is a spatially
uniform wind with a periodic ("tidal / diurnal") component.  Its five
parameters are drawn independently for every trajectory and are *not* an input
channel of the forecaster, which therefore has to infer the transport from the
history of the two observed fields.  This partial observability is what makes
long-range memory useful at all: with a fully observed Markovian state every
cache policy would trivially match the full cache.

Every finite-difference operator in this file is periodic, second order, and
written in torch so that the *same* operators are reused by
  * the solver (float64, RK4),
  * the physical diagnostics of Eqs. 10-12 (`src/diagnostics.py`),
  * the physics-informed training loss of Eqs. 27-28 (`src/model.py`),
  * the evaluation metrics of Eqs. 66-67 (`src/evaluation.py`).

Array conventions: fields are ``[..., C=2, H, W]`` with channel 0 = u and
channel 1 = c; x is the last axis (W) and y the second-to-last (H).  Velocity
tensors are ``[..., 2, H, W]`` or, for a uniform wind, ``[..., 2, 1, 1]``
(component 0 = U along x, 1 = V along y); all operators broadcast over both.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Tuple

import torch

Tensor = torch.Tensor


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PDEConfig:
    # grid
    H: int = 32
    W: int = 32
    dx: float = 1.0
    # physics (grid units)
    Du: float = 0.16
    Dc: float = 0.08
    F: float = 0.0367
    k: float = 0.065
    # time stepping
    dt_solver: float = 1.0
    n_sub: int = 20          # solver steps between two saved frames
    spinup: int = 200        # solver steps discarded before frame 1
    T: int = 25              # frames per trajectory (L + K)
    # per-trajectory hidden wind (grid cells per unit time)
    mean_speed: Tuple[float, float] = (0.005, 0.030)
    osc_speed: Tuple[float, float] = (0.020, 0.050)
    period_frames: int = 8   # period of the oscillating wind component, in frames
    # initial condition: localized seeds on the quiescent state (u, c) = (1, 0)
    n_seeds: Tuple[int, int] = (1, 3)
    seed_radius: Tuple[float, float] = (2.5, 4.0)
    seed_u_drop: float = 0.5 # u = 1 - seed_u_drop inside a seed
    seed_c: float = 0.25     # c = seed_c inside a seed
    seed_edge: float = 1.0   # width (cells) of the smooth seed boundary
    min_peak: float = 0.15   # reject trajectories whose seeds all died during spin-up

    @property
    def dt_frame(self) -> float:
        """Physical time between two consecutive saved frames."""
        return self.dt_solver * self.n_sub

    @property
    def D_mean(self) -> float:
        return 0.5 * (self.Du + self.Dc)

    @property
    def domain(self) -> Tuple[float, float]:
        """(L_x, L_y) of the periodic box."""
        return (self.W * self.dx, self.H * self.dx)

    @property
    def omega(self) -> float:
        """Angular frequency of the oscillating wind component."""
        return 2.0 * math.pi / (self.period_frames * self.dt_frame)

    def to_dict(self) -> Dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Periodic finite-difference operators (second order)
# --------------------------------------------------------------------------- #
def ddx(f: Tensor, dx: float = 1.0) -> Tensor:
    """Central difference along x (last axis), periodic."""
    return (torch.roll(f, -1, dims=-1) - torch.roll(f, 1, dims=-1)) / (2.0 * dx)


def ddy(f: Tensor, dx: float = 1.0) -> Tensor:
    """Central difference along y (second-to-last axis), periodic."""
    return (torch.roll(f, -1, dims=-2) - torch.roll(f, 1, dims=-2)) / (2.0 * dx)


def laplacian(f: Tensor, dx: float = 1.0) -> Tensor:
    """5-point Laplacian, periodic."""
    return (
        torch.roll(f, -1, dims=-1) + torch.roll(f, 1, dims=-1)
        + torch.roll(f, -1, dims=-2) + torch.roll(f, 1, dims=-2) - 4.0 * f
    ) / (dx * dx)


def grad(f: Tensor, dx: float = 1.0) -> Tensor:
    """Spatial gradient: [..., C, H, W] -> [..., C, 2, H, W] (0 = d/dx, 1 = d/dy)."""
    return torch.stack([ddx(f, dx), ddy(f, dx)], dim=-3)


_DIFFUSIVITY: Dict[Tuple[float, float, torch.device, torch.dtype], Tensor] = {}


def diffusivity(cfg: PDEConfig, like: Tensor) -> Tensor:
    """Per-channel diffusion coefficients broadcastable to [..., C, H, W].

    Created once per device and dtype, so the diagnostics do not copy two
    scalars from the host at every rollout step.
    """
    key = (cfg.Du, cfg.Dc, like.device, like.dtype)
    hit = _DIFFUSIVITY.get(key)
    if hit is None:
        hit = torch.tensor([cfg.Du, cfg.Dc], dtype=like.dtype, device=like.device).view(2, 1, 1)
        _DIFFUSIVITY[key] = hit
    return hit


def reaction(x: Tensor, cfg: PDEConfig) -> Tensor:
    """Gray-Scott reaction term F(u, c) for both channels: [..., 2, H, W]."""
    u, c = x[..., 0, :, :], x[..., 1, :, :]
    ucc = u * c * c
    return torch.stack([-ucc + cfg.F * (1.0 - u), ucc - (cfg.F + cfg.k) * c], dim=-3)


def advection(x: Tensor, vel: Tensor, cfg: PDEConfig) -> Tensor:
    """v . grad(X) per channel; ``vel`` is [..., 2, H, W] or [..., 2, 1, 1]."""
    U = vel[..., 0:1, :, :]
    V = vel[..., 1:2, :, :]
    return U * ddx(x, cfg.dx) + V * ddy(x, cfg.dx)


def diffusion(x: Tensor, cfg: PDEConfig) -> Tensor:
    """D * Lap(X) per channel."""
    return diffusivity(cfg, x) * laplacian(x, cfg.dx)


def rhs(x: Tensor, vel: Tensor, cfg: PDEConfig) -> Tensor:
    """dX/dt = -v.grad(X) + D Lap(X) + F(X)."""
    return -advection(x, vel, cfg) + diffusion(x, cfg) + reaction(x, cfg)


def pde_residual(x_cur: Tensor, x_prev: Tensor, vel: Tensor, cfg: PDEConfig,
                 dt: float | None = None) -> Tensor:
    """Governing-equation residual R_s of Eqs. 13 / 45 for the simulated system.

        R_s = (X_s - X_{s-1}) / dt + v_s . grad(X_s) - D Lap(X_s) - F(X_s)

    evaluated with the frame interval ``dt`` (default ``cfg.dt_frame``) and the
    wind ``v_s`` at the time of frame s.  On solver output this equals the
    backward-difference truncation error over one frame interval, so it is
    non-zero only where the dynamics are active (the "local dynamical activity"
    reading of Section 2.5); on predicted fields it also contains model error.
    """
    dt = cfg.dt_frame if dt is None else dt
    return (x_cur - x_prev) / dt - rhs(x_cur, vel, cfg)


# --------------------------------------------------------------------------- #
# Hidden wind and initial conditions
# --------------------------------------------------------------------------- #
def sample_wind(n: int, cfg: PDEConfig, gen: torch.Generator) -> Dict[str, Tensor]:
    """Per-trajectory wind parameters: mean vector, oscillation vector, phase."""
    def uni(lo, hi):
        return lo + (hi - lo) * torch.rand(n, generator=gen, dtype=torch.float64)

    speed, theta = uni(*cfg.mean_speed), uni(0.0, 2.0 * math.pi)
    amp, alpha = uni(*cfg.osc_speed), uni(0.0, 2.0 * math.pi)
    return {
        "mean": torch.stack([speed * torch.cos(theta), speed * torch.sin(theta)], dim=1),
        "amp": torch.stack([amp * torch.cos(alpha), amp * torch.sin(alpha)], dim=1),
        "phase": uni(0.0, 2.0 * math.pi),
    }


def wind_at(wind: Dict[str, Tensor], tau: float, cfg: PDEConfig) -> Tensor:
    """Wind at physical time ``tau``: [n, 2, 1, 1]."""
    osc = torch.sin(cfg.omega * tau + wind["phase"]).unsqueeze(1)
    return (wind["mean"] + wind["amp"] * osc).view(-1, 2, 1, 1)


def sample_initial(n: int, cfg: PDEConfig, gen: torch.Generator) -> Tensor:
    """Quiescent background (u, c) = (1, 0) plus a few localized flat-top seeds."""
    H, W = cfg.H, cfg.W
    Lx, Ly = cfg.domain
    ys = torch.arange(H, dtype=torch.float64) * cfg.dx
    xs = torch.arange(W, dtype=torch.float64) * cfg.dx
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    mask = torch.zeros(n, H, W, dtype=torch.float64)
    for i in range(n):
        m = int(torch.randint(cfg.n_seeds[0], cfg.n_seeds[1] + 1, (1,), generator=gen))
        for _ in range(m):
            cx = float(torch.rand(1, generator=gen, dtype=torch.float64)) * Lx
            cy = float(torch.rand(1, generator=gen, dtype=torch.float64)) * Ly
            r = cfg.seed_radius[0] + (cfg.seed_radius[1] - cfg.seed_radius[0]) * float(
                torch.rand(1, generator=gen, dtype=torch.float64))
            dxp = (X - cx + 0.5 * Lx) % Lx - 0.5 * Lx     # periodic displacement
            dyp = (Y - cy + 0.5 * Ly) % Ly - 0.5 * Ly
            dist = torch.sqrt(dxp ** 2 + dyp ** 2)
            mask[i] = torch.maximum(mask[i], 0.5 * (1.0 - torch.tanh((dist - r) / cfg.seed_edge)))
    return torch.stack([1.0 - cfg.seed_u_drop * mask, cfg.seed_c * mask], dim=1)


# --------------------------------------------------------------------------- #
# Solver
# --------------------------------------------------------------------------- #
def rk4_step(x: Tensor, wind: Dict[str, Tensor], tau: float, cfg: PDEConfig) -> Tensor:
    dt = cfg.dt_solver
    v0, vh, v1 = wind_at(wind, tau, cfg), wind_at(wind, tau + 0.5 * dt, cfg), wind_at(wind, tau + dt, cfg)
    k1 = rhs(x, v0, cfg)
    k2 = rhs(x + 0.5 * dt * k1, vh, cfg)
    k3 = rhs(x + 0.5 * dt * k2, vh, cfg)
    k4 = rhs(x + dt * k3, v1, cfg)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def integrate(x: Tensor, wind: Dict[str, Tensor], tau: float, cfg: PDEConfig, n_steps: int) -> Tuple[Tensor, float]:
    """Advance ``x`` by ``n_steps`` RK4 steps starting at time ``tau``."""
    for _ in range(n_steps):
        x = rk4_step(x, wind, tau, cfg)
        tau += cfg.dt_solver
    return x, tau


@torch.no_grad()
def simulate(n: int, cfg: PDEConfig, seed: int) -> Dict[str, Tensor]:
    """Generate ``n`` independent trajectories.

    Seeds that are too small decay back to the rest state during spin-up; such
    empty trajectories are rejected (peak of ``c`` below ``cfg.min_peak`` at the
    first saved frame) and redrawn from the same generator.

    Returns
        fields : [n, T, 2, H, W] float32   observed states (u, c)
        vel    : [n, T, 2, 1, 1] float32   hidden wind at the time of each frame
    """
    gen = torch.Generator().manual_seed(seed)
    xs, winds, n_kept = [], [], 0
    for _ in range(50):
        m = max(2 * (n - n_kept), 8)
        wind = sample_wind(m, cfg, gen)
        x, tau0 = integrate(sample_initial(m, cfg, gen), wind, 0.0, cfg, cfg.spinup)
        alive = x[:, 1].amax(dim=(-1, -2)) > cfg.min_peak
        xs.append(x[alive])
        winds.append({k: v[alive] for k, v in wind.items()})
        n_kept += int(alive.sum())
        if n_kept >= n:
            break
    else:
        raise RuntimeError("could not draw enough non-trivial initial conditions")
    x = torch.cat(xs)[:n]
    wind = {k: torch.cat([w[k] for w in winds])[:n] for k in winds[0]}
    tau = tau0
    frames, vels = [x], [wind_at(wind, tau, cfg)]
    for _ in range(cfg.T - 1):
        x, tau = integrate(x, wind, tau, cfg, cfg.n_sub)
        frames.append(x)
        vels.append(wind_at(wind, tau, cfg))
    fields = torch.stack(frames, dim=1)
    if not torch.isfinite(fields).all():
        raise FloatingPointError("PDE solver diverged; reduce dt_solver or the wind speed.")
    return {"fields": fields.float(), "vel": torch.stack(vels, dim=1).float()}


def make_splits(cfg: PDEConfig, n_train: int = 64, n_val: int = 16, n_test: int = 16,
                seed: int = 0) -> Dict[str, Dict[str, Tensor]]:
    """Independent train / validation / test trajectories (disjoint RNG streams).

    Each split draws its own initial conditions *and* its own hidden wind from
    a separately seeded generator, so no trajectory is shared between splits
    (paper Section 3.2).
    """
    return {
        "train": simulate(n_train, cfg, seed=1000 + seed),
        "val": simulate(n_val, cfg, seed=2000 + seed),
        "test": simulate(n_test, cfg, seed=3000 + seed),
    }


def channel_stats(fields: Tensor) -> Tuple[Tensor, Tensor]:
    """Per-channel mean and std over a [n, T, C, H, W] training tensor."""
    mean = fields.mean(dim=(0, 1, 3, 4))
    std = fields.std(dim=(0, 1, 3, 4)).clamp_min(1e-8)
    return mean, std
