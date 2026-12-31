"""Physics-aware cache importance: local diagnostics and calibration (Eqs. 10-15).

For a token i = (s, p) the three diagnostics are evaluated on the physical grid
*before* patch averaging, with periodic finite differences and channel-wise
training-set scale normalisation:

    g_temp = < || (X_s - X_{s-1}) / dt ||_2 >_{P_p}           (Eq. 10)
    g_spat = < || grad X_s ||_F >_{P_p}                       (Eq. 11)
    g_pde  = < | R_s | >_{P_p}                                (Eq. 12)

They are robustly normalised with training-set 5th / 95th percentiles and
clipped to [0, 1] (Eq. 14), then combined into p_i = sum_m w_m g~_m (Eq. 15).
Diagnostics that are unavailable (temporal and residual terms at the first
step) are dropped and the remaining weights renormalised.

Two physical settings are supported:

* ``PhysicalDiagnostics``     doubly periodic Cartesian box (the simulated
                              advection-reaction-diffusion benchmark);
* ``AtmosphericDiagnostics``  global latitude-longitude fields X = [T, U, V]
                              (ERA5): finite differences on the sphere
                              (``LatLonGrid``) and the effective
                              advection-diffusion residual of Eq. 13
                              (``AtmosphericPhysics``).

All diagnostics are evaluated in float32 on the device of the fields they are
given; constants (channel scales, grid metrics) are cached per device.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from . import pde_sim
from .pde_sim import PDEConfig
from .runtime import DeviceBuffers

Tensor = torch.Tensor
DIAG_NAMES = ("temp", "spat", "pde")
EARTH_RADIUS_M = 6.371e6


def patch_mean(f: Tensor, patch: int) -> Tensor:
    """Average a grid quantity [B, H, W] over patches -> [B, N] (row-major patch index)."""
    return F.avg_pool2d(f.unsqueeze(1), patch).flatten(1)


class PhysicalDiagnostics(DeviceBuffers):
    """Computes, calibrates and combines the local physical diagnostics.

    Parameters
    ----------
    pde         : governing-equation configuration of the simulated system.
    patch       : patch size (tokens are patches).
    chan_scale  : [C] training-set standard deviation of each physical channel.
    pre_filter  : optional callable applied to every field before any finite
                  difference is taken (used by `SpectralDiagnosticFilter`).
    """

    def __init__(self, pde: PDEConfig, patch: int, chan_scale: Tensor,
                 pre_filter: Optional[Callable[[Tensor], Tensor]] = None, eps: float = 1e-8):
        self.pde = pde
        self.patch = patch
        self.scale = chan_scale.detach().clone().view(-1, 1, 1)
        self.pre_filter = pre_filter
        self.eps = eps
        self.q05: Dict[str, float] = {}
        self.q95: Dict[str, float] = {}

    # ------------------------------------------------------------------ raw -- #
    @torch.no_grad()
    def raw(self, x_cur: Tensor, x_prev: Optional[Tensor], vel: Tensor) -> Dict[str, Tensor]:
        """Un-normalised diagnostics for one time step.

        x_cur, x_prev : [B, C, H, W] physical units (``x_prev`` is None at the first step)
        vel           : wind at the time of ``x_cur``, [B, 2, H, W] or [B, 2, 1, 1]
        Returns a dict name -> [B, N]; unavailable diagnostics are omitted.
        """
        if self.pre_filter is not None:
            x_cur = self.pre_filter(x_cur)
            x_prev = None if x_prev is None else self.pre_filter(x_prev)
        scale = self._on("scale", x_cur)
        g = pde_sim.grad(x_cur / scale, self.pde.dx)                      # [B, C, 2, H, W]
        out = {"spat": patch_mean(g.pow(2).sum(dim=(1, 2)).sqrt(), self.patch)}          # Eq. 11
        if x_prev is not None:
            dxdt = (x_cur - x_prev) / self.pde.dt_frame / scale
            out["temp"] = patch_mean(dxdt.pow(2).sum(dim=1).sqrt(), self.patch)          # Eq. 10
            res = pde_sim.pde_residual(x_cur, x_prev, vel, self.pde) / scale
            out["pde"] = patch_mean(res.abs().sum(dim=1), self.patch)                    # Eq. 12
        return out

    # ---------------------------------------------------------- calibration -- #
    @torch.no_grad()
    def calibrate(self, fields: Tensor, vel: Tensor) -> "PhysicalDiagnostics":
        """Training-set percentiles q_0.05 and q_0.95 of every diagnostic (Eq. 14).

        fields: [n, T, C, H, W] training trajectories; vel: [n, T, 2, h, w].
        """
        pools: Dict[str, list] = {m: [] for m in DIAG_NAMES}
        T = fields.shape[1]
        for s in range(T):
            raw = self.raw(fields[:, s], fields[:, s - 1] if s > 0 else None, vel[:, s])
            for m, val in raw.items():
                pools[m].append(val.flatten())
        for m in DIAG_NAMES:
            vals = torch.cat(pools[m]).double()
            self.q05[m] = float(torch.quantile(vals, 0.05))
            self.q95[m] = float(torch.quantile(vals, 0.95))
        return self

    def normalize(self, raw: Dict[str, Tensor]) -> Dict[str, Tensor]:
        """Eq. 14: g~ = clip((g - q05) / (q95 - q05 + eps), 0, 1)."""
        if not self.q05:
            raise RuntimeError("PhysicalDiagnostics.calibrate() must be called first")
        return {m: ((g - self.q05[m]) / (self.q95[m] - self.q05[m] + self.eps)).clamp(0.0, 1.0)
                for m, g in raw.items()}

    # ------------------------------------------------------------- scoring -- #
    @staticmethod
    def combine(norm_diag: Dict[str, Tensor], weights: Union[Sequence[float], Tensor]) -> Tensor:
        """Eq. 15: p_i = sum_m w_m g~_m with w_m >= 0, sum_m w_m = 1.

        ``weights`` is (w_temp, w_spat, w_pde) or a per-token tensor [B, N, 3].
        Unavailable diagnostics are omitted and the remaining weights are
        renormalised; if no positively weighted diagnostic is available the
        score is zero.
        """
        ref = next(iter(norm_diag.values()))
        num = torch.zeros_like(ref)
        if not torch.is_tensor(weights):
            # Global weights: plain scalars, so nothing is copied from the host.  The
            # denominator is accumulated in float32 exactly like the tensor path below.
            den = np.float32(0.0)
            for j, m in enumerate(DIAG_NAMES):
                if m in norm_diag:
                    wj = np.float32(weights[j])
                    num = num + float(wj) * norm_diag[m]
                    den = np.float32(den + wj)
            return num / float(den) if den > 0 else torch.zeros_like(num)
        w = weights.to(device=ref.device, dtype=ref.dtype)
        if w.dim() == 1:
            w = w.view(1, 1, 3).expand(*ref.shape, 3)
        den = torch.zeros_like(ref)
        for j, m in enumerate(DIAG_NAMES):
            if m in norm_diag:
                num = num + w[..., j] * norm_diag[m]
                den = den + w[..., j]
        return torch.where(den > 0, num / den.clamp_min(1e-12), torch.zeros_like(num))

    @torch.no_grad()
    def score(self, x_cur: Tensor, x_prev: Optional[Tensor], vel: Tensor,
              weights: Union[Sequence[float], Tensor]) -> Tensor:
        """Physical importance p_i of the tokens of one block: [B, N] in [0, 1]."""
        return self.combine(self.normalize(self.raw(x_cur, x_prev, vel)), weights)


# =========================================================================== #
# Latitude-longitude fields: operators on the sphere and Eq. 13
# =========================================================================== #
class LatLonGrid(DeviceBuffers):
    """Regular global latitude-longitude grid and its finite-difference operators.

    Fields are ``[..., H, W]`` with latitude along the second-to-last axis and
    longitude along the last one.  Longitude is periodic (central differences
    across the date line); latitude is not: derivatives use central differences
    in the interior and second-order one-sided differences in the first and
    last row.  The spherical metric enters as

        d/dx = 1 / (a cos(lat)) d/dlon,     d/dy = 1 / a d/dlat,
        Lap  = 1 / (a^2 cos^2(lat)) d^2/dlon^2 + 1 / (a^2 cos(lat)) d/dlat (cos(lat) d/dlat),

    with the meridional part of the Laplacian in flux form.  The flux through a
    pole vanishes; if the outermost row is neither a pole nor half a cell away
    from it (a grid whose pole row was dropped), the flux towards the missing
    pole is closed with the zonal mean of that row as the pole value.  On grids
    that contain the poles, the pole rows use the polar-cap limit
    Lap = 4 (<f>_adjacent - f_pole) / (a dlat)^2 and a zero eastward derivative
    (a pole is a single point).  Wherever |lat| exceeds ``metric_lat_cap`` the
    metric factor 1 / cos(lat) is capped; the default of 89.5 degrees leaves the
    5.625-degree and 1.5-degree WeatherBench grids exact and only guards finer
    grids - and noisy data - against the convergence of the meridians.

    Either latitude order (south-to-north or north-to-south) is accepted; d/dy
    is always the northward derivative.  Area weights are the exact areas of the
    latitude bands, normalised to mean one, so they are also valid for grids
    with pole rows.

    Units: ``unit="cell"`` (default) returns derivatives per equatorial grid
    spacing (dimensionless, comparable to a unit-spacing Cartesian grid),
    ``"radian"`` per radian and ``"metre"`` per metre.
    """

    def __init__(self, lat_deg: Sequence[float], lon_deg: Sequence[float], radius: float = EARTH_RADIUS_M,
                 metric_lat_cap: float = 89.5):
        lat = np.asarray(lat_deg, dtype=np.float64)
        lon = np.asarray(lon_deg, dtype=np.float64)
        if lat.ndim != 1 or lon.ndim != 1 or len(lat) < 3 or len(lon) < 4:
            raise ValueError("lat / lon must be 1-D with at least 3 latitudes and 4 longitudes")
        dlat = np.diff(lat)
        dlon = np.diff(lon)
        if not np.allclose(dlat, dlat[0], rtol=1e-4, atol=1e-6) or dlat[0] == 0:
            raise ValueError("latitudes must be equally spaced")
        if not np.allclose(dlon, dlon[0], rtol=1e-4, atol=1e-6) or dlon[0] <= 0:
            raise ValueError("longitudes must be equally spaced and increasing")
        if not math.isclose(len(lon) * dlon[0], 360.0, rel_tol=1e-3):
            raise ValueError("longitudes must cover the full circle (periodic grid)")
        if np.abs(lat).max() > 90.0 + 1e-6:
            raise ValueError("latitudes must lie in [-90, 90]")
        self.H, self.W = len(lat), len(lon)
        self.lat_deg, self.lon_deg = lat, lon
        self.radius = float(radius)
        self.metric_lat_cap = float(metric_lat_cap)
        self.dphi = math.radians(float(dlat[0]))                 # signed: negative for north-to-south grids
        self.dlam = 2.0 * math.pi / self.W
        phi = np.radians(lat)
        self.pole_first = bool(abs(abs(lat[0]) - 90.0) < 1e-6)
        self.pole_last = bool(abs(abs(lat[-1]) - 90.0) < 1e-6)
        cos = np.clip(np.cos(phi), 0.0, None)
        cos_safe = np.maximum(cos, math.cos(math.radians(self.metric_lat_cap)))
        cos_half = np.clip(np.cos(phi[:-1] + 0.5 * self.dphi), 0.0, None)      # between rows j and j + 1
        # interfaces beyond the first / last row: zero at (or beyond) a pole
        self.cos_edge_first = 0.0 if self.pole_first else float(max(0.0, math.cos(phi[0] - 0.5 * self.dphi))) \
            if abs(phi[0] - 0.5 * self.dphi) < 0.5 * math.pi - 1e-9 else 0.0
        self.cos_edge_last = 0.0 if self.pole_last else float(max(0.0, math.cos(phi[-1] + 0.5 * self.dphi))) \
            if abs(phi[-1] + 0.5 * self.dphi) < 0.5 * math.pi - 1e-9 else 0.0
        inv_cos_x = 1.0 / cos_safe
        if self.pole_first:
            inv_cos_x[0] = 0.0
        if self.pole_last:
            inv_cos_x[-1] = 0.0
        half = 0.5 * abs(self.dphi)
        band = np.sin(np.clip(phi + half, -0.5 * math.pi, 0.5 * math.pi)) \
            - np.sin(np.clip(phi - half, -0.5 * math.pi, 0.5 * math.pi))
        self.coslat = torch.tensor(cos, dtype=torch.float32).view(self.H, 1)
        self.inv_cos = torch.tensor(1.0 / cos_safe, dtype=torch.float32).view(self.H, 1)
        self.inv_cos_x = torch.tensor(inv_cos_x, dtype=torch.float32).view(self.H, 1)     # zero on pole rows
        self.cos_half = torch.tensor(cos_half, dtype=torch.float32).view(self.H - 1, 1)
        self.area = torch.tensor(band / band.mean(), dtype=torch.float32).view(self.H, 1)

    # ---------------------------------------------------------------- helpers -- #
    def _unit(self, unit: str, order: int = 1) -> float:
        if unit == "cell":
            return self.dlam ** order
        if unit == "radian":
            return 1.0
        if unit == "metre":
            return self.radius ** (-order)
        raise ValueError("unit must be 'cell', 'radian' or 'metre'")

    def weights(self, ref: Tensor) -> Tensor:
        """Area weights [H, 1] with mean one, on the device / dtype of ``ref``."""
        return self._on("area", ref)

    def area_mean(self, x: Tensor) -> Tensor:
        """Area-weighted mean over the two spatial axes: [..., H, W] -> [...]."""
        return (x * self._on("area", x)).mean(dim=(-2, -1))

    def to_dict(self) -> Dict[str, Any]:
        return {"H": self.H, "W": self.W, "lat_first": float(self.lat_deg[0]), "lat_last": float(self.lat_deg[-1]),
                "dlat": math.degrees(self.dphi), "dlon": math.degrees(self.dlam), "radius": self.radius,
                "metric_lat_cap": self.metric_lat_cap, "pole_rows": [self.pole_first, self.pole_last]}

    # -------------------------------------------------------------- operators -- #
    def _dlam(self, f: Tensor) -> Tensor:
        """d f / d lon (per radian), periodic central difference."""
        return (torch.roll(f, -1, dims=-1) - torch.roll(f, 1, dims=-1)) / (2.0 * self.dlam)

    def _dphi(self, f: Tensor) -> Tensor:
        """d f / d lat (per radian): central in the interior, one-sided second order at both ends."""
        c = 1.0 / (2.0 * self.dphi)
        inner = (f[..., 2:, :] - f[..., :-2, :]) * c
        first = (-3.0 * f[..., 0:1, :] + 4.0 * f[..., 1:2, :] - f[..., 2:3, :]) * c
        last = (3.0 * f[..., -1:, :] - 4.0 * f[..., -2:-1, :] + f[..., -3:-2, :]) * c
        return torch.cat([first, inner, last], dim=-2)

    def ddx(self, f: Tensor, unit: str = "cell") -> Tensor:
        """Eastward derivative 1 / (a cos(lat)) d f / d lon."""
        return self._dlam(f) * self._on("inv_cos_x", f) * self._unit(unit)

    def ddy(self, f: Tensor, unit: str = "cell") -> Tensor:
        """Northward derivative 1 / a d f / d lat."""
        return self._dphi(f) * self._unit(unit)

    def grad(self, f: Tensor, unit: str = "cell") -> Tensor:
        """[..., C, H, W] -> [..., C, 2, H, W] (0 = eastward, 1 = northward), like ``pde_sim.grad``."""
        return torch.stack([self.ddx(f, unit), self.ddy(f, unit)], dim=-3)

    def advect(self, u: Tensor, v: Tensor, f: Tensor, unit: str = "cell") -> Tensor:
        """v . grad(f) = u df/dx + v df/dy for wind components ``u`` (eastward) and ``v`` (northward)."""
        return u * self.ddx(f, unit) + v * self.ddy(f, unit)

    def laplacian(self, f: Tensor, unit: str = "cell") -> Tensor:
        """Laplace-Beltrami operator on the sphere (see the class docstring)."""
        inv_cos = self._on("inv_cos", f)
        zonal = (torch.roll(f, -1, dims=-1) - 2.0 * f + torch.roll(f, 1, dims=-1)) * (inv_cos / self.dlam) ** 2
        flux = self._on("cos_half", f) * (f[..., 1:, :] - f[..., :-1, :])       # cos(lat) df through row interfaces
        first, last = f[..., :1, :], f[..., -1:, :]
        # interfaces beyond the outermost rows: no flux through a pole, zonal-mean closure otherwise
        flux_first = self.cos_edge_first * (first - first.mean(dim=-1, keepdim=True))
        flux_last = self.cos_edge_last * (last.mean(dim=-1, keepdim=True) - last)
        merid = (torch.cat([flux, flux_last], dim=-2) - torch.cat([flux_first, flux], dim=-2)) * inv_cos / self.dphi ** 2
        lap = zonal + merid
        if self.pole_first or self.pole_last:
            cap = 4.0 / self.dphi ** 2
            rows = [lap[..., j:j + 1, :] for j in range(self.H)]
            if self.pole_first:
                rows[0] = cap * (f[..., 1:2, :].mean(dim=-1, keepdim=True)
                                 - f[..., 0:1, :].mean(dim=-1, keepdim=True)).expand_as(rows[0])
            if self.pole_last:
                rows[-1] = cap * (f[..., -2:-1, :].mean(dim=-1, keepdim=True)
                                  - f[..., -1:, :].mean(dim=-1, keepdim=True)).expand_as(rows[-1])
            lap = torch.cat([rows[0], lap[..., 1:-1, :], rows[-1]], dim=-2)
        return lap * self._unit(unit, order=2)


@dataclass(frozen=True)
class AtmosConfig:
    """Effective advection-diffusion model of Eq. 13 for X = [T, U, V, ...]."""

    dt_seconds: float = 86400.0                  # frame interval: 86400 s (daily means) or 21600 s (6-hourly)
    kappa: float = 1.0e6                         # effective horizontal diffusivity [m^2 s^-1]; 0 drops the term
    temp_channel: int = 0                        # channel of the advected scalar T (2-m temperature)
    wind_channels: Tuple[int, int] = (1, 2)      # channels of U (eastward) and V (northward) [m s^-1]
    use_residual: bool = True                    # False: temporal + spatial diagnostics only (no Eq. 13 term)
    pde_loss: str = "match"                      # physics-informed loss: "match" or "absolute" (see train_terms)
    period_frames: Optional[int] = None          # no periodically extended external wind (interface parity)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AtmosphericPhysics:
    """Eq. 13 on a latitude-longitude grid:

        R_s = (T_s - T_{s-1}) / dt + v_s . grad(T_s) - kappa Lap(T_s) - Q_s,

    with the wind v_s = [U_s, V_s] taken from the state itself.  ``residual``
    returns R_s * dt, i.e. the unexplained temperature change per frame interval
    in kelvin, which keeps all terms of order one in float32.  When no forcing
    is supplied Q_s = 0 and the residual is an activity diagnostic, not a closed
    budget: for 2-m temperature it contains radiation and surface fluxes.
    """

    def __init__(self, grid: LatLonGrid, cfg: Optional[AtmosConfig] = None):
        self.grid = grid
        self.cfg = cfg or AtmosConfig()
        if self.cfg.pde_loss not in ("match", "absolute"):
            raise ValueError("pde_loss must be 'match' or 'absolute'")
        self._adv = self.cfg.dt_seconds / grid.radius                       # (m/s) * d/d(radian) -> per frame
        self._diff = self.cfg.dt_seconds * self.cfg.kappa / grid.radius ** 2

    @property
    def period_frames(self) -> Optional[int]:
        return self.cfg.period_frames

    def temperature(self, x: Tensor) -> Tensor:
        return x[..., self.cfg.temp_channel, :, :]

    def wind(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """(U, V) of a state [..., C, H, W]."""
        iu, iv = self.cfg.wind_channels
        return x[..., iu, :, :], x[..., iv, :, :]

    def residual(self, x_cur: Tensor, x_prev: Tensor, forcing: Optional[Tensor] = None) -> Tensor:
        """R_s * dt in kelvin per frame interval: [..., C, H, W] x 2 -> [..., H, W].

        ``forcing`` is Q_s in K s^-1 (same shape as the result) when available.
        """
        T = self.temperature(x_cur)
        u, v = self.wind(x_cur)
        res = (T - self.temperature(x_prev)) + self._adv * self.grid.advect(u, v, T, unit="radian")
        if self._diff != 0.0:
            res = res - self._diff * self.grid.laplacian(T, unit="radian")
        if forcing is not None:
            res = res - self.cfg.dt_seconds * forcing
        return res

    def train_terms(self, pred: Tensor, target: Tensor, x_prev: Tensor, vel: Optional[Tensor], norm,
                    tcfg) -> Dict[str, Tensor]:
        """Physics-informed regularisers (Eqs. 27-28), area weighted.

        spat : squared difference of the spatial gradients of prediction and target.
        pde  : with ``pde_loss="match"`` the squared difference between the Eq. 13
               residual of the predicted chain and that of the true chain - the
               unknown forcing Q is then common to both and cancels to first
               order; ``"absolute"`` penalises the residual of the prediction
               itself (Eq. 28 literally), which pulls the forecast towards the
               unforced advection-diffusion solution.
        ``pred`` / ``target``: normalised [B, n, C, H, W]; ``x_prev``: physical
        field preceding each prediction.
        """
        out: Dict[str, Tensor] = {}
        w = self.grid.weights(pred)
        if tcfg.beta_s > 0:
            out["spat"] = (w * (self.grid.grad(pred) - self.grid.grad(target)).pow(2)).mean()
        if tcfg.beta_r > 0 and self.cfg.use_residual:
            std_t = norm.stats(x_prev)[1][self.cfg.temp_channel]
            res = self.residual(norm.decode(pred), x_prev)
            if self.cfg.pde_loss == "match":
                x_true = norm.decode(target)
                res = res - self.residual(x_true, torch.cat([x_prev[:, :1], x_true[:, :-1]], dim=1))
            out["pde"] = (w * (res / std_t).pow(2)).mean()
        return out


class AtmosphericDiagnostics(PhysicalDiagnostics):
    """Eqs. 10-12 for global atmospheric fields X = [T, U, V, ...].

        g_temp = < || (X_s - X_{s-1}) / sigma ||_2 >_patch            change per frame interval
        g_spat = < || grad (X_s / sigma) ||_F >_patch                 spherical gradient per grid spacing
        g_pde  = < | R_s dt | / sigma_T >_patch                       Eq. 13 (omitted if ``use_residual=False``)

    ``sigma`` are the training-period standard deviations of the channels.  The
    wind is read from the state, so ``raw`` needs no external velocity.
    """

    def __init__(self, physics: AtmosphericPhysics, patch: int, chan_scale: Tensor,
                 pre_filter: Optional[Callable[[Tensor], Tensor]] = None, eps: float = 1e-8):
        super().__init__(None, patch, chan_scale, pre_filter, eps)
        self.physics = physics
        self.grid = physics.grid

    @torch.no_grad()
    def raw(self, x_cur: Tensor, x_prev: Optional[Tensor], vel: Optional[Tensor] = None) -> Dict[str, Tensor]:
        if self.pre_filter is not None:
            x_cur = self.pre_filter(x_cur)
            x_prev = None if x_prev is None else self.pre_filter(x_prev)
        scale = self._on("scale", x_cur)
        g = self.grid.grad(x_cur / scale)                                           # [B, C, 2, H, W]
        out = {"spat": patch_mean(g.pow(2).sum(dim=(1, 2)).sqrt(), self.patch)}     # Eq. 11
        if x_prev is not None:
            out["temp"] = patch_mean(((x_cur - x_prev) / scale).pow(2).sum(dim=1).sqrt(), self.patch)   # Eq. 10
            if self.physics.cfg.use_residual:
                res = self.physics.residual(x_cur, x_prev) / scale[self.physics.cfg.temp_channel]
                out["pde"] = patch_mean(res.abs(), self.patch)                      # Eq. 12 with Eq. 13
        return out

    @torch.no_grad()
    def calibrate(self, frames: Any, vel: Optional[Tensor] = None, chunk: int = 256,
                  max_values: int = 8_000_000, seed: int = 0,
                  device: Optional[torch.device] = None) -> "AtmosphericDiagnostics":
        """Percentiles q_0.05 / q_0.95 of every diagnostic over a training-period series.

        frames : [T, C, H, W] consecutive training fields - a tensor or a numpy
                 array / memmap.  The series is processed in chunks of ``chunk``
                 frames on ``device`` (default: the device of ``frames`` if it is
                 a tensor, else the CPU), so a multi-gigabyte training period
                 never has to fit into accelerator memory.
        If the series yields more than ``max_values`` token values per diagnostic,
        a fixed random subset is used for the quantiles.
        """
        T = frames.shape[0]
        if T < 2:
            raise ValueError("calibration needs at least two consecutive frames")
        if device is None:
            device = frames.device if torch.is_tensor(frames) else torch.device("cpu")
        pools: Dict[str, List[Tensor]] = {}
        for i0 in range(0, T - 1, chunk):
            block = frames[i0:min(T, i0 + chunk + 1)]
            if not torch.is_tensor(block):
                block = torch.from_numpy(np.array(block, dtype=np.float32))        # private copy of a memory-mapped slice
            block = block.to(device=device, dtype=torch.float32, non_blocking=True)
            for m, val in self.raw(block[1:], block[:-1]).items():
                pools.setdefault(m, []).append(val.flatten().cpu())
        gen = torch.Generator().manual_seed(seed)
        self.q05, self.q95 = {}, {}
        for m, parts in pools.items():
            vals = torch.cat(parts)
            if vals.numel() > max_values:
                vals = vals[torch.randperm(vals.numel(), generator=gen)[:max_values]]
            q = np.quantile(vals.double().numpy(), [0.05, 0.95])
            self.q05[m], self.q95[m] = float(q[0]), float(q[1])
        return self
