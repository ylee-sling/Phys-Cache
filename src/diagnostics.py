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
"""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from . import pde_sim
from .pde_sim import PDEConfig

Tensor = torch.Tensor
DIAG_NAMES = ("temp", "spat", "pde")


def patch_mean(f: Tensor, patch: int) -> Tensor:
    """Average a grid quantity [B, H, W] over patches -> [B, N] (row-major patch index)."""
    return F.avg_pool2d(f.unsqueeze(1), patch).flatten(1)


class PhysicalDiagnostics:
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
        scale = self.scale.to(x_cur)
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
        w = torch.as_tensor(weights, dtype=ref.dtype, device=ref.device)
        if w.dim() == 1:
            w = w.view(1, 1, 3).expand(*ref.shape, 3)
        num = torch.zeros_like(ref)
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
