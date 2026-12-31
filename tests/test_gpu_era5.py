"""Unit tests for the GPU refactor and the ERA5 extension.

Run with:  pytest tests/test_gpu_era5.py        (pytest alone runs both test files)

Covered: latitude-longitude operators and the Eq. 13 residual, area-weighted
metrics, device / mixed-precision handling (CPU autocast and the ``meta``
device stand in for an accelerator; CUDA-only checks are skipped without a
GPU), the DataLoader pipeline, the timing / memory profiler hooks, the ERA5
data pipeline, the spherical symbolic filters and the two smoke tests that run
the ERA5 experiment and the benchmark end to end.
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import warnings

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src import era5_data as E                                             # noqa: E402
from src import evaluation as ev                                           # noqa: E402
from src import pde_sim                                                     # noqa: E402
from src.cache_policies import (H2O, FullCache, PhysCache, RandomEviction, SlidingWindow,  # noqa: E402
                                StreamingLLM, budget_from_ratio, run_rollout)
from src.data import (ReplacementBatchSampler, TrajectoryDataset, endless, make_loader,   # noqa: E402
                      split_to_device)
from src.diagnostics import (EARTH_RADIUS_M, AtmosConfig, AtmosphericDiagnostics, AtmosphericPhysics,  # noqa: E402
                             LatLonGrid, PhysicalDiagnostics)
from src.model import (BlockCausalForecaster, ModelConfig, Normalizer, StaticKVCache,  # noqa: E402
                       TrainConfig, freeze, rollout_losses, teacher_forced_losses, train_backbone)
from src.pde_sim import PDEConfig                                            # noqa: E402
from src.runtime import (NULL_PROFILER, EventTimer, MemoryTracker, RolloutProfiler, add_runtime_args,  # noqa: E402
                         configure_backends, make_generator, make_runtime, memory_snapshot, resolve_amp,
                         resolve_device, runtime_from_args, to_device)
from src.symbolic_filters import (AtmosphericRegimeGate, SphericalLowPass, SphericalProjectionFilter,  # noqa: E402
                                  SphericalSpectralDiagnosticFilter, SphericalTransportFilter,
                                  UpstreamTransportSymbolicFilter, DynamicRegimeSymbolicGate,
                                  PhysicalProjectionFilter, SpectralDiagnosticFilter, sphere_extend, sphere_rows)

CUDA = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not CUDA, reason="needs a CUDA device")
H, W, P = 16, 32, 4
L, K = 6, 4
N = (H // P) * (W // P)
N_FULL = (L + K - 1) * N


# --------------------------------------------------------------------------- #
# Fixtures: a small synthetic latitude-longitude world
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def series():
    return E.synthetic_series(n_frames=80, H=H, W=W, seed=0)


@pytest.fixture(scope="module")
def frames(series):
    return series.tensor(0, series.T)


@pytest.fixture(scope="module")
def norm(frames):
    return Normalizer(frames[:50].mean(dim=(0, 2, 3)), frames[:50].std(dim=(0, 2, 3)))


@pytest.fixture(scope="module")
def physics(series):
    return AtmosphericPhysics(series.grid(), AtmosConfig())


@pytest.fixture(scope="module")
def diag(physics, norm, frames):
    return AtmosphericDiagnostics(physics, P, norm.std.flatten()).calibrate(frames[:50])


def make_model(seed: int = 0, **kw) -> BlockCausalForecaster:
    torch.manual_seed(seed)
    cfg = dict(C=3, H=H, W=W, patch=P, d_model=32, n_heads=4, n_layers=2, max_T=16, bc="latlon")
    cfg.update(kw)
    m = BlockCausalForecaster(ModelConfig(**cfg))
    torch.nn.init.normal_(m.decoder[-1].weight, std=0.05)      # make the untrained forecast differ from persistence
    return m


@pytest.fixture(scope="module")
def model():
    return freeze(make_model())


@pytest.fixture(scope="module")
def windows(frames):
    """Two forecast windows: context [2, L, C, H, W] and targets [2, K, C, H, W]."""
    x = torch.stack([frames[50:50 + L + K], frames[60:60 + L + K]])
    return x[:, :L], x[:, L:]


def harmonics(grid: LatLonGrid):
    phi = torch.tensor(np.radians(grid.lat_deg), dtype=torch.float64).view(-1, 1)
    lam = torch.tensor(np.radians(grid.lon_deg), dtype=torch.float64).view(1, -1)
    return phi, lam


def grid_of(h: int, w: int, drop_south: bool = False, flip: bool = False) -> LatLonGrid:
    lat, lon = E.equiangular_grid(h, w)
    if drop_south:
        lat = lat[1:]
    return LatLonGrid(lat[::-1].copy() if flip else lat, lon)


# --------------------------------------------------------------------------- #
# 1. Latitude-longitude operators
# --------------------------------------------------------------------------- #
def test_grid_validation_and_area_weights():
    g = grid_of(32, 64)
    assert (g.H, g.W) == (32, 64) and not g.pole_first and not g.pole_last
    w = g.area.flatten()
    assert torch.isclose(w.mean(), torch.tensor(1.0), atol=1e-6)
    cos = torch.cos(torch.tensor(np.radians(g.lat_deg), dtype=torch.float32))
    assert torch.allclose(w, cos / cos.mean(), atol=1e-5)                 # cell-centre grid: weights ~ cos(lat)
    gp = grid_of(121, 240)
    assert gp.pole_first and gp.pole_last and float(gp.area[0]) > 0       # pole rows keep their small cap area
    assert torch.isclose(gp.area.mean(), torch.tensor(1.0), atol=1e-6)
    phi, _ = harmonics(gp)
    f = (torch.sin(phi) ** 2).float().expand(gp.H, gp.W)
    assert abs(float(gp.area_mean(f)) - 1.0 / 3.0) < 1e-4                 # mean of sin^2 over the sphere
    assert abs(float(g.area_mean(torch.ones(3, g.H, g.W)).mean()) - 1.0) < 1e-6
    with pytest.raises(ValueError):
        LatLonGrid([0.0, 10.0, 30.0], np.arange(8) * 45.0)                # unequal latitude spacing
    with pytest.raises(ValueError):
        LatLonGrid(np.linspace(-80, 80, 9), np.arange(8) * 30.0)          # longitudes do not close the circle


@pytest.mark.parametrize("h,w,drop,tol", [(32, 64, False, 0.03), (64, 128, False, 0.008), (121, 240, False, 0.005),
                                          (121, 240, True, 0.005)])
def test_spherical_derivatives_against_harmonics(h, w, drop, tol):
    g = grid_of(h, w, drop_south=drop)
    phi, lam = harmonics(g)
    y11 = (torch.cos(phi) * torch.cos(lam)).float()
    interior = slice(1 if g.pole_first else 0, g.H - (1 if g.pole_last else 0))

    def rel(a, b, rows=slice(None)):
        wgt = g.weights(a)[rows]
        return float(((wgt * (a[rows] - b[rows]) ** 2).mean() / (wgt * b[rows] ** 2).mean()).sqrt())

    ddx_true = (-torch.sin(lam)).float().expand(g.H, g.W)
    ddy_true = (-torch.sin(phi) * torch.cos(lam)).float()
    assert rel(g.ddx(y11, unit="radian"), ddx_true, interior) < tol          # (no eastward derivative on pole rows)
    assert rel(g.ddy(y11, unit="radian"), ddy_true) < tol
    for field, eig in ((torch.sin(phi).float().expand(g.H, g.W), -2.0), (y11, -2.0),
                       ((torch.cos(phi) ** 2 * torch.cos(2 * lam)).float(), -6.0)):
        assert rel(g.laplacian(field, unit="radian"), eig * field) < 4 * tol


def test_derivatives_converge_at_second_order():
    errs = []
    for h, w in ((32, 64), (64, 128)):
        g = grid_of(h, w)
        phi, lam = harmonics(g)
        f = (torch.cos(phi) ** 2 * torch.cos(2 * lam)).float()
        lap = g.laplacian(f, unit="radian")
        wgt = g.weights(f)
        errs.append(float(((wgt * (lap + 6 * f) ** 2).mean()).sqrt()))
    assert errs[0] / errs[1] > 3.0                                        # ~4 for a second-order scheme


def test_longitude_is_periodic_latitude_is_not():
    g = grid_of(32, 64)
    torch.manual_seed(0)
    f = torch.randn(2, 3, g.H, g.W)
    for op in (g.ddx, g.ddy, g.laplacian):
        assert torch.allclose(op(torch.roll(f, 7, dims=-1)), torch.roll(op(f), 7, dims=-1), atol=1e-4)
    phi, lam = harmonics(g)
    lat_field = phi.float().expand(g.H, g.W)                              # f = latitude: not periodic across the poles
    assert torch.allclose(g.ddy(lat_field, unit="radian"), torch.ones(g.H, g.W), atol=1e-4)
    # cos(lat) metric: the same zonal wave has a 1 / cos(lat) larger eastward derivative at high latitude
    wave = torch.sin(lam).float().expand(g.H, g.W)
    ratio = g.ddx(wave, unit="radian")[:, 5] / g.ddx(wave, unit="radian")[g.H // 2, 5]
    cos = torch.cos(phi.float().flatten())
    assert torch.allclose(ratio, cos[g.H // 2] / cos, rtol=1e-4)


def test_units_and_orientation():
    g, gf = grid_of(32, 64), grid_of(32, 64, flip=True)
    phi, lam = harmonics(g)
    f = (torch.cos(phi) * torch.cos(lam) + 0.3 * torch.sin(2 * phi)).float()
    a = EARTH_RADIUS_M
    assert torch.allclose(g.ddy(f, unit="metre") * a, g.ddy(f, unit="radian"), rtol=1e-5)
    assert torch.allclose(g.ddy(f, unit="cell"), g.ddy(f, unit="radian") * g.dlam, rtol=1e-5)
    assert torch.allclose(g.laplacian(f, unit="metre") * a ** 2, g.laplacian(f, unit="radian"), rtol=1e-4)
    with pytest.raises(ValueError):
        g.ddx(f, unit="furlong")
    flipped = torch.flip(f, dims=(-2,))                                   # north-to-south storage: same physics
    for name in ("ddx", "ddy", "laplacian"):
        assert torch.allclose(torch.flip(getattr(gf, name)(flipped, unit="radian"), dims=(-2,)),
                              getattr(g, name)(f, unit="radian"), atol=2e-4)
    assert g.grad(f.unsqueeze(0)).shape == (1, 2, g.H, g.W)
    u = torch.ones(g.H, g.W)
    assert torch.allclose(g.advect(u, 0 * u, f), g.ddx(f), atol=1e-6)


def test_pole_rows_have_no_eastward_derivative():
    g = grid_of(121, 240)
    torch.manual_seed(0)
    f = torch.randn(g.H, g.W)
    d = g.ddx(f)
    assert float(d[0].abs().max()) == 0.0 and float(d[-1].abs().max()) == 0.0
    lap = g.laplacian(f, unit="radian")
    assert float(lap[0].std()) < 1e-3 and float(lap[-1].std()) < 1e-3     # a single value at each pole


# --------------------------------------------------------------------------- #
# 2. Effective advection-diffusion residual (Eq. 13) and atmospheric diagnostics
# --------------------------------------------------------------------------- #
def state(T, u, v):
    return torch.stack([T, u, v], dim=-3)


def test_residual_vanishes_for_advected_temperature():
    g = grid_of(32, 64)
    cfg = AtmosConfig(kappa=0.0)
    phys = AtmosphericPhysics(g, cfg)
    phi, lam = harmonics(g)
    step = 0.01                                                           # rotation angle per frame [rad]
    omega = step / cfg.dt_seconds
    u = (omega * g.radius * torch.cos(phi)).float().expand(g.H, g.W)      # solid-body rotation
    v = torch.zeros(g.H, g.W)

    def temp(k):
        return (280.0 + 20.0 * torch.cos(phi) * torch.cos(lam - k * step)).float()

    res = phys.residual(state(temp(1), u, v), state(temp(0), u, v))
    tendency = temp(1) - temp(0)
    assert float(res.pow(2).mean().sqrt()) < 0.02 * float(tendency.pow(2).mean().sqrt())
    still = phys.residual(state(temp(1), 0 * u, v), state(temp(0), 0 * u, v))    # without wind nothing explains it
    assert torch.allclose(still, tendency, atol=1e-5)
    assert res.shape == (g.H, g.W)


def test_residual_vanishes_for_diffusing_temperature_and_handles_forcing():
    g = grid_of(64, 128)
    cfg = AtmosConfig(kappa=1.0e6)
    phys = AtmosphericPhysics(g, cfg)
    phi, _ = harmonics(g)
    eps = 2.0 * cfg.kappa * cfg.dt_seconds / g.radius ** 2                # decay of Y_1^0 per frame
    zero = torch.zeros(g.H, g.W)
    t1 = (30.0 * torch.sin(phi)).float().expand(g.H, g.W)
    t0 = t1 * math.exp(eps)
    res = phys.residual(state(t1, zero, zero), state(t0, zero, zero))
    diffusive = eps * t1
    assert float(res.pow(2).mean().sqrt()) < 0.05 * float(diffusive.pow(2).mean().sqrt())
    q = torch.full((g.H, g.W), 1.0e-6)                                    # forcing Q in K / s
    forced = phys.residual(state(t1, zero, zero), state(t0, zero, zero), forcing=q)
    assert torch.allclose(forced, res - cfg.dt_seconds * q, atol=1e-6)
    no_diff = AtmosphericPhysics(g, AtmosConfig(kappa=0.0)).residual(state(t1, zero, zero), state(t0, zero, zero))
    assert torch.allclose(no_diff, t1 - t0, atol=1e-6)                    # kappa = 0 drops the diffusion term
    with pytest.raises(ValueError):
        AtmosphericPhysics(g, AtmosConfig(pde_loss="something"))


def test_atmospheric_diagnostics(physics, norm, frames, diag):
    x = frames[50:54]
    raw = diag.raw(x[1:], x[:-1])
    assert set(raw) == {"temp", "spat", "pde"}
    assert all(v.shape == (3, N) and bool((v >= 0).all()) for v in raw.values())
    assert set(diag.raw(x[:1], None)) == {"spat"}                         # first step: no previous field
    for m in ("temp", "spat", "pde"):
        assert diag.q05[m] < diag.q95[m]
    nd = diag.normalize(raw)
    assert all(float(v.min()) >= 0.0 and float(v.max()) <= 1.0 for v in nd.values())
    p = diag.combine(nd, (1 / 3, 1 / 3, 1 / 3))
    assert p.shape == (3, N) and float(p.min()) >= 0.0 and float(p.max()) <= 1.0
    cfg = AtmosConfig(use_residual=False)                                 # temp + spat only
    d2 = AtmosphericDiagnostics(AtmosphericPhysics(physics.grid, cfg), P, norm.std.flatten()).calibrate(frames[:50])
    assert set(d2.raw(x[1:], x[:-1])) == {"temp", "spat"} and "pde" not in d2.q05
    with pytest.raises(ValueError):
        AtmosphericDiagnostics(physics, P, norm.std.flatten()).calibrate(frames[:1])
    # numpy / memory-mapped input in chunks gives the same percentiles as one tensor
    d3 = AtmosphericDiagnostics(physics, P, norm.std.flatten()).calibrate(frames[:50].numpy(), chunk=7)
    assert all(abs(d3.q95[m] - diag.q95[m]) < 1e-5 * max(1.0, diag.q95[m]) for m in diag.q95)


def test_physics_informed_loss_terms(physics, norm, frames):
    tcfg = TrainConfig(beta_s=1.0, beta_r=0.05)
    x = frames[50:56].unsqueeze(0)
    target = norm.encode(x[:, 1:])
    terms = physics.train_terms(target, target, x[:, :-1], None, norm, tcfg)
    assert float(terms["spat"]) == 0.0 and float(terms["pde"]) < 1e-8      # perfect forecast: nothing to penalise
    pred = target + 0.1 * torch.randn(target.shape, generator=torch.Generator().manual_seed(0))
    terms = physics.train_terms(pred, target, x[:, :-1], None, norm, tcfg)
    assert float(terms["spat"]) > 0 and float(terms["pde"]) > 0
    absolute = AtmosphericPhysics(physics.grid, AtmosConfig(pde_loss="absolute"))
    assert float(absolute.train_terms(target, target, x[:, :-1], None, norm, tcfg)["pde"]) > 0   # true fields are forced
    assert physics.train_terms(pred, target, x[:, :-1], None, norm, TrainConfig()) == {}


# --------------------------------------------------------------------------- #
# 3. Area-weighted metrics
# --------------------------------------------------------------------------- #
def test_area_weighted_errors_match_manual_computation(physics, norm, windows):
    ctx, truth = windows
    grid = physics.grid
    torch.manual_seed(1)
    preds = truth + torch.randn_like(truth) * norm.std
    met = ev.latlon_rollout_metrics(preds, truth, ctx[:, -1], physics, norm)
    cos = np.cos(np.radians(grid.lat_deg))
    wgt = torch.tensor(cos / cos.mean(), dtype=torch.float32).view(H, 1)
    z = (preds - truth) / norm.std
    manual = (z.pow(2) * wgt).mean(dim=(-2, -1))                           # [B, K, C]
    assert torch.allclose(met["mse_h"], manual.mean(dim=-1), rtol=1e-5)
    assert torch.allclose(met["mse_ch"], ((preds - truth).pow(2) * wgt).mean(dim=(-2, -1)), rtol=1e-4)
    assert torch.allclose(met["mae"], (z.abs() * wgt).mean(dim=(1, 2, 3, 4)), rtol=1e-5)
    assert torch.allclose(met["mae_ch"], ((preds - truth).abs() * wgt).mean(dim=(1, 3, 4)), rtol=1e-4)
    assert met["mse_h"].shape == (2, K) and met["mse_ch"].shape == (2, K, 3)
    lead = ev.lead_rmse(met["mse_ch"], (1, K, K + 5))
    assert set(lead) == {1, K} and len(lead[1]) == 3
    assert abs(lead[K][0] - float(met["mse_ch"][:, K - 1, 0].mean().sqrt())) < 1e-6


def test_polar_errors_weigh_less_than_equatorial_errors(physics, norm, windows):
    ctx, truth = windows
    grid = physics.grid

    def mse_with_error_in_row(row):
        preds = truth.clone()
        preds[..., row, :] += 5.0
        return float(ev.latlon_rollout_metrics(preds, truth, ctx[:, -1], physics, norm)["mse_h"].mean())

    polar, equatorial = mse_with_error_in_row(0), mse_with_error_in_row(H // 2)
    cos = np.cos(np.radians(grid.lat_deg))
    assert abs(equatorial / polar - cos[H // 2] / cos[0]) < 1e-3 * cos[H // 2] / cos[0]
    unweighted = (5.0 / norm.std.flatten()).pow(2).mean() / H               # what an unweighted mean would give
    assert polar < float(unweighted) < equatorial


def test_perfect_forecast_and_reference_forecasts(physics, norm, windows):
    ctx, truth = windows
    clim = truth.mean(dim=(0, 1), keepdim=True).expand_as(truth).contiguous()
    met = ev.latlon_rollout_metrics(truth, truth, ctx[:, -1], physics, norm, clim=clim)
    for k in ("mse_h", "mae", "e_grad", "e_pde_match", "spec_err", "spec_hf", "mass_drift", "var_drift"):
        assert float(met[k].abs().max()) < 1e-6, k
    assert float(met["e_pde"].min()) > 0                                    # the truth itself is not residual free
    assert torch.allclose(met["acc_h"], torch.ones(2, K), atol=1e-5)
    assert abs(ev.latlon_truth_residual(truth, ctx[:, -1], physics, norm) - float(met["e_pde"].mean())) < 1e-6
    batches = [{"ctx": ctx, "target": truth, "clim": clim}]
    pers = ev.evaluate_reference_latlon(batches, physics, norm, K, "persistence", horizons=(1, K))
    manual = ev.latlon_rollout_metrics(ctx[:, -1:].expand_as(truth), truth, ctx[:, -1], physics, norm)
    assert abs(pers["rmse"] - ev.pooled_rmse(manual["mse_h"])) < 1e-7 and pers["n_forecasts"] == 2
    clim_ref = ev.evaluate_reference_latlon(batches, physics, norm, K, "climatology", horizons=(1, K))
    assert set(clim_ref["rmse_lead"]) == {1, K} and clim_ref["rmse"] > 0
    with pytest.raises(ValueError):
        ev.evaluate_reference_latlon([{"ctx": ctx, "target": truth}], physics, norm, K, "climatology")
    with pytest.raises(ValueError):
        ev.evaluate_reference_latlon(batches, physics, norm, K, "analog")


def test_zonal_spectrum_and_relative_metrics(physics):
    grid = physics.grid
    torch.manual_seed(0)
    x = torch.randn(2, 3, H, W)
    spec = ev.zonal_spectrum(x, grid)
    assert spec.shape == (2, 3, W // 2 + 1)
    assert torch.allclose(spec.sum(-1), grid.area_mean(x.pow(2)), rtol=1e-5)          # Parseval
    lam = torch.tensor(np.radians(grid.lon_deg), dtype=torch.float32)
    wave = torch.cos(3 * lam).expand(H, W)
    s = ev.zonal_spectrum(wave, grid)
    assert abs(float(s[3]) - 0.5) < 1e-5 and float(s.sum() - s[3]) < 1e-6              # all energy at m = 3
    assert ev.relative_degradation(1.1, 1.0) == pytest.approx(10.0)
    assert ev.memory_reduction(25.0, 100.0) == pytest.approx(75.0)


def test_smoothed_forecast_has_gradient_and_spectral_error(physics, norm, windows):
    ctx, truth = windows
    smooth = (truth + torch.roll(truth, 1, dims=-1) + torch.roll(truth, -1, dims=-1)) / 3.0
    met = ev.latlon_rollout_metrics(smooth, truth, ctx[:, -1], physics, norm)
    assert float(met["e_grad"].min()) > 0 and float(met["spec_err"].min()) > 0
    assert float(met["spec_hf_signed"].max()) < 0                           # smoothing removes small-scale energy
    assert float(met["mass_drift"].max()) < 1e-4                            # ... but conserves the global mean


def test_block_bootstrap():
    gen = torch.Generator().manual_seed(0)
    a, b = torch.rand(40, 5, generator=gen), torch.rand(40, 5, generator=gen)
    iid = ev.paired_bootstrap(a, b, 300, 0, "rmse")
    again = ev.paired_bootstrap(a, b, 300, 0, "rmse", block=1)
    assert iid == again and iid["lo"] <= iid["diff"] <= iid["hi"]
    blocked = ev.paired_bootstrap(a, b, 300, 0, "rmse", block=5)
    assert blocked["diff"] == pytest.approx(iid["diff"]) and blocked["lo"] < blocked["hi"]
    # serially correlated differences: resampling whole blocks widens the interval
    base = torch.randn(8, generator=gen).repeat_interleave(10)
    x, y = (1.0 + 0.5 * base).clamp_min(0.01), torch.ones(80)
    assert (lambda r: r["hi"] - r["lo"])(ev.paired_bootstrap(x, y, 500, 0, "mean", block=10)) > \
        1.5 * (lambda r: r["hi"] - r["lo"])(ev.paired_bootstrap(x, y, 500, 0, "mean"))


# --------------------------------------------------------------------------- #
# 4. Device selection, TF32 and mixed precision
# --------------------------------------------------------------------------- #
def test_resolve_device_and_cpu_fallback():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type == ("cuda" if CUDA else "cpu")
    assert resolve_device(None).type == ("cuda" if CUDA else "cpu")
    if not CUDA:
        with pytest.warns(UserWarning, match="falling back to the CPU"):
            assert resolve_device("cuda").type == "cpu"
        with pytest.warns(UserWarning):
            rt = make_runtime("cuda", "bf16")
        assert rt.device.type == "cpu" and rt.amp == "fp32" and rt.amp_dtype is None and rt.tf32 is False


def test_amp_resolution_and_runtime_arguments():
    cpu = torch.device("cpu")
    assert resolve_amp("bf16", cpu) == ("fp32", None)                      # CPU runs are float32 ...
    assert resolve_amp("fp16", cpu) == ("fp32", None)
    assert resolve_amp("bf16", cpu, allow_cpu=True) == ("bf16", torch.bfloat16)   # ... unless the tests ask for autocast
    assert resolve_amp("fp16", cpu, allow_cpu=True) == ("fp16", torch.float16)
    assert resolve_amp("fp32", cpu, allow_cpu=True) == ("fp32", None)
    with pytest.raises(ValueError):
        resolve_amp("fp8", cpu)
    import argparse
    ap = argparse.ArgumentParser()
    add_runtime_args(ap)
    args = ap.parse_args([])
    assert (args.device, args.amp, args.num_workers, args.no_tf32) == ("auto", "bf16", 0, False)   # bf16 is the default
    args = ap.parse_args(["--device", "cpu", "--amp", "fp16", "--num-workers", "3", "--no-tf32"])
    rt = runtime_from_args(args)
    assert rt.device.type == "cpu" and rt.requested_amp == "fp16" and rt.amp == "fp32" and rt.num_workers == 3
    assert not rt.grad_scaler().is_enabled()                               # loss scaling only for fp16 on CUDA
    info = rt.describe()
    assert info["device"] == "cpu" and info["amp"] == "fp32" and "torch" in info
    with rt.autocast():
        assert not torch.is_autocast_enabled("cpu")


def test_tf32_flags_are_left_alone_on_the_cpu():
    before = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    assert configure_backends(torch.device("cpu"), tf32=True) == {"tf32": False}
    assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == before


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mixed_precision_inside_the_backbone(dtype, norm, windows):
    ctx, _ = windows
    z = norm.encode(ctx)
    ref, amp = freeze(make_model()), freeze(make_model()).set_amp(dtype)
    assert ref.kv_dtype == torch.float32 and amp.kv_dtype == dtype
    with torch.no_grad():
        p_ref, c_ref = ref.forward_sequence(z, return_kv=True)
        p_amp, c_amp = amp.forward_sequence(z, return_kv=True)
        out = amp.step(z[:, 0], 0, amp.empty_cache(2))
    assert p_amp.dtype == torch.float32 and c_amp.k.dtype == dtype and c_amp.v.dtype == dtype
    assert c_amp.nbytes * 2 == c_ref.nbytes                                 # half the persistent KV bytes
    assert float((p_amp - p_ref).abs().max()) < (0.05 if dtype == torch.bfloat16 else 0.01)
    assert out.pred.dtype == torch.float32 and out.relevance.dtype == torch.float32
    assert out.k_new.dtype == dtype
    with pytest.raises(ValueError):
        amp.set_amp(torch.float64)
    assert amp.set_amp(None).kv_dtype == torch.float32


def test_rollout_under_mixed_precision_matches_float32(norm, diag, windows):
    ctx, truth = windows
    budget = budget_from_ratio(0.5, N_FULL, 2, N)
    ref, amp = freeze(make_model()), freeze(make_model()).set_amp(torch.bfloat16)
    for policy, b in ((FullCache(), None), (PhysCache(diag, 0.5), budget)):
        r32 = run_rollout(ref, norm, policy, ctx, None, K, b)
        r16 = run_rollout(amp, norm, policy, ctx, None, K, b)
        assert r16.preds.dtype == torch.float32 and bool(torch.isfinite(r16.preds).all())
        assert r16.engine.cache.k.dtype == torch.bfloat16 and r16.engine.cache.is_static
        assert r16.kv_bytes[-1] * 2 == r32.kv_bytes[-1]
        scale = norm.std.flatten().view(1, 1, 3, 1, 1)
        assert float(((r16.preds - r32.preds) / scale).abs().max()) < 0.1
        if b is None:                                                       # same decisions are not guaranteed with eviction
            met16 = ev.latlon_rollout_metrics(r16.preds, truth, ctx[:, -1], AtmosphericPhysics(diag.grid), norm)
            met32 = ev.latlon_rollout_metrics(r32.preds, truth, ctx[:, -1], AtmosphericPhysics(diag.grid), norm)
            assert abs(ev.pooled_rmse(met16["mse_h"]) / ev.pooled_rmse(met32["mse_h"]) - 1.0) < 0.02


def test_float64_is_confined_to_the_oracle_copy(model, norm, diag, windows):
    ctx, truth = windows
    amp = freeze(make_model()).set_amp(torch.bfloat16)
    m64 = ev.double_model(amp)
    assert m64.amp_dtype is None and m64.pos_space.dtype == torch.float64
    assert amp.amp_dtype == torch.bfloat16 and amp.pos_space.dtype == torch.float32   # the original is untouched
    ref, first = ev.decision_state(m64, norm, PhysCache(diag, 0.5, always_score=True), ctx[:1].double(), None)
    assert ref.cache.k.dtype == torch.float64 and not ref.cache.is_static
    ids = RolloutIds(ref)
    losses = ev.counterfactual_losses(m64, norm, ref, first, truth[0].double(), [[], [ids[0]], ids[:N]], None, None)
    assert losses.dtype == torch.float64 and losses.shape == (3, K) and losses.device.type == "cpu"
    assert float(losses[2, -1]) != float(losses[0, -1])                    # removing a whole block changes the rollout
    assert float(losses[0, 0]) == float(losses[1, 0])                      # the first forecast precedes the removal


def RolloutIds(engine):
    return ((engine.meta["time"][0] - 1) * engine.N + engine.meta["patch"][0]).tolist()


def test_static_cache_equals_functional_cache(model, norm, diag, windows):
    ctx, _ = windows
    budget = budget_from_ratio(0.5, N_FULL, 2, N)
    for policy, b in ((FullCache(), None), (PhysCache(diag, 0.5), budget), (H2O(), budget), (SlidingWindow(), budget)):
        static = run_rollout(model, norm, policy, ctx, None, K, b, static_cache=True)
        functional = run_rollout(model, norm, policy, ctx, None, K, b, static_cache=False)
        assert static.engine.cache.is_static and not functional.engine.cache.is_static
        assert torch.allclose(static.preds, functional.preds, atol=1e-5, rtol=1e-5)
        assert static.occupancy == functional.occupancy and static.kv_bytes == functional.kv_bytes
        assert torch.equal(static.engine.meta["time"], functional.engine.meta["time"])
        assert torch.allclose(static.engine.cache.k, functional.engine.cache.k, atol=1e-5)
        cap = N_FULL if b is None else b + N
        assert static.engine.cache.capacity == cap
        assert static.engine.cache.allocated_bytes == 2 * 2 * 4 * cap * 8 * 4   # K and V, layers, heads, slots, dims, bytes


def test_static_cache_overflow_and_in_place_compaction():
    cache = StaticKVCache(torch.zeros(1, 1, 1, 6, 2), torch.zeros(1, 1, 1, 6, 2))
    k = torch.arange(8.0).view(1, 1, 4, 2)
    cache.write(0, k, -k)
    cache.commit(4)
    assert cache.n_tokens == 4 and cache.nbytes == 2 * 4 * 2 * 4 and cache.k.shape == (1, 1, 1, 4, 2)
    buffer_id = cache._k.data_ptr()
    cache.gather(torch.tensor([[1, 3]]))
    assert cache.n_tokens == 2 and cache._k.data_ptr() == buffer_id         # compacted without re-allocation
    assert torch.equal(cache.k[0, 0, 0], torch.tensor([[2.0, 3.0], [6.0, 7.0]]))
    assert torch.equal(cache.v[0, 0, 0], -torch.tensor([[2.0, 3.0], [6.0, 7.0]]))
    with pytest.raises(RuntimeError, match="overflow"):
        cache.write(0, torch.zeros(1, 1, 5, 2), torch.zeros(1, 1, 5, 2))


def all_latlon_policies(physics, norm, diag, frames):
    std, mean = norm.std.flatten(), norm.mean.flatten()
    gate = AtmosphericRegimeGate(physics, P, std, tau_age=4.0).calibrate(frames[:50])
    spec = SphericalSpectralDiagnosticFilter(physics.grid).calibrate(frames[:50], mean, std)
    sdiag = AtmosphericDiagnostics(physics, P, std, pre_filter=spec).calibrate(frames[:50])
    transport = SphericalTransportFilter(physics, P)
    proj = SphericalProjectionFilter(physics.grid).calibrate(frames[:50], mean, std)
    budget = budget_from_ratio(0.5, N_FULL, 2, N)
    return {
        "full": (FullCache(), None), "full-explicit": (FullCache(materialize_attention=True), None),
        "sliding": (SlidingWindow(), budget), "random": (RandomEviction(), budget), "h2o": (H2O(), budget),
        "streaming": (StreamingLLM(), budget), "attention": (PhysCache(diag, 0.0), budget),
        "physics": (PhysCache(diag, 1.0), budget), "shuffled": (PhysCache(diag, 0.5, shuffle=True), budget),
        "physcache": (PhysCache(diag, 0.5), budget), "gate": (PhysCache(diag, 0.5, regime_gate=gate), budget),
        "spectral": (PhysCache(sdiag, 0.5), budget), "transport": (PhysCache(diag, 0.5, transport=transport), budget),
        "projection": (PhysCache(diag, 0.5, projection=proj), budget),
        "all4": (PhysCache(sdiag, 0.5, regime_gate=gate, transport=transport, projection=proj), budget),
    }


def test_latlon_rollout_never_leaves_the_device(physics, norm, diag, frames, windows):
    """Every policy and filter on the ``meta`` device: any host round trip, any tensor created
    on the wrong device and any read-back of a value raises there."""
    ctx, _ = windows
    meta_model = freeze(make_model()).to("meta")
    for name, (policy, budget) in all_latlon_policies(physics, norm, diag, frames).items():
        res = run_rollout(meta_model, norm, policy, ctx, None, K, budget, noise_sigma=0.01)
        assert res.preds.device.type == "meta" and res.preds.shape == (2, K, 3, H, W), name
        assert res.engine.cache.k.device.type == "meta"
        assert all(v.device.type == "meta" for v in res.engine.meta.values()), name
        assert res.occupancy[-1] == (N_FULL if budget is None else budget)


def test_sandbox_rollout_never_leaves_the_device():
    pde = PDEConfig(T=8, spinup=40)
    data = pde_sim.make_splits(pde, n_train=3, n_val=1, n_test=2, seed=0)
    mean, std = pde_sim.channel_stats(data["train"]["fields"])
    norm = Normalizer(mean, std)
    f, v = data["train"]["fields"], data["train"]["vel"]
    diag = PhysicalDiagnostics(pde, 4, std.flatten()).calibrate(f, v)
    gate = DynamicRegimeSymbolicGate(pde, 4, std.flatten()).calibrate(f, v)
    spec = SpectralDiagnosticFilter(pde.H, pde.W).calibrate(f, mean, std)
    sdiag = PhysicalDiagnostics(pde, 4, std.flatten(), pre_filter=spec).calibrate(f, v)
    proj = PhysicalProjectionFilter(pde.H, pde.W).calibrate(f, mean, std)
    transport = UpstreamTransportSymbolicFilter(pde, 4)
    torch.manual_seed(0)
    model = freeze(BlockCausalForecaster(ModelConfig())).to("meta")
    n = model.N
    budget = budget_from_ratio(0.5, 7 * n, 2, n)
    policies = [(FullCache(), None), (RandomEviction(), budget), (H2O(), budget), (StreamingLLM(), budget),
                (PhysCache(diag, 0.5, shuffle=True), budget), (PhysCache(diag, 1.0), budget),
                (PhysCache(sdiag, 0.5, regime_gate=gate, transport=transport, projection=proj), budget)]
    test = data["test"]
    for policy, b in policies:
        res = run_rollout(model, norm, policy, test["fields"][:, :4], test["vel"][:, :4], 4, b,
                          wind_period=pde.period_frames, noise_sigma=0.02)
        assert res.preds.device.type == "meta" and res.preds.shape[:2] == (2, 4)


def test_device_helpers():
    batch = {"a": torch.ones(2), "b": [torch.zeros(1), (torch.ones(1), "text")], "n": 3}
    moved = to_device(batch, torch.device("cpu"))
    assert moved["n"] == 3 and moved["b"][1][1] == "text" and torch.equal(moved["a"], batch["a"])
    assert to_device(torch.ones(3), torch.device("meta")).device.type == "meta"
    gen = make_generator(torch.device("cpu"), 7)
    assert torch.equal(torch.rand(3, generator=gen), torch.rand(3, generator=torch.Generator().manual_seed(7)))
    assert make_generator(torch.device("meta"), 0) is None                 # device types without generators
    assert memory_snapshot(torch.device("cpu"))["peak_allocated_mb"] is None
    assert NULL_PROFILER.enabled is False
    with NULL_PROFILER.phase("model"):
        pass


# --------------------------------------------------------------------------- #
# 5. DataLoader pipeline and training
# --------------------------------------------------------------------------- #
def test_trajectory_loader_and_replacement_sampler():
    split = {"fields": torch.arange(24.0).view(6, 4), "vel": torch.arange(6.0).view(6, 1), "note": "kept"}
    ds = TrajectoryDataset(split)
    assert len(ds) == 6 and set(ds[2]) == {"fields", "vel"}
    with pytest.raises(ValueError):
        TrajectoryDataset({"a": torch.zeros(3), "b": torch.zeros(4)})
    gen = torch.Generator().manual_seed(0)
    loader = make_loader(ds, batch_sampler=ReplacementBatchSampler(6, 4, gen))
    batches = endless(loader)
    first = next(batches)
    expect = torch.randint(0, 6, (4,), generator=torch.Generator().manual_seed(0))
    assert torch.equal(first["fields"], split["fields"][expect])           # same draws as the in-memory loop
    assert loader.pin_memory is False and loader.num_workers == 0
    moved = split_to_device(split, torch.device("cpu"), batch_size=4)
    assert torch.equal(moved["fields"], split["fields"]) and moved["note"] == "kept"
    cuda_loader = make_loader(ds, batch_size=2, device=torch.device("cuda"))
    assert cuda_loader.pin_memory is True                                   # pinned host memory for CUDA targets
    with pytest.raises(ValueError):
        next(endless(make_loader(TrajectoryDataset({"a": torch.zeros(0, 2)}), batch_size=2)))


@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_worker_processes_reopen_the_memory_map(series, tmp_path):
    cache = E.save_cache(series, str(tmp_path / "cache"))
    mm = E.load_cache(cache)
    assert mm.path == cache and isinstance(mm.data, np.memmap)
    clone = pickle.loads(pickle.dumps(mm))
    assert clone._fields is None and len(pickle.dumps(mm)) < 20_000         # the data is not shipped to workers
    ds = E.TrainWindows(mm, 0, 60, n_frames=10, stride=5)
    loader = make_loader(ds, batch_size=4, shuffle=True, drop_last=True, num_workers=1, device=torch.device("cpu"))
    assert loader.persistent_workers is True and loader.prefetch_factor == 2
    seen = 0
    for _ in range(2):                                                      # two epochs with the same workers
        for batch in loader:
            assert batch["fields"].shape == (4, 10, 3, H, W)
            seen += 1
    assert seen == 2 * (len(ds) // 4)
    assert torch.equal(ds[1]["fields"], series.tensor(5, 15))
    del loader


def test_training_from_a_dataloader_with_mixed_precision(series, physics, norm):
    rt = make_runtime("cpu", "bf16", allow_cpu_amp=True)
    assert rt.amp == "bf16"
    model = rt.prepare_model(make_model(max_T=12))
    assert model.amp_dtype == torch.bfloat16
    before = float(sum(p.detach().abs().sum() for p in model.parameters()))
    tcfg = TrainConfig(tf_steps=3, ro_steps=2, batch=2, L=6, K=3, tf_min_len=4, augment=False, random_t0=True,
                       grad_frames=3, prefix_chunk=2, beta_s=1.0, beta_r=0.05, warmup=2)
    loader = make_loader(E.TrainWindows(series, 0, 50, n_frames=9), batch_size=2, shuffle=True, drop_last=True)
    history = train_backbone(model, norm, physics, loader, tcfg, log=None, log_every=1, runtime=rt)
    assert len(history) == 5 and [h["phase"] for h in history] == ["tf"] * 3 + ["ro"] * 2
    assert all(math.isfinite(h["total"]) for h in history) and "pde" in history[-1] and "spat" in history[-1]
    assert float(sum(p.detach().abs().sum() for p in model.parameters())) != before
    assert not model.training


def test_truncated_gradient_training_matches_full_forward(norm, frames, physics):
    model = make_model(max_T=14)
    z = norm.encode(frames[50:59].unsqueeze(0).repeat(2, 1, 1, 1, 1))
    with torch.no_grad():
        full, cache_full = model.forward_sequence(z, 2, return_kv=True)
        prefix = model.prefill(z[:, :5], 2, chunk=2)
        tail, cache_tail = model.forward_sequence(z[:, 5:], 7, return_kv=True, prefix=prefix)
    assert torch.allclose(tail, full[:, 5:], atol=1e-5) and torch.allclose(cache_tail.k, cache_full.k, atol=1e-5)
    assert prefix.n_tokens == 5 * N and not prefix.k.requires_grad and model.prefill(z[:, :0]) is None
    fields = frames[50:60].unsqueeze(0)
    base = dict(L=6, K=3, input_noise=0.0, augment=False, beta_s=1.0, beta_r=0.05)
    whole, truncated = TrainConfig(**base), TrainConfig(grad_frames=2, prefix_chunk=3, **base)
    a = rollout_losses(model, norm, physics, fields, None, whole, 3)
    b = rollout_losses(model, norm, physics, fields, None, truncated, 3)
    val = lambda t: float(t.detach())                                       # noqa: E731
    assert val(a["data"]) == pytest.approx(val(b["data"]), rel=1e-5)        # same forecasts ...
    assert val(a["pde"]) == pytest.approx(val(b["pde"]), rel=1e-4)
    assert val(b["ctx"]) != pytest.approx(val(a["ctx"]), rel=1e-6)          # ... context loss on the last frames only
    tf_whole = teacher_forced_losses(model, norm, physics, fields, None, whole)
    tf_trunc = teacher_forced_losses(model, norm, physics, fields, None, truncated)
    z10 = norm.encode(fields)
    with torch.no_grad():
        manual = (model.forward_sequence(z10[:, :-1])[:, -2:] - z10[:, -2:]).pow(2).mean()
    assert val(tf_trunc["data"]) == pytest.approx(float(manual), rel=1e-4)
    assert val(tf_whole["data"]) != pytest.approx(val(tf_trunc["data"]), rel=1e-6)
    # gradients reach the parameters through the last frames only: far fewer attention entries carry them
    model.zero_grad()
    b["total"].backward()
    assert all(p.grad is not None for p in model.parameters())


# --------------------------------------------------------------------------- #
# 6. Timing and memory profiler hooks
# --------------------------------------------------------------------------- #
class FakeEvent:
    """Stand-in for ``torch.cuda.Event``: every recorded event advances a clock by one millisecond."""
    clock = 0.0

    def __init__(self):
        self.t = None

    def record(self):
        FakeEvent.clock += 1.0
        self.t = FakeEvent.clock

    def elapsed_time(self, other):
        return other.t - self.t


class FakeMemory:
    """Stand-in for the ``torch.cuda`` memory counters of one device."""

    def __init__(self):
        self.calls, self.allocated, self.peak = [], 100 * 2 ** 20, 100 * 2 ** 20

    def use(self, mib):                                                     # a transient allocation
        self.peak = max(self.peak, self.allocated + mib * 2 ** 20)

    def synchronize(self):
        self.calls.append("synchronize")

    def empty_cache(self):
        self.calls.append("empty_cache")

    def reset_peak_memory_stats(self):
        self.calls.append("reset_peak_memory_stats")
        self.peak = self.allocated

    def memory_allocated(self):
        return self.allocated

    def memory_reserved(self):
        return 2 * self.allocated

    def max_memory_allocated(self):
        return self.peak

    def max_memory_reserved(self):
        return 2 * self.peak


def test_event_timer_backends():
    cpu = EventTimer(torch.device("cpu"))
    a = cpu.stamp()
    b = cpu.stamp()
    assert not cpu.use_events and isinstance(a, float) and cpu.elapsed_ms(a, b) >= 0.0
    cpu.synchronize()                                                       # a no-op without CUDA
    FakeEvent.clock = 0.0
    timer = EventTimer(torch.device("cpu"), event_factory=FakeEvent)
    assert timer.use_events
    e0, e1, e2 = timer.stamp(), timer.stamp(), timer.stamp()
    assert timer.elapsed_ms(e0, e2) == 2.0 and timer.elapsed_ms(e1, e2) == 1.0


def test_profiler_charges_nested_phases_exclusively():
    FakeEvent.clock = 0.0
    prof = RolloutProfiler(torch.device("cpu"), event_factory=FakeEvent)
    prof.begin_step("context")                       # t = 1
    with prof.phase("model"):                        # 2 .. 5
        with prof.phase("attention"):                # 3 .. 4
            pass
    prof.end_step()                                  # 6
    prof.begin_step("rollout")                       # 7
    with prof.phase("topk"):                         # 8 .. 9
        pass
    with prof.phase("gather"):                       # 10 .. 11
        pass
    prof.end_step()                                  # 12
    s = prof.summary()
    assert s["context_step_ms"] == [5.0] and s["rollout_step_ms"] == [5.0] and s["total_ms"] == 10.0
    ctx, roll = s["phases_ms"]["context"], s["phases_ms"]["rollout"]
    assert ctx["model"] == 2.0 and ctx["attention"] == 1.0 and ctx["other"] == 2.0     # 3 ms minus the nested 1 ms
    assert roll["topk"] == 1.0 and roll["gather"] == 1.0 and roll["other"] == 3.0
    assert sum(ctx.values()) == s["context_ms"] and sum(roll.values()) == s["rollout_ms"]
    prof.reset()
    assert prof.summary()["total_ms"] == 0.0


def test_profiler_in_a_real_rollout(model, norm, diag, windows):
    ctx, _ = windows
    budget = budget_from_ratio(0.5, N_FULL, 2, N)
    prof = RolloutProfiler(model.device)
    run_rollout(model, norm, PhysCache(diag, 0.5), ctx, None, K, budget, profiler=prof)
    s = prof.summary()
    assert len(s["context_step_ms"]) == L and len(s["rollout_step_ms"]) == K - 1
    roll = s["phases_ms"]["rollout"]
    assert set(roll) == {"model", "diagnostics", "attention", "topk", "gather", "filters", "other"}
    assert roll["model"] > 0 and roll["diagnostics"] > 0 and roll["attention"] > 0 and roll["topk"] > 0
    assert sum(roll.values()) == pytest.approx(s["rollout_ms"], rel=1e-6)
    prof = RolloutProfiler(model.device)
    run_rollout(model, norm, FullCache(), ctx, None, K, None, profiler=prof)
    quiet = prof.summary()["phases_ms"]["rollout"]
    assert quiet["attention"] == 0.0 and quiet["topk"] == 0.0 and quiet["gather"] == 0.0   # nothing to manage


def test_memory_tracker_resets_peaks_between_context_and_rollout(model, norm, diag, windows):
    ctx, _ = windows
    cpu = torch.device("cpu")
    assert MemoryTracker(cpu).report()["baseline_allocated_mb"] is None     # no counters on the CPU
    mem = FakeMemory()
    tracker = MemoryTracker(cpu, split_phases=True, backend=mem)
    tracker.start()
    mem.use(300)                                                            # context prefill peaks at 400 MiB
    tracker.boundary()
    mem.use(50)                                                             # the rollout peaks at 150 MiB
    tracker.stop()
    rep = tracker.report()
    assert rep["baseline_allocated_mb"] == 100.0 and rep["context_peak_allocated_mb"] == 400.0
    assert rep["rollout_peak_allocated_mb"] == 150.0 and rep["rollout_peak_reserved_mb"] == 300.0
    assert mem.calls.count("empty_cache") == 2 and mem.calls.count("reset_peak_memory_stats") == 2
    i = mem.calls.index("empty_cache")
    assert mem.calls[i - 1] == "synchronize" and mem.calls[i + 1] == "reset_peak_memory_stats"

    mem = FakeMemory()
    overall = MemoryTracker(cpu, split_phases=False, backend=mem)
    overall.start()
    mem.use(300)
    overall.boundary()                                                      # no reset: one uninterrupted measurement
    mem.use(50)
    overall.stop()
    assert overall.report()["overall_peak_allocated_mb"] == 400.0 and mem.calls.count("empty_cache") == 1

    # inside a rollout the boundary falls after the L context blocks and before the first autoregressive step
    prof = RolloutProfiler(cpu)
    seen = {}

    class Probe(MemoryTracker):
        def start(self):
            seen["start"] = len(prof._steps)
            super().start()

        def boundary(self):
            seen["boundary"] = len(prof._steps)
            super().boundary()

        def stop(self):
            seen["stop"] = len(prof._steps)
            super().stop()

    run_rollout(model, norm, FullCache(), ctx, None, K, None, profiler=prof, memory=Probe(cpu, True, FakeMemory()))
    assert seen == {"start": 0, "boundary": L, "stop": L + K - 1}


def test_profile_policy_reports_memory_and_latency(model, norm, diag, windows):
    ctx, _ = windows
    budget = budget_from_ratio(0.25, N_FULL, 2, N)
    full = ev.profile_policy(model, norm, FullCache(), ctx, None, K, None, warmup=1, repeats=2)
    comp = ev.profile_policy(model, norm, PhysCache(diag, 0.5), ctx, None, K, budget, warmup=0, repeats=2)
    per_token = 2 * 2 * 4 * 8 * 4                                           # K and V, layers, heads, dims, bytes
    assert full["memory"]["kv_bytes_peak"] == 2 * N_FULL * per_token        # exact tensor bytes for the batch of 2
    assert comp["memory"]["kv_bytes_peak"] == 2 * budget * per_token
    assert comp["memory"]["kv_allocated_bytes"] == 2 * (budget + N) * per_token
    assert comp["memory"]["tokens_final"] == budget and comp["memory"]["tokens_max_transient"] == budget + N
    assert full["memory"]["model_bytes"] == sum(p.numel() * 4 for p in model.parameters())
    assert comp["memory"]["meta_bytes"] > 0 and comp["memory"]["kv_dtype"] == "float32"
    assert full["memory"]["overall_peak_allocated_mb"] is None              # CPU: no accelerator counters
    lat = comp["latency"]
    assert lat["step_ms"]["n"] == 2 * (K - 1) and lat["prefill_ms"]["n"] == 2
    assert lat["e2e_ms"]["mean"] == pytest.approx(lat["prefill_ms"]["mean"] + lat["ar_ms"]["mean"], rel=1e-6)
    assert lat["wall_e2e_ms"]["mean"] >= 0.9 * lat["e2e_ms"]["mean"]
    assert set(lat["phases_ms_per_step"]["rollout"]) >= {"model", "diagnostics", "attention", "topk", "gather"}
    assert lat["cache_overhead_ms_per_step"]["rollout"] > 0
    assert full["latency"]["cache_overhead_ms_per_step"]["rollout"] < lat["cache_overhead_ms_per_step"]["rollout"]
    th = comp["throughput"]
    assert th["fields_per_s"] == pytest.approx(1e3 * 2 * K / lat["e2e_ms"]["mean"])          # Eq. 70, batch of 2
    assert th["tokens_per_s"] == pytest.approx(th["fields_per_s"] * N)
    rel = ev.relative_efficiency(comp, full)
    assert rel["eta_mem_pct"] == pytest.approx(100.0 * (1.0 - budget / N_FULL))               # Eq. 68
    assert rel["speedup_e2e"] == pytest.approx(full["latency"]["e2e_ms"]["mean"] / lat["e2e_ms"]["mean"])   # Eq. 69
    assert rel["peak_allocated_reduction_pct"] is None
    assert ev.relative_efficiency(full, full)["speedup_e2e"] == pytest.approx(1.0)
    # with accelerator counters (here: a fake back-end) both the overall and the rollout-phase peaks are reported
    mem = FakeMemory()
    prof = ev.profile_policy(model, norm, FullCache(), ctx, None, K, None, warmup=0, repeats=1, memory_backend=mem)
    assert prof["memory"]["overall_peak_allocated_mb"] == 100.0 and prof["memory"]["rollout_peak_allocated_mb"] == 100.0
    assert mem.calls.count("reset_peak_memory_stats") == 3                  # start, start, boundary
    explicit = ev.profile_policy(model, norm, FullCache(materialize_attention=True), ctx, None, K, None,
                                 warmup=0, repeats=1, track_memory=False)
    assert explicit["needs_attention"] and explicit["latency"]["phases_ms_per_step"]["rollout"]["attention"] > 0
    assert "overall_peak_allocated_mb" not in explicit["memory"]


def test_sandbox_latency_measurement_uses_the_profiler():
    pde = PDEConfig(T=8, spinup=40)
    data = pde_sim.make_splits(pde, n_train=2, n_val=1, n_test=1, seed=0)
    mean, std = pde_sim.channel_stats(data["train"]["fields"])
    torch.manual_seed(0)
    model = freeze(BlockCausalForecaster(ModelConfig()))
    threads = torch.get_num_threads()
    lat = ev.measure_latencies(model, Normalizer(mean, std), {"full": (FullCache(), None)}, data["test"], pde, 4, 4,
                               repeats=2, warmup=1)["full"]
    assert torch.get_num_threads() == threads
    assert lat["rollout_ms"] > lat["context_ms"] > 0 and lat["step_ms"] > 0
    assert lat["throughput_fields_per_s"] == pytest.approx(1e3 * 4 / lat["rollout_ms"])


# --------------------------------------------------------------------------- #
# 7. CUDA-only checks (skipped on machines without a GPU)
# --------------------------------------------------------------------------- #
@needs_cuda
def test_cuda_runtime_enables_tf32_and_bf16():
    rt = make_runtime("cuda", "bf16")
    assert rt.is_cuda and rt.tf32 and torch.backends.cuda.matmul.allow_tf32 and torch.backends.cudnn.allow_tf32
    assert rt.amp in ("bf16", "fp16") and rt.amp_dtype in (torch.bfloat16, torch.float16)
    assert make_runtime("cuda", "fp16").grad_scaler().is_enabled()
    assert rt.grad_scaler().is_enabled() == (rt.amp == "fp16")              # bf16 needs no loss scaling
    assert not make_runtime("cuda", "fp32").grad_scaler().is_enabled()
    info = rt.describe()
    assert "gpu" in info and "compute_capability" in info and info["vram_gb"] > 0
    make_runtime("cuda", "fp32", tf32=False)
    assert not torch.backends.cuda.matmul.allow_tf32
    make_runtime("cuda", "bf16")


@needs_cuda
def test_cuda_rollout_and_profile(physics, norm, diag, frames, windows):
    ctx, truth = windows
    rt = make_runtime("cuda", "bf16")
    model = freeze(rt.prepare_model(make_model()))
    for name, (policy, budget) in all_latlon_policies(physics, norm, diag, frames).items():
        res = run_rollout(model, norm, policy, ctx, None, K, budget)
        assert res.preds.is_cuda and res.preds.dtype == torch.float32 and bool(torch.isfinite(res.preds).all()), name
        assert res.engine.cache.k.dtype == rt.amp_dtype
    met = ev.latlon_rollout_metrics(res.preds, truth.cuda(), ctx[:, -1].cuda(), physics, norm)
    assert met["mse_h"].is_cuda
    budget = budget_from_ratio(0.25, N_FULL, 2, N)
    full = ev.profile_policy(model, norm, FullCache(), ctx, None, K, None, warmup=1, repeats=2)
    comp = ev.profile_policy(model, norm, PhysCache(diag, 0.5), ctx, None, K, budget, warmup=1, repeats=2)
    for prof in (full, comp):
        m = prof["memory"]
        assert m["overall_peak_allocated_mb"] >= m["baseline_allocated_mb"] > 0
        assert m["overall_peak_reserved_mb"] >= m["overall_peak_allocated_mb"]
        assert m["rollout_peak_allocated_mb"] <= 1.05 * m["overall_peak_allocated_mb"] + 1.0
        assert m["overall_peak_allocated_mb"] * 2 ** 20 >= m["kv_bytes_peak"]
        assert prof["latency"]["e2e_ms"]["mean"] > 0
    assert ev.relative_efficiency(comp, full)["eta_mem_pct"] == pytest.approx(100.0 * (1.0 - budget / N_FULL))


@needs_cuda
def test_cuda_training_with_grad_scaler(series, physics, norm):
    for amp in ("fp16", "bf16", "fp32"):
        rt = make_runtime("cuda", amp)
        model = rt.prepare_model(make_model(max_T=12))
        tcfg = TrainConfig(tf_steps=2, ro_steps=2, batch=2, L=6, K=3, tf_min_len=4, augment=False, random_t0=True,
                           grad_frames=3, warmup=1)
        loader = make_loader(E.TrainWindows(series, 0, 50, n_frames=9), batch_size=2, shuffle=True, drop_last=True,
                             device=rt.device)
        history = train_backbone(model, norm, physics, loader, tcfg, log=None, log_every=1, runtime=rt)
        assert all(math.isfinite(h["total"]) for h in history) and "peak_mem_mb" in history[-1]
        assert next(model.parameters()).is_cuda


# --------------------------------------------------------------------------- #
# 8. ERA5 data pipeline
# --------------------------------------------------------------------------- #
def test_synthetic_series_layout(series):
    assert (series.T, series.C, series.H, series.W) == (80, 3, H, W)
    assert series.variables == list(E.SURFACE_VARIABLES) and series.frame_hours == 24 and series.dt_seconds == 86400.0
    assert series.lat[0] < series.lat[-1] and np.all(np.diff(series.times).astype(int) == 24)
    x = series.frames(0, 80)
    assert 200 < x[:, 0].mean() < 320 and np.abs(x[:, 1:]).max() < 120       # kelvin and m / s
    assert x[:, 0].std(axis=0).min() > 0.1                                   # the dynamics are active everywhere
    six = E.synthetic_series(n_frames=12, H=8, W=16, frame_hours=6)
    assert six.frame_hours == 6 and str(six.times[4]) == "2017-01-02T00"
    assert E.equiangular_grid(121, 240)[0][[0, -1]].tolist() == [-90.0, 90.0]
    assert E.equiangular_grid(32, 64)[0][0] == pytest.approx(-87.1875)
    assert E.parse_resolution("121x240") == (121, 240) and E.cache_name((32, 64), "daily") == "era5_32x64_daily"
    with pytest.raises(ValueError):
        E.parse_resolution("32by64")


def test_chronological_splits():
    times = np.arange("1979-01-01", "1985-01-01", dtype="datetime64[D]").astype("datetime64[h]")
    lat, lon = E.equiangular_grid(4, 8)
    s = E.from_arrays(np.zeros((len(times), 3, 4, 8), dtype=np.float32), lat, lon, times)
    sp = s.splits({"train": (1979, 1981), "val": (1982, 1982), "test": (1983, 1984)})
    assert sp["train"] == (0, 365 + 366 + 365) and sp["val"][0] == sp["train"][1] and sp["test"][1] == len(times)
    assert str(s.times[sp["val"][0]]) == "1982-01-01T00" and str(s.times[sp["test"][0] - 1]) == "1982-12-31T00"
    assert E.DEFAULT_SPLITS == {"train": (1979, 2017), "val": (2018, 2019), "test": (2020, 2023)}
    with pytest.raises(ValueError):
        s.splits({"train": (1979, 1981), "val": (1990, 1991)})               # empty split
    with pytest.raises(ValueError):
        s.splits({"train": (1979, 1982), "val": (1982, 1983)})               # overlapping splits
    flipped = E.from_arrays(np.arange(2 * 3 * 4 * 8, dtype=np.float32).reshape(2, 3, 4, 8), lat[::-1], lon)
    assert flipped.lat[0] < flipped.lat[-1] and flipped.data[0, 0, 0, 0] == 24.0   # stored south to north


def test_calendar_bins_and_climatology():
    stamps = np.array(["1979-03-01", "1980-03-01", "1980-02-29", "1980-12-31", "1981-01-01"], dtype="datetime64[h]")
    assert E.calendar_bins(stamps, 24).tolist() == [60, 60, 59, 365, 0]      # same bin in leap and ordinary years
    six = np.array(["1979-01-01T00", "1979-01-01T18", "1979-01-02T06"], dtype="datetime64[h]")
    assert E.calendar_bins(six, 6).tolist() == [0, 3, 5]
    times = np.arange("1979-01-01", "1981-01-01", dtype="datetime64[D]").astype("datetime64[h]")
    lat, lon = E.equiangular_grid(4, 8)
    doy = E.calendar_bins(times, 24)
    signal = np.cos(2 * np.pi * doy / 366.0)                                 # a pure annual cycle
    s = E.from_arrays((signal[:, None, None, None] * np.ones((1, 3, 4, 8))).astype(np.float32), lat, lon, times)
    clim = E.climatology(s, 0, len(times), window_days=3)
    assert clim.shape == (366, 3, 4, 8) and np.isfinite(clim).all()
    assert np.abs(clim[:, 0, 0, 0] - np.cos(2 * np.pi * np.arange(366) / 366.0)).max() < 0.01
    short = E.climatology(s, 0, 30, window_days=2)                           # days without data: overall mean
    assert np.allclose(short[200], s.frames(0, 30).mean(axis=0), atol=1e-6)


def test_statistics_use_the_training_period_only(series, physics, norm):
    stats = E.channel_statistics(series, 0, 50)
    x = series.tensor(0, 50)
    grid = series.grid()
    assert torch.allclose(stats["mean"], grid.area_mean(x).mean(dim=0), atol=1e-3)
    var = grid.area_mean((x - stats["mean"].view(1, 3, 1, 1)) ** 2).mean(dim=0)
    assert torch.allclose(stats["std"], var.sqrt(), rtol=1e-3)
    assert torch.allclose(stats["min"], x.amin(dim=(0, 2, 3))) and torch.allclose(stats["max"], x.amax(dim=(0, 2, 3)))
    data = np.array(series.frames(0, series.T))
    data[50:] = 1.0e6                                                        # garbage after the training period
    spoiled = E.from_arrays(data, series.lat, series.lon, series.times)
    again = E.channel_statistics(spoiled, 0, 50)
    assert all(torch.equal(stats[k], again[k]) for k in ("mean", "std", "min", "max")) and again["n_frames"] == 50
    assert np.array_equal(E.climatology(series, 0, 50), E.climatology(spoiled, 0, 50))
    d1 = AtmosphericDiagnostics(physics, P, norm.std.flatten()).calibrate(series.frames(0, 50))
    d2 = AtmosphericDiagnostics(physics, P, norm.std.flatten()).calibrate(spoiled.frames(0, 50))
    assert d1.q05 == d2.q05 and d1.q95 == d2.q95
    with pytest.raises(ValueError):
        E.channel_statistics(series, 10, 10)


def test_forecast_windows_stay_inside_their_split(series):
    clim = E.climatology(series, 0, 50)
    ds = E.ForecastWindows(series, 50, 80, L=L, K=K, stride=3, clim=clim)
    assert ds.starts[0] == 50 and ds.starts[-1] + L + K <= 80 and len(ds) == 7
    item = ds[2]
    s = item["start"]
    assert s == 56 and item["ctx"].shape == (L, 3, H, W) and item["target"].shape == (K, 3, H, W)
    assert torch.equal(item["ctx"], series.tensor(s, s + L)) and torch.equal(item["target"], series.tensor(s + L, s + L + K))
    bins = E.calendar_bins(series.times[s + L:s + L + K], 24)
    assert np.array_equal(item["clim"].numpy(), clim[bins])                 # climatology of the target dates
    capped = E.ForecastWindows(series, 50, 80, L=L, K=K, stride=1, max_windows=4)
    assert len(capped) == 4 and capped.starts[0] == 50 and capped.starts[-1] == 70
    with pytest.raises(ValueError):
        E.ForecastWindows(series, 50, 55, L=L, K=K)
    train = E.TrainWindows(series, 0, 50, n_frames=10, stride=4)
    assert train.starts[-1] + 10 <= 50 and train[0]["fields"].shape == (10, 3, H, W)
    batch = next(iter(make_loader(ds, batch_size=4)))
    assert batch["ctx"].shape == (4, L, 3, H, W) and batch["start"].tolist() == [50, 53, 56, 59]


def test_latitude_crop_for_the_121_row_grid():
    s = E.synthetic_series(n_frames=4, H=121, W=240, seed=1, noise=0.0)
    assert s.grid().pole_first and s.grid().pole_last
    c = s.crop_lat("drop-south")
    assert (c.H, c.W) == (120, 240) and c.lat[0] == pytest.approx(-88.5) and c.lat[-1] == 90.0
    assert not c.grid().pole_first and c.grid().pole_last
    assert np.array_equal(c.frames(0, 2), s.frames(0, 2)[:, :, 1:])
    assert s.crop_lat("drop-north").lat[-1] == pytest.approx(88.5) and s.crop_lat("none").H == 121
    assert c.crop_lat("none").H == 121                                      # a crop is a view, the data keeps all rows
    with pytest.raises(ValueError):
        s.crop_lat("drop-equator")
    assert E.vector_channels(["2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind",
                              "temperature@850", "u_component_of_wind@500"]) == (1, 2, 4)


def test_cache_round_trip_and_numpy_sources(series, tmp_path):
    cache = E.save_cache(series, str(tmp_path / "cache"))
    assert E.is_cache_dir(cache) and not E.is_cache_dir(str(tmp_path))
    loaded = E.load_cache(cache, in_memory=True)
    assert np.array_equal(loaded.data, series.data) and np.array_equal(loaded.times, series.times)
    assert loaded.variables == series.variables and np.allclose(loaded.lat, series.lat)
    npz = str(tmp_path / "fields.npz")
    np.savez(npz, fields=series.data[:, :, ::-1], lat=series.lat[::-1], lon=series.lon,
             time=series.times.astype("datetime64[h]").astype(str), variables=np.array(series.variables))
    from_npz = E.resolve_series(npz)
    assert np.array_equal(from_npz.data, series.data) and str(from_npz.times[0]) == str(series.times[0])
    npy = str(tmp_path / "fields.npy")
    np.save(npy, series.data)
    assert E.resolve_series(npy).H == H
    assert E.resolve_series(cache).T == series.T
    with pytest.raises(FileNotFoundError, match="prepare_era5.py"):
        E.resolve_series(None, (32, 64), "daily", data_root=str(tmp_path / "nothing"))
    with pytest.raises(FileNotFoundError):
        E.load_cache(str(tmp_path / "nothing"))


def weatherbench_like_dataset(n_days: int = 20, h: int = 8, w: int = 16):
    """A miniature of the WeatherBench 2 layout: 6-hourly, dims (time, longitude, latitude), north to south."""
    xr = pytest.importorskip("xarray")
    lat, lon = E.equiangular_grid(h, w)
    times = np.datetime64("1979-12-25T00", "h") + np.arange(4 * n_days) * np.timedelta64(6, "h")
    base = E.synthetic_series(len(times), h, w, frame_hours=6, start="1979-12-25", seed=3).data
    ds = xr.Dataset(
        {name: (("time", "longitude", "latitude"), np.ascontiguousarray(base[:, c, ::-1].transpose(0, 2, 1)))
         for c, name in enumerate(E.SURFACE_VARIABLES)},
        coords={"time": times.astype("datetime64[ns]"), "longitude": lon, "latitude": lat[::-1].copy(),
                "level": [500.0, 850.0]})
    t850 = np.ascontiguousarray(base[:, 0, ::-1].transpose(0, 2, 1)) - 8.0
    ds["temperature"] = (("time", "level", "longitude", "latitude"), np.stack([t850 - 20.0, t850], axis=1))
    return ds, base


def test_build_cache_from_a_weatherbench_like_zarr_store(tmp_path):
    pytest.importorskip("zarr")
    ds, base = weatherbench_like_dataset()
    store = str(tmp_path / "wb2_like.zarr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds.to_zarr(store, mode="w")
    out = E.build_cache(store, str(tmp_path / "daily"), list(E.SURFACE_VARIABLES) + ["temperature@850", "geopotential@500"],
                        years=(1979, 1980), frequency="daily", expect_shape=(8, 16), log=None)
    s = E.load_cache(out)
    assert s.variables == list(E.SURFACE_VARIABLES) + ["temperature@850"]     # the missing optional variable is skipped
    assert s.T == 20 and s.frame_hours == 24 and str(s.times[0]) == "1979-12-25T00" and s.lat[0] < s.lat[-1]
    daily = base.reshape(20, 4, 3, 8, 16).mean(axis=1)                        # mean of 00, 06, 12, 18 UTC
    assert np.allclose(s.data[:, :3], daily, atol=1e-4) and np.allclose(s.data[:, 3], daily[:, 0] - 8.0, atol=1e-3)
    meta = json.load(open(os.path.join(out, "meta.json")))
    assert meta["aggregation"] == "mean" and meta["source_step_hours"] == 6 and meta["latitude_order"] == "south_to_north"
    assert s.splits({"train": (1979, 1979), "test": (1980, 1980)}) == {"train": (0, 7), "test": (7, 20)}
    six = E.load_cache(E.build_cache(store, str(tmp_path / "six"), years=(1979, 1980), frequency="6h", log=None))
    assert six.T == 80 and six.frame_hours == 6 and np.allclose(six.data, base, atol=1e-5)
    part = E.load_cache(E.build_cache(store, str(tmp_path / "y1980"), years=(1980, 1980), log=None))
    assert part.T == 13 and str(part.times[0]) == "1980-01-01T00"
    with pytest.raises(ValueError, match="does not regrid"):
        E.build_cache(store, str(tmp_path / "bad"), years=(1979, 1980), expect_shape=(32, 64), log=None)
    with pytest.raises(ValueError, match="no data"):
        E.build_cache(store, str(tmp_path / "bad2"), years=(1990, 1991), log=None)
    with pytest.raises(KeyError):
        E.build_cache(store, str(tmp_path / "bad3"), ["2m_temperature", "total_precipitation", "10m_v_component_of_wind"],
                      years=(1979, 1980), log=None)
    # resolve_series builds the cache once and re-uses it afterwards
    root = str(tmp_path / "root")
    first = E.resolve_series(store, (8, 16), "daily", years=(1979, 1980), data_root=root, log=None)
    again = E.resolve_series(None, (8, 16), "daily", data_root=root, log=None)
    assert first.path == again.path and again.T == 20


def test_build_cache_from_netcdf_with_short_names(tmp_path):
    ds, base = weatherbench_like_dataset(n_days=6)
    short = ds[list(E.SURFACE_VARIABLES)].rename({"2m_temperature": "t2m", "10m_u_component_of_wind": "u10",
                                                 "10m_v_component_of_wind": "v10", "time": "valid_time",
                                                 "latitude": "lat", "longitude": "lon"})
    path = str(tmp_path / "era5_cds_like.nc")
    try:
        short.to_netcdf(path)
    except Exception as err:                                                 # no NetCDF back-end installed
        pytest.skip(f"cannot write NetCDF here: {err}")
    s = E.load_cache(E.build_cache(path, str(tmp_path / "nc"), years=(1979, 1979), frequency="daily", log=None))
    assert s.T == 6 and np.allclose(s.data, base.reshape(6, 4, 3, 8, 16).mean(axis=1), atol=1e-4)


def test_prepare_script_converts_a_local_source(tmp_path, capsys):
    pytest.importorskip("zarr")
    import prepare_era5
    ds, _ = weatherbench_like_dataset(n_days=8)
    store = str(tmp_path / "src.zarr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds.to_zarr(store, mode="w")
    out = prepare_era5.main(["--resolution", "8x16", "--source", store, "--data-root", str(tmp_path / "data"),
                             "--years", "1979", "1980"])
    assert out.endswith("era5_8x16_daily") and E.is_cache_dir(out)
    assert "run_era5_experiments.py" in capsys.readouterr().out
    assert prepare_era5.main(["--list"]) == ""
    listing = capsys.readouterr().out
    assert "64x32_equiangular_conservative.zarr" in listing and "240x121_equiangular_with_poles_conservative.zarr" in listing


# --------------------------------------------------------------------------- #
# 9. Symbolic filters on the sphere
# --------------------------------------------------------------------------- #
def test_double_fourier_sphere_extension():
    g = grid_of(32, 64)
    phi, lam = harmonics(g)
    scalar = (torch.cos(phi) * torch.cos(lam) + torch.sin(phi)).float()
    u = (torch.cos(phi) * (1 + 0 * lam)).float()                           # a zonal jet: a vector component
    x = torch.stack([scalar, u, 0 * u])
    ext = sphere_extend(x, g, torch.tensor([1.0, -1.0, -1.0]))
    assert ext.shape == (3, 64, 64) and sphere_rows(g) == 64
    # crossing the north pole: row H - 1 continues in row H on the opposite meridian
    assert float((ext[0, 32] - torch.roll(ext[0, 31], 32, dims=-1)).abs().max()) < 1e-6
    assert float((ext[0, 32] - ext[0, 31]).abs().max()) < 0.12             # the scalar is continuous over the pole
    assert torch.allclose(ext[1, 32], -ext[1, 31], atol=1e-6)              # the wind component flips its sign
    gp = grid_of(121, 240)
    assert sphere_rows(gp) == 240 and sphere_extend(torch.zeros(1, 121, 240), gp).shape == (1, 240, 240)
    with pytest.raises(ValueError):
        sphere_extend(torch.zeros(1, 8, 15), LatLonGrid(np.linspace(-70, 70, 8), np.arange(15) * 24.0))


def test_spherical_lowpass_is_latitude_aware(series, frames, norm):
    g = series.grid()
    std, mean = norm.std.flatten(), norm.mean.flatten()
    lp = SphericalLowPass(g, order=4).calibrate(frames[:50], mean, std, energy=0.99)
    z = (frames[:50] - mean.view(-1, 1, 1)) / std.view(-1, 1, 1)
    assert lp.retained(z) >= 0.99 and lp.set_cutoff(0.8 * lp.k_c, 3).retained(z) < 0.99   # the smallest such cutoff
    lp.set_cutoff(4.0, 3)
    const = torch.ones(1, 3, H, W) * torch.tensor([2.0, 0.0, 0.0]).view(1, 3, 1, 1)
    assert torch.allclose(lp(const), const, atol=1e-5)                      # a constant scalar passes
    x = frames[50:54]
    y = lp(x)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert torch.allclose(g.area_mean(y), g.area_mean(x), rtol=1e-5, atol=1e-4)           # global means preserved
    torch.manual_seed(0)
    noise = torch.randn(64, 3, H, W)
    passed = lp(noise).var(dim=(0, 1, 3)) / noise.var(dim=(0, 1, 3))        # per latitude row
    assert float(passed[0]) < 0.5 * float(passed[H // 2]) and float(passed[-1]) < 0.5 * float(passed[H // 2])
    amplified = g.ddx(noise)[..., 0, :].pow(2).mean().sqrt()                # 1 / cos(lat) at the polar row
    assert float(g.ddx(lp(noise))[..., 0, :].pow(2).mean().sqrt()) < 0.1 * float(amplified)
    with pytest.raises(RuntimeError):
        SphericalLowPass(g, 4)(x)


def test_spherical_spectral_and_projection_filters(series, frames, norm, physics):
    g = series.grid()
    std, mean = norm.std.flatten(), norm.mean.flatten()
    spec = SphericalSpectralDiagnosticFilter(g, energy=0.99).calibrate(frames[:50], mean, std)
    assert spec.k_c > 0 and spec(frames[:2]).shape == (2, 3, H, W)
    with pytest.raises(RuntimeError):
        SphericalSpectralDiagnosticFilter(g)(frames[:2])
    plain = AtmosphericDiagnostics(physics, P, std).calibrate(frames[:50])
    filtered = AtmosphericDiagnostics(physics, P, std, pre_filter=spec).calibrate(frames[:50])
    torch.manual_seed(0)
    noisy = frames[50:54] + 0.3 * torch.randn(4, 3, H, W) * norm.std

    def inflation(d):                                                       # spurious spatial activity caused by noise
        return float(d.raw(noisy[1:], noisy[:-1])["spat"].mean() / d.raw(frames[51:54], frames[50:53])["spat"].mean())

    assert inflation(filtered) < inflation(plain)
    stats = E.channel_statistics(series, 0, 50)
    proj = SphericalProjectionFilter(g, energy=0.999).calibrate(frames[:50], mean, std, bounds=(stats["min"], stats["max"]))
    assert proj.k_c >= spec.k_c                                             # keeps more of the spectrum than the pre-filter
    wild = frames[50:52] + 80.0 * torch.randn(2, 3, H, W)
    out = proj(wild)
    assert bool((out <= proj.hi + 1e-3).all()) and bool((out >= proj.lo - 1e-3).all())
    assert float((proj(frames[50:52]) - frames[50:52]).abs().mean()) < 0.1 * float(norm.std.mean())   # nearly idempotent on data
    own = SphericalProjectionFilter(g).calibrate(frames[:50], mean, std)    # bounds from the sample itself
    assert torch.allclose(own.lo.flatten() + 0.02 * (stats["max"] - stats["min"]), stats["min"], atol=1e-3)


def test_spherical_transport_follows_the_wind(physics):
    g = physics.grid
    tr = SphericalTransportFilter(physics, P)
    n = N
    pos = tr.initial_positions(1, n, torch.device("cpu"), torch.float32)
    assert pos.shape == (1, n, 2) and float(pos[..., 0].min()) >= 0 and float(pos[..., 1].abs().max()) < math.pi / 2
    phi, lam = harmonics(g)
    step = 0.05                                                             # radians of longitude per frame
    omega = step / physics.cfg.dt_seconds
    u = (omega * g.radius * torch.cos(phi)).float().expand(H, W)            # solid-body rotation
    x = torch.stack([280 + 0 * u, u, 0 * u]).unsqueeze(0)
    ctx = type("Ctx", (), {"x_prev": x, "x_cur": x, "n_tokens": n, "t": 3})()
    both = torch.cat([pos, pos], dim=1)                                     # one stored block + the entering block
    moved = tr.advance(both, ctx)
    assert torch.allclose(moved[:, n:], pos)                                # entering tokens stay at their patch centres
    dlon = (moved[:, :n, 0] - pos[..., 0] + math.pi) % (2 * math.pi) - math.pi
    assert torch.allclose(dlon, torch.full_like(dlon, step), atol=2e-3)     # every token rotates by the same angle
    assert torch.allclose(moved[:, :n, 1], pos[..., 1], atol=1e-6)
    assert torch.equal(tr.advance(pos, ctx), pos)                           # nothing stored yet
    poleward = torch.stack([280 + 0 * u, 0 * u, 400.0 + 0 * u]).unsqueeze(0)
    ctx2 = type("Ctx", (), {"x_prev": poleward, "x_cur": poleward, "n_tokens": n, "t": 3})()
    far = tr.advance(both, ctx2)
    assert float(far[:, :n, 1].max()) <= math.radians(g.lat_deg.max()) + 1e-6          # clamped at the last row
    act = torch.zeros(1, n)
    act[0, 5] = 1.0
    reach = tr.reachability(pos, torch.zeros(1, n), act)
    assert reach.shape == (1, n) and int(reach.argmax()) == 5 and 0.0 <= float(reach.min()) and float(reach.max()) <= 1.0
    wide = tr.reachability(pos, torch.full((1, n), 60.0), act)              # older tokens: larger diffusive radius,
    far = 3 * (W // P) + 1                                                  # so activity far away comes within reach
    assert float(wide[0, far]) > float(reach[0, far]) and float(wide[0, 5]) < float(reach[0, 5])
    chunked = SphericalTransportFilter(physics, P, chunk=7).reachability(pos, torch.zeros(1, n), act)
    assert torch.allclose(chunked, reach, atol=1e-6)


def test_atmospheric_regime_gate(physics, norm, frames):
    std = norm.std.flatten()
    gate = AtmosphericRegimeGate(physics, P, std, tau_age=4.0).calibrate(frames[:50])
    assert gate.pe_ref > 0 and gate.da_ref > 0
    spread = AtmosphericRegimeGate(physics, P, std).calibrate(frames[1:50:7], frames[0:49:7])   # (field, previous field) pairs
    assert spread.pe_ref == pytest.approx(gate.pe_ref, rel=0.5)
    ctx = type("Ctx", (), {"x_cur": frames[51:53], "x_prev": frames[50:52], "n_tokens": N, "vel": None})()
    w = gate.token_weights((1 / 3, 1 / 3, 1 / 3), ctx)
    assert w.shape == (2, N, 3) and torch.allclose(w.sum(-1), torch.ones(2, N), atol=1e-5) and float(w.min()) >= 0
    assert float(w.std(dim=1).max()) > 0                                    # the weights differ between regimes
    first = type("Ctx", (), {"x_cur": frames[51:53], "x_prev": None, "n_tokens": N, "vel": None})()
    assert gate.token_weights((1 / 3, 1 / 3, 1 / 3), first).shape == (2, N, 3)
    lam = gate.lam(torch.tensor([0.0, 4.0, 400.0]), 0.5)
    assert lam[0] == pytest.approx(0.25) and lam[2] == pytest.approx(0.75, abs=1e-4) and lam[0] < lam[1] < lam[2]
    with pytest.raises(RuntimeError):
        AtmosphericRegimeGate(physics, P, std).token_weights((1 / 3, 1 / 3, 1 / 3), ctx)


def test_latlon_policies_respect_budget_and_full_ratio(physics, norm, diag, frames, model, windows):
    ctx, truth = windows
    full = run_rollout(model, norm, FullCache(), ctx, None, K)
    for name, (policy, budget) in all_latlon_policies(physics, norm, diag, frames).items():
        res = run_rollout(model, norm, policy, ctx, None, K, budget)
        assert bool(torch.isfinite(res.preds).all()), name
        if budget is not None:
            assert max(res.occupancy) <= budget and max(res.candidates) <= budget + N, name
            newest = res.engine.meta["time"].max()
            kept_recent = (res.engine.meta["time"] >= newest - 1).sum(dim=1)
            assert bool((kept_recent == 2 * N).all()), name                 # the w = 2 newest blocks are protected
        if name in ("projection", "all4"):
            continue
        # r = 1: nothing is evicted, so every policy reproduces the full cache - bit for bit when it runs on the
        # same fused attention kernel, to rounding when it needs the explicit attention matrix
        same = run_rollout(model, norm, policy, ctx, None, K, N_FULL)
        if policy.needs_attention:
            assert torch.allclose(same.preds, full.preds, rtol=1e-4, atol=1e-3), name
        else:
            assert torch.equal(same.preds, full.preds), name


# --------------------------------------------------------------------------- #
# 10. End-to-end smoke tests of the ERA5 experiment and the benchmark
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    import run_era5_experiments
    root = tmp_path_factory.mktemp("era5_smoke")
    argv = ["--smoke-test", "--device", "cpu", "--tf-steps", "8", "--ro-steps", "4", "--n-boot", "40",
            "--noise-sigma", "0.02", "--noise-seeds", "1", "--tune-filters",
            "--artifacts", str(root / "artifacts"), "--out", str(root / "results")]
    return run_era5_experiments.main(argv), root, argv


def test_era5_smoke_pipeline_runs_end_to_end(smoke):
    R, root, _ = smoke
    assert R["config"]["smoke_test"] and R["data"]["source"].startswith("synthetic")
    assert R["splits"] == {"train": [0, 252], "val": [252, 336], "test": [336, 420]}
    assert os.path.isfile(root / "results" / "era5_smoke.json") and os.path.isfile(root / "results" / "era5_smoke_tables.md")
    assert sorted(os.listdir(root / "artifacts" / "era5_smoke")) == [
        "backbone_data_seed0.pt", "backbone_physics_seed0.pt", "climatology.npy", "stats.pt"]
    ratios = ["0.25", "0.50", "1.00"]
    expected = {"Sliding Window", "Random Eviction", "H2O", "StreamingLLM", "Attention-Only (matched rho)",
                "Attention-Only (tuned rho)", "Physics-Only", "Shuffled Physics", "PhysCache"}
    main = R["main"]
    assert set(main["policies"]) == expected
    for name, by_ratio in main["policies"].items():
        assert list(by_ratio) == ratios, name
        for r in ratios:
            e = by_ratio[r]
            assert math.isfinite(e["rmse"]) and len(e["rmse_h"]) == 6 and set(e["rmse_lead"]) == {"1", "3", "6"}
            assert all(k in e for k in ("mae", "e_grad", "e_pde", "e_pde_match", "spec_err", "mass_drift", "var_drift"))
        assert abs(by_ratio["1.00"]["delta_rmse_pct"]) < 1e-3, name         # r = 1 is the full cache (to rounding)
        assert by_ratio["1.00"]["eta_mem_pct"] == 0.0
        assert by_ratio["0.25"]["eta_mem_pct"] == pytest.approx(75.0) and by_ratio["0.25"]["tokens_final"] == 136
    assert set(main["paired"]) == {"0.25", "0.50"} and "Full KV Cache" in main["paired"]["0.25"]
    assert set(R["references"]) == {"persistence", "climatology"} and R["references"]["persistence"]["rmse"] > 0
    assert set(R["backbones"]) == {"data", "physics"} and R["backbones"]["data"]["full"]["rmse"] > 0
    cal = R["calibration"]["data"]
    assert cal["best"]["weights"] in ("uniform", "temp", "spat", "pde", "temp+spat") and cal["best_attn_rho"] in (0.0, 0.5, 0.9)
    assert all(v["unchanged"] and not v["any_requires_grad"] for v in R["frozen_check"].values())   # Eq. 29


def test_era5_smoke_symbolic_filters_and_noise(smoke):
    R, _, _ = smoke
    sym = R["symbolic"]
    variants = {"Vanilla PhysCache", "+ AtmosphericRegimeGate", "+ SphericalSpectralDiagnosticFilter",
                "+ SphericalTransportFilter", "+ SphericalProjectionFilter", "Symbolic-PhysCache (all 4)",
                "Full KV Cache + projection"}
    assert set(sym["clean"]["0.25"]) == variants and set(sym["noisy"]["0.25"]) == variants | {"Matched Attention-Only"}
    assert sym["settings"]["tuned_on_validation"] and set(sym["settings"]["tables"]) == {"gate", "spectral", "transport", "projection"}
    for name in ("+ AtmosphericRegimeGate", "+ SphericalSpectralDiagnosticFilter", "+ SphericalTransportFilter"):
        assert abs(sym["clean"]["1.00"][name]["delta_rmse_pct"]) < 1e-3     # selection-only filters: no effect without eviction
    assert abs(sym["clean"]["1.00"]["+ SphericalProjectionFilter"]["delta_rmse_pct"]) > 1e-3   # the projection alters the rollout
    assert sym["clean"]["0.25"]["Vanilla PhysCache"]["rmse"] == R["main"]["policies"]["PhysCache"]["0.25"]["rmse"]
    assert "vs_vanilla" in sym["clean"]["0.25"]["+ SphericalTransportFilter"]
    assert sym["noisy"]["0.25"]["Vanilla PhysCache"]["rmse"] != sym["clean"]["0.25"]["Vanilla PhysCache"]["rmse"]


def test_era5_smoke_reports_scores_and_efficiency(smoke):
    R, root, _ = smoke
    dist = R["score_distribution"]
    assert set(dist) >= {"temp", "spat", "pde", "p", "p_by_patch_latitude"} and len(dist["p_by_patch_latitude"]) == 4
    assert 0.0 <= dist["p"]["frac_below_0.05"] <= 1.0 and dist["p"]["quantiles"] == sorted(dist["p"]["quantiles"])
    eff = R["efficiency"]["policies"]
    assert set(eff) >= {"Full KV Cache", "Full KV Cache (explicit attention)", "PhysCache", "Symbolic-PhysCache (all 4)"}
    assert eff["Full KV Cache"]["relative"]["speedup_e2e"] == pytest.approx(1.0)
    assert eff["PhysCache"]["relative"]["eta_mem_pct"] == pytest.approx(75.0)
    assert eff["PhysCache"]["memory"]["overall_peak_allocated_mb"] is None  # CPU run
    assert "physics_backbone" in R and "PhysCache (own calibration)" in R["physics_backbone"]["policies"]
    tables = open(root / "results" / "era5_smoke_tables.md").read()
    for heading in ("SYNTHETIC", "Backbone quality", "Delta_RMSE %", "Symbolic Filter extensions", "Memory and latency"):
        assert heading in tables
    stored = json.load(open(root / "results" / "era5_smoke.json"))
    assert stored["main"]["full"]["rmse"] == R["main"]["full"]["rmse"]


def test_era5_smoke_evaluate_stage_reuses_frozen_checkpoints(smoke):
    import run_era5_experiments
    R, root, argv = smoke
    again = run_era5_experiments.main(argv + ["--stage", "evaluate", "--no-profile", "--backbones", "data",
                                              "--ratios", "0.25", "1.0", "--noise-sigma", "0"])
    assert again["main"]["full"]["rmse"] == R["main"]["full"]["rmse"]       # same frozen weights, same forecasts
    assert again["main"]["policies"]["PhysCache"]["0.25"]["rmse"] == R["main"]["policies"]["PhysCache"]["0.25"]["rmse"]
    assert "efficiency" not in again and "physics_backbone" not in again and "noisy" not in again["symbolic"]
    with pytest.raises(SystemExit):
        run_era5_experiments.main(["--smoke-test", "--stage", "evaluate", "--artifacts", str(root / "empty"),
                                   "--out", str(root / "results")])
    out = run_era5_experiments.main(["--smoke-test", "--stage", "train", "--tf-steps", "2", "--ro-steps", "2",
                                     "--backbones", "data", "--artifacts", str(root / "train_only"),
                                     "--out", str(root / "results")])
    assert os.path.isfile(os.path.join(out["artifacts"], "backbone_data_seed0.pt"))


def test_small_ratios_that_violate_the_protected_window_are_skipped(smoke):
    import run_era5_experiments
    _, root, argv = smoke
    R = run_era5_experiments.main(argv + ["--stage", "evaluate", "--no-profile", "--backbones", "data",
                                          "--ratios", "0.05", "0.5", "--noise-sigma", "0"])
    assert R["config"]["ratios_requested"] == [0.05, 0.5] and R["config"]["ratios_used"] == [0.5]   # B >= w N (Eq. 22)


def test_benchmark_smoke_runs_on_any_device(tmp_path):
    import benchmark_gpu
    R = benchmark_gpu.main(["--smoke-test", "--device", "cpu", "--out", str(tmp_path)])
    assert os.path.isfile(tmp_path / "benchmark_gpu_smoke.json") and os.path.isfile(tmp_path / "benchmark_gpu_smoke.md")
    assert len(R["configs"]) == 1
    cfg = R["configs"][0]
    assert cfg["grid"] == [16, 32] and cfg["precision"] == "fp32" and cfg["N_full"] == 11 * 32
    names = set(cfg["policies"])
    assert {"Full KV Cache", "Full KV Cache (explicit attention)", "PhysCache r=0.25", "H2O r=0.25",
            "Symbolic-PhysCache (all 4) r=0.25"} <= names
    p = cfg["policies"]["PhysCache r=0.25"]
    assert p["relative"]["eta_mem_pct"] == pytest.approx(75.0) and p["relative"]["speedup_e2e"] > 0
    assert p["latency"]["phases_ms_per_step"]["rollout"]["diagnostics"] > 0
    assert cfg["policies"]["Physics-Only r=0.25"]["needs_attention"] is False   # runs on the fused attention kernel
    text = open(tmp_path / "benchmark_gpu_smoke.md").read()
    assert "S_latency" in text and "Top-K selection" in text and "eta_mem" in text
    sweep = benchmark_gpu.main(["--device", "cpu", "--resolutions", "8x16", "--context-lengths", "4", "6",
                                "--horizons", "3", "--batch-sizes", "1", "2", "--precisions", "bf16", "fp32",
                                "--d-model", "32", "--layers", "1", "--warmup", "0", "--repeats", "1",
                                "--ratios", "0.5", "--no-symbolic", "--out", str(tmp_path), "--tag", "_sweep"])
    assert len(sweep["configs"]) == 4                                       # 2 context lengths x 2 batch sizes; one precision on a CPU
    assert {c["batch"] for c in sweep["configs"]} == {1, 2} and {c["L"] for c in sweep["configs"]} == {4, 6}
    assert os.path.isfile(tmp_path / "benchmark_gpu_sweep.json")
