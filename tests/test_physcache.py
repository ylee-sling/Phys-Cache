"""Unit tests for the PhysCache reproduction.

Run with:  pytest tests/test_physcache.py

The tests use a small simulated dataset and an untrained (randomly initialised,
frozen) backbone: they verify the mechanics - shapes, block-causal masking, the
KV cache, Eqs. 10-24, the baselines, the oracle analysis and the four symbolic
filters - not forecast skill.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import evaluation as ev                                           # noqa: E402
from src import pde_sim                                                     # noqa: E402
from src.cache_policies import (H2O, FullCache, PhysCache, RandomEviction, RolloutEngine,  # noqa: E402
                                SlidingWindow, StepContext, StreamingLLM, budget_from_ratio,
                                forecast_wind, run_rollout, select_protected_topk, shuffled_phys)
from src.diagnostics import DIAG_NAMES, PhysicalDiagnostics, patch_mean      # noqa: E402
from src.model import (BlockCausalForecaster, KVCache, ModelConfig, Normalizer, TrainConfig,  # noqa: E402
                       freeze, train_backbone)
from src.pde_sim import PDEConfig                                            # noqa: E402
from src.symbolic_filters import (DynamicRegimeSymbolicGate, PhysicalProjectionFilter,  # noqa: E402
                                  SpectralDiagnosticFilter, UpstreamTransportSymbolicFilter,
                                  butterworth_mask, mean_power)

L, K, W, PATCH, N = 4, 4, 2, 4, 64
T = L + K
N_FULL = (T - 1) * N


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def pde():
    return PDEConfig(T=T, spinup=120)


@pytest.fixture(scope="module")
def data(pde):
    return pde_sim.make_splits(pde, n_train=6, n_val=3, n_test=3, seed=0)


@pytest.fixture(scope="module")
def norm(data):
    mean, std = pde_sim.channel_stats(data["train"]["fields"])
    return Normalizer(mean, std)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    m = BlockCausalForecaster(ModelConfig())
    torch.nn.init.normal_(m.decoder[-1].weight, std=0.05)      # make the untrained forecast differ from persistence
    return freeze(m)


@pytest.fixture(scope="module")
def diag(pde, data, norm):
    return PhysicalDiagnostics(pde, PATCH, norm.std.flatten()).calibrate(data["train"]["fields"], data["train"]["vel"])


def fingerprint(model):
    return float(sum(p.detach().double().abs().sum() for p in model.parameters()))


def run_engine(model, norm, policy, x, vel, budget, steps):
    """Feed `steps` observed blocks; return the engine and the metadata after every step."""
    policy.reset()
    eng = RolloutEngine(model, norm, policy, budget, W)
    metas = []
    for t in range(steps):
        eng.feed(x[:, t], vel[:, t])
        metas.append({k: v.clone() for k, v in eng.meta.items()})
    return eng, metas


def all_policies(diag):
    return [SlidingWindow(), RandomEviction(seed=1), H2O(), StreamingLLM(),
            PhysCache(diag, 0.0, name="attention-only"), PhysCache(diag, 1.0, name="physics-only"),
            PhysCache(diag, 0.5, shuffle=True), PhysCache(diag, 0.5)]


# --------------------------------------------------------------------------- #
# A. Simulator
# --------------------------------------------------------------------------- #
def test_simulation_shapes_and_physical_bounds(data, pde):
    f, v = data["train"]["fields"], data["train"]["vel"]
    assert f.shape == (6, T, 2, pde.H, pde.W) and v.shape == (6, T, 2, 1, 1)
    assert torch.isfinite(f).all()
    assert f[:, :, 1].min() > -1e-6 and f[:, :, 0].max() < 1.0 + 1e-6 and f[:, :, 0].min() > 0.0


def test_some_patches_active_some_quiescent(data):
    c = data["train"]["fields"][:, :, 1]
    peak = c.unfold(-2, PATCH, PATCH).unfold(-2, PATCH, PATCH).amax(dim=(-1, -2))
    assert (peak < 1e-3).float().mean() > 0.2          # quiescent background patches
    assert (peak > 0.1).float().mean() > 0.05          # dynamically active patches


def test_splits_are_independent_and_deterministic(data, pde):
    tr, va, te = (data[k]["fields"] for k in ("train", "val", "test"))
    for a, b in ((tr, va), (tr, te), (va, te)):
        d = (a[:, None, 0] - b[None, :, 0]).abs().flatten(2).max(dim=2).values
        assert d.min() > 1e-3                           # no initial condition shared between splits
    again = pde_sim.make_splits(pde, n_train=6, n_val=3, n_test=3, seed=0)
    assert torch.equal(again["test"]["fields"], te) and torch.equal(again["test"]["vel"], data["test"]["vel"])


def test_finite_difference_operators_are_periodic_and_second_order():
    H = Wd = 32
    y, x = torch.meshgrid(torch.arange(H, dtype=torch.float64), torch.arange(Wd, dtype=torch.float64), indexing="ij")
    kx, ky = 2 * math.pi / Wd, 2 * math.pi * 2 / H
    f = torch.sin(kx * x) * torch.cos(ky * y)
    assert torch.allclose(pde_sim.ddx(f), kx * torch.cos(kx * x) * torch.cos(ky * y), atol=2e-3)
    assert torch.allclose(pde_sim.ddy(f), -ky * torch.sin(kx * x) * torch.sin(ky * y), atol=2e-2)
    assert torch.allclose(pde_sim.laplacian(f), -(kx ** 2 + ky ** 2) * f, atol=5e-3)          # O(dx^2) accurate
    symbol = -((2 - 2 * math.cos(kx)) + (2 - 2 * math.cos(ky)))                               # exact discrete symbol
    assert torch.allclose(pde_sim.laplacian(f), symbol * f, atol=1e-12)
    assert pde_sim.laplacian(torch.ones(H, Wd)).abs().max() == 0
    rolled = torch.roll(f, shifts=(5, -7), dims=(0, 1))
    assert torch.allclose(pde_sim.ddx(rolled), torch.roll(pde_sim.ddx(f), shifts=(5, -7), dims=(0, 1)))
    assert pde_sim.grad(f.view(1, H, Wd)).shape == (1, 2, H, Wd)


def test_pde_residual_vanishes_at_first_order_in_dt(pde):
    """R_s is the backward-difference truncation error of the true dynamics: O(dt)."""
    gen = torch.Generator().manual_seed(3)
    wind = pde_sim.sample_wind(4, pde, gen)
    x0, tau = pde_sim.integrate(pde_sim.sample_initial(4, pde, gen), wind, 0.0, pde, 150)
    norms = []
    for n in (2, 4):
        x1, tau1 = pde_sim.integrate(x0, wind, tau, pde, n)
        r = pde_sim.pde_residual(x1, x0, pde_sim.wind_at(wind, tau1, pde), pde, dt=n * pde.dt_solver)
        norms.append(float(r.pow(2).mean().sqrt()))
    assert 1.5 < norms[1] / norms[0] < 2.6
    rest = torch.stack([torch.ones(32, 32), torch.zeros(32, 32)]).double()[None]
    assert pde_sim.rhs(rest, pde_sim.wind_at(wind, 0.0, pde)[:1], pde).abs().max() < 1e-12   # quiescent rest state


# --------------------------------------------------------------------------- #
# B. Block-causal Transformer and KV cache
# --------------------------------------------------------------------------- #
def test_patchify_roundtrip(model):
    x = torch.randn(3, 2, 32, 32)
    assert model.patchify(x).shape == (3, N, 2 * PATCH * PATCH)
    assert torch.equal(model.unpatchify(model.patchify(x)), x)


def test_cached_steps_equal_teacher_forced_pass(model, norm, data):
    z = norm.encode(data["test"]["fields"][:2, :5])
    pred_seq, kv_seq = model.forward_sequence(z, return_kv=True)
    cache = model.empty_cache(2)
    for t in range(5):
        out = model.step(z[:, t], t, cache)
        cache = cache.append(out.k_new, out.v_new)
        assert out.pred.shape == (2, 2, 32, 32)
        assert torch.allclose(out.pred, pred_seq[:, t], atol=2e-4)
    assert torch.allclose(cache.k, kv_seq.k, atol=2e-4) and torch.allclose(cache.v, kv_seq.v, atol=2e-4)


def test_block_causal_mask_blocks_future_steps(model, norm, data):
    z = norm.encode(data["test"]["fields"][:2, :5])
    z2 = z.clone()
    z2[:, 3:] += torch.randn_like(z2[:, 3:])
    p1, p2 = model.forward_sequence(z), model.forward_sequence(z2)
    assert torch.allclose(p1[:, :3], p2[:, :3], atol=1e-6)        # steps < 3 never see steps >= 3
    assert not torch.allclose(p1[:, 3:], p2[:, 3:], atol=1e-3)


def test_tokens_of_one_step_interact_spatially(model, norm, data):
    z = norm.encode(data["test"]["fields"][:1, :1])
    z2 = z.clone()
    z2[..., :4, :4] += 1.0                                           # perturb patch 0 only
    d = (model.forward_sequence(z) - model.forward_sequence(z2)).abs()[0, 0]
    assert d[:, 16:, 16:].max() > 1e-6                               # distant patches respond within the same step


def test_attention_relevance_is_a_distribution(model, norm, data):
    z = norm.encode(data["test"]["fields"][:2, :3])
    cache = model.empty_cache(2)
    for t in range(3):
        out = model.step(z[:, t], t, cache)
        assert out.relevance.shape == (2, cache.n_tokens + N)
        assert (out.relevance >= 0).all()
        assert torch.allclose(out.relevance.sum(dim=1), torch.ones(2), atol=1e-5)   # Eq. 16: mean of softmax rows
        cache = cache.append(out.k_new, out.v_new)
    assert model.step(z[:, 0], 0, model.empty_cache(2), need_relevance=False).relevance is None


def test_kv_cache_layer_specific_tensors_shared_indices(model, norm, data):
    cfg = model.cfg
    z = norm.encode(data["test"]["fields"][:2, :2])
    _, cache = model.forward_sequence(z, return_kv=True)
    assert cache.k.shape == (2, cfg.n_layers, cfg.n_heads, 2 * N, cfg.d_model // cfg.n_heads)
    assert not torch.allclose(cache.k[:, 0], cache.k[:, 1])          # keys are layer specific
    idx = torch.stack([torch.randperm(2 * N)[:50].sort().values for _ in range(2)])
    sub = cache.gather(idx)
    for l in range(cfg.n_layers):                                    # the same token indices in every layer
        for b in range(2):
            assert torch.equal(sub.k[b, l], cache.k[b, l][:, idx[b]])
            assert torch.equal(sub.v[b, l], cache.v[b, l][:, idx[b]])
    assert cache.nbytes == 2 * cfg.n_layers * (2 * N) * cfg.d_model * 4      # Eq. 31 with float32


def test_key_mask_is_equivalent_to_physical_removal(model, norm, data):
    z = norm.encode(data["test"]["fields"][:2, :3])
    _, cache = model.forward_sequence(z[:, :2], return_kv=True)
    keep = torch.ones(2, 2 * N, dtype=torch.bool)
    keep[0, [3, 70, 71]] = False
    keep[1, [0, 5, 127]] = False
    idx = torch.stack([torch.nonzero(keep[b]).flatten() for b in range(2)])
    masked = model.step(z[:, 2], 2, cache, key_mask=keep)
    removed = model.step(z[:, 2], 2, cache.gather(idx))
    assert torch.allclose(masked.pred, removed.pred, atol=1e-5)
    fused = model.step(z[:, 2], 2, cache, key_mask=keep, need_relevance=False)
    assert torch.allclose(fused.pred, removed.pred, atol=1e-5)
    assert masked.relevance[0, [3, 70, 71]].abs().max() == 0


def test_stencil_initialisation_attends_to_requested_lag():
    torch.manual_seed(0)
    m = BlockCausalForecaster(ModelConfig()).eval()
    z = torch.randn(1, 6, 2, 32, 32) * 0.3
    with torch.no_grad():
        _, cache = m.forward_sequence(z[:, :5], return_kv=True)
        blk = m.blocks[0]
        q, k, _ = blk.qkv(m.embed(z[:, 5], 5))
        k_all = torch.cat([cache.k[:, 0], k], dim=2)
        attn = torch.softmax(q @ k_all.transpose(-1, -2) / math.sqrt(blk.dh), dim=-1)[0]   # [A, N, 6N]
    times = torch.arange(6).repeat_interleave(N)
    for h, lag in enumerate(m.cfg.stencil_lags[0]):
        assert attn[h][:, times == 5 - lag].sum(dim=1).mean() > 0.5


def test_training_objectives_and_freeze(pde, data, norm):
    for beta_s, beta_r in ((0.0, 0.0), (1.0, 0.05)):
        torch.manual_seed(0)
        m = BlockCausalForecaster(ModelConfig())
        before = fingerprint(m)
        tcfg = TrainConfig(tf_steps=2, ro_steps=2, batch=2, L=4, K=3, beta_s=beta_s, beta_r=beta_r, warmup=1)
        hist = train_backbone(m, norm, pde, data["train"], tcfg, log=None, log_every=1)
        assert len(hist) == 4 and all(math.isfinite(h["total"]) for h in hist)
        assert {h["phase"] for h in hist} == {"tf", "ro"}
        assert (("spat" in hist[-1]) and ("pde" in hist[-1])) == (beta_s > 0)      # Eqs. 27-28 only if physics-informed
        assert fingerprint(m) != before                                            # training updates parameters
        freeze(m)
        assert not any(p.requires_grad for p in m.parameters()) and not m.training


def test_cache_policies_never_modify_the_frozen_backbone(model, norm, data, diag):
    before = fingerprint(model)
    x, v = data["test"]["fields"], data["test"]["vel"]
    for pol in all_policies(diag):
        run_rollout(model, norm, pol, x[:, :L], v[:, :L], K, budget=160, w=W)
    assert fingerprint(model) == before
    assert not any(p.requires_grad for p in model.parameters())


# --------------------------------------------------------------------------- #
# C. Physical diagnostics (Eqs. 10-15)
# --------------------------------------------------------------------------- #
def test_diagnostic_shapes_and_normalised_range(diag, data):
    f, v = data["test"]["fields"], data["test"]["vel"]
    raw = diag.raw(f[:, 2], f[:, 1], v[:, 2])
    assert set(raw) == set(DIAG_NAMES)
    nd = diag.normalize(raw)
    for m in DIAG_NAMES:
        assert raw[m].shape == (3, N) and (raw[m] >= 0).all()
        assert nd[m].min() >= 0.0 and nd[m].max() <= 1.0
    p = diag.score(f[:, 2], f[:, 1], v[:, 2], (0.2, 0.3, 0.5))
    assert p.shape == (3, N) and p.min() >= 0 and p.max() <= 1
    assert torch.allclose(p, 0.2 * nd["temp"] + 0.3 * nd["spat"] + 0.5 * nd["pde"], atol=1e-6)     # Eq. 15


def test_diagnostics_match_manual_grid_computation(diag, data, pde, norm):
    f, v = data["test"]["fields"], data["test"]["vel"]
    x, xp, vel = f[:, 3], f[:, 2], v[:, 3]
    scale = norm.std.view(1, 2, 1, 1)
    raw = diag.raw(x, xp, vel)
    temp = ((x - xp) / pde.dt_frame / scale).pow(2).sum(1).sqrt()                                  # Eq. 10
    gx = (torch.roll(x, -1, -1) - torch.roll(x, 1, -1)) / 2 / scale
    gy = (torch.roll(x, -1, -2) - torch.roll(x, 1, -2)) / 2 / scale
    spat = (gx.pow(2) + gy.pow(2)).sum(1).sqrt()                                                   # Eq. 11
    res = (pde_sim.pde_residual(x, xp, vel, pde) / scale).abs().sum(1)                             # Eq. 12
    for name, grid in (("temp", temp), ("spat", spat), ("pde", res)):
        manual = grid.view(3, 8, PATCH, 8, PATCH).mean(dim=(2, 4)).flatten(1)
        assert torch.allclose(raw[name], manual, rtol=1e-4, atol=1e-7)
    # derivatives are taken on the grid *before* patch averaging: averaging first loses sub-patch gradients
    coarse = torch.nn.functional.avg_pool2d(x / scale, PATCH)
    cg = ((torch.roll(coarse, -1, -1) - torch.roll(coarse, 1, -1)) / 2).pow(2).sum(1).sqrt().flatten(1)
    assert not torch.allclose(raw["spat"], cg / PATCH, rtol=0.05)


def test_initial_step_omits_unavailable_diagnostics_and_renormalises(diag, data):
    f, v = data["test"]["fields"], data["test"]["vel"]
    raw = diag.raw(f[:, 0], None, v[:, 0])
    assert set(raw) == {"spat"}                                                # temporal and residual terms unavailable
    spat = diag.normalize(raw)["spat"]
    assert torch.allclose(diag.score(f[:, 0], None, v[:, 0], (0.5, 0.25, 0.25)), spat, atol=1e-6)
    assert torch.allclose(diag.score(f[:, 0], None, v[:, 0], (0.0, 0.1, 0.9)), spat, atol=1e-6)
    assert diag.score(f[:, 0], None, v[:, 0], (1.0, 0.0, 0.0)).abs().max() == 0   # no positively weighted diagnostic


def test_quiescent_state_has_zero_physical_importance(diag, data):
    rest = torch.stack([torch.ones(32, 32), torch.zeros(32, 32)])[None]
    raw = diag.raw(rest, rest, data["test"]["vel"][:1, 1])
    assert all(float(raw[m].abs().max()) < 1e-9 for m in DIAG_NAMES)
    assert diag.score(rest, rest, data["test"]["vel"][:1, 1], (1 / 3, 1 / 3, 1 / 3)).abs().max() == 0


def test_percentiles_come_from_the_training_set(diag, data, pde, norm):
    f, v = data["train"]["fields"], data["train"]["vel"]
    vals = torch.cat([diag.raw(f[:, s], f[:, s - 1] if s else None, v[:, s])["spat"].flatten() for s in range(T)])
    assert diag.q05["spat"] == pytest.approx(float(torch.quantile(vals.double(), 0.05)), rel=1e-6)
    assert diag.q95["spat"] == pytest.approx(float(torch.quantile(vals.double(), 0.95)), rel=1e-6)
    assert all(diag.q05[m] < diag.q95[m] for m in DIAG_NAMES)
    fresh = PhysicalDiagnostics(pde, PATCH, norm.std.flatten())
    with pytest.raises(RuntimeError):
        fresh.normalize({"spat": vals})


def test_patch_mean_ordering_matches_model_patches(model):
    x = torch.randn(2, 32, 32)
    assert torch.allclose(patch_mean(x, PATCH), model.patchify(x[:, None]).mean(-1), atol=1e-6)


# --------------------------------------------------------------------------- #
# D. Budget-constrained selection (Eqs. 21-24) and policies
# --------------------------------------------------------------------------- #
def test_budget_from_ratio_and_window_constraint():
    assert budget_from_ratio(0.25, 1536, 2, 64) == 384                 # floor(r * N_full), Eq. 52
    assert budget_from_ratio(0.10, 1536, 2, 64) == 153
    with pytest.raises(ValueError):
        budget_from_ratio(0.05, 1536, 2, 64)                           # B >= w N, Eqs. 22 / 53


def test_topk_keeps_protected_blocks_and_highest_utility():
    torch.manual_seed(0)
    times = torch.arange(1, 7).repeat_interleave(4).expand(3, 24)      # 6 blocks of 4 tokens
    score = torch.rand(3, 24)
    idx = select_protected_topk(score, times, t=6, budget=13, w=2)
    assert idx.shape == (3, 13) and (idx[:, 1:] > idx[:, :-1]).all()
    for b in range(3):
        kept = set(idx[b].tolist())
        assert set(range(16, 24)) <= kept                              # M_t: the two most recent blocks
        older = sorted(range(16), key=lambda i: -float(score[b, i]))[:5]
        assert kept - set(range(16, 24)) == set(older)                 # TopK(A_t \ M_t, B - |M_t|)


def test_topk_breaks_ties_by_recency_and_handles_small_sets():
    times = torch.tensor([[1, 1, 2, 2, 3, 3, 4, 4]])
    idx = select_protected_topk(torch.zeros(1, 8), times, t=4, budget=5, w=1)
    assert times[0, idx[0]].tolist() == [2, 3, 3, 4, 4]
    assert select_protected_topk(torch.zeros(1, 8), times, t=4, budget=20, w=1).shape == (1, 8)   # fewer candidates than budget
    with pytest.raises(ValueError):
        select_protected_topk(torch.zeros(1, 8), times, t=4, budget=3, w=2)


@pytest.mark.parametrize("budget", [budget_from_ratio(0.30, N_FULL, W, N), 192, 300])
def test_budget_bound_and_recent_protection_for_every_policy(model, norm, data, diag, budget):
    x, v = data["test"]["fields"], data["test"]["vel"]
    for pol in all_policies(diag):
        eng, metas = run_engine(model, norm, pol, x, v, budget, T - 1)
        for t, meta in enumerate(metas, start=1):
            n = meta["time"].shape[1]
            assert n == min(budget, t * N) == eng.occupancy[t - 1]            # persistent storage bounded by B
            assert eng.cache.k.shape[3] <= budget
            assert eng.candidates[t - 1] <= budget + N                         # transient: at most N extra tokens
            for s in range(max(1, t - W + 1), t + 1):                          # M_t fully retained (Eq. 21)
                assert ((meta["time"] == s).sum(dim=1) == N).all(), (pol.name, t, s)
            assert (meta["time"] <= t).all()
            ids = (meta["time"] - 1) * N + meta["patch"]
            assert all(len(set(row.tolist())) == n for row in ids)             # no duplicated tokens
        assert eng.kv_bytes[-1] == 2 * model.cfg.n_layers * min(budget, (T - 1) * N) * model.cfg.d_model * 4


def test_sliding_window_and_streaming_retention_patterns(model, norm, data):
    x, v = data["test"]["fields"], data["test"]["vel"]
    _, metas = run_engine(model, norm, SlidingWindow(), x, v, 3 * N, T - 1)
    assert sorted(set(metas[-1]["time"][0].tolist())) == [T - 3, T - 2, T - 1]
    _, metas = run_engine(model, norm, StreamingLLM(), x, v, 4 * N, T - 1)
    assert sorted(set(metas[-1]["time"][0].tolist())) == [1, T - 3, T - 2, T - 1]   # sink block + recent
    assert (metas[-1]["time"] == 1).sum(dim=1).eq(N).all()
    _, metas = run_engine(model, norm, StreamingLLM(), x, v, 2 * N + 10, T - 1)     # sink only partly fits
    assert (metas[-1]["time"] == 1).sum(dim=1).eq(10).all()


def test_policy_utilities(diag):
    torch.manual_seed(0)
    meta = {"time": torch.arange(1, 5).repeat_interleave(8).expand(2, 32),
            "phys": torch.rand(2, 32), "attn": torch.rand(2, 32), "attn_cum": torch.rand(2, 32)}
    ctx = StepContext(4, torch.zeros(2, 2, 32, 32), None, torch.zeros(2, 2, 1, 1), None, False, 8, 2)
    assert torch.equal(PhysCache(diag, 0.0).utility(meta, ctx), meta["attn"])                     # Eq. 47
    assert torch.equal(PhysCache(diag, 1.0).utility(meta, ctx), meta["phys"])                     # Eq. 48
    assert torch.allclose(PhysCache(diag, 0.3).utility(meta, ctx), 0.3 * meta["phys"] + 0.7 * meta["attn"])  # Eq. 20
    assert torch.equal(H2O().utility(meta, ctx), meta["attn_cum"])
    assert torch.equal(SlidingWindow().utility(meta, ctx), meta["time"].double())
    assert not PhysCache(diag, 1.0).needs_attention and PhysCache(diag, 0.5).needs_attention
    with pytest.raises(ValueError):
        PhysCache(diag, 1.5)
    with pytest.raises(ValueError):
        PhysCache(diag, 0.5, rho=1.0)


def test_attention_ema_follows_eqs_16_to_19(model, norm, data, diag):
    rho = 0.7
    x, v = data["test"]["fields"][:2], data["test"]["vel"][:2]
    _, metas = run_engine(model, norm, PhysCache(diag, 0.5, rho=rho), x, v, None, 3)
    z = norm.encode(x)
    cache, a, cum = model.empty_cache(2), torch.zeros(2, 0), torch.zeros(2, 0)
    for t in range(3):
        out = model.step(z[:, t], t, cache)
        cache = cache.append(out.k_new, out.v_new)
        u = out.relevance
        u_t = u / (u.max(dim=1, keepdim=True).values + 1e-12)                  # Eq. 17
        a = torch.cat([rho * a + (1 - rho) * u_t[:, :-N], u_t[:, -N:]], dim=1)  # Eqs. 18, 19
        cum = torch.cat([cum, torch.zeros(2, N)], dim=1) + u
        assert torch.allclose(metas[t]["attn"], a, atol=1e-6)
        assert torch.allclose(metas[t]["attn_cum"], cum, atol=1e-6)
    assert metas[-1]["attn"].max() <= 1.0 + 1e-6


def test_physics_score_is_computed_once_at_entry(model, norm, data, diag):
    w = (0.5, 0.25, 0.25)
    x, v = data["test"]["fields"], data["test"]["vel"]
    _, metas = run_engine(model, norm, PhysCache(diag, 0.5, w), x, v, None, 5)
    for s in range(1, 6):
        expected = diag.score(x[:, s - 1], x[:, s - 2] if s > 1 else None, v[:, s - 1], w)
        for meta in metas[s - 1:]:
            assert torch.allclose(meta["phys"][:, (s - 1) * N: s * N], expected, atol=1e-6)


def test_shuffled_physics_preserves_marginals_and_breaks_association(model, norm, data, diag):
    torch.manual_seed(0)
    p, key = torch.rand(3, 40), torch.rand(3, 40)
    eligible = torch.arange(40).expand(3, 40) < 30
    s = shuffled_phys(p, key, eligible)
    assert torch.equal(s[:, 30:], p[:, 30:])                                       # protected tokens untouched
    assert torch.equal(s[:, :30].sort(dim=1).values, p[:, :30].sort(dim=1).values)  # same multiset of scores
    assert not torch.equal(s[:, :30], p[:, :30])
    assert torch.equal(shuffled_phys(p, key, eligible), s)                         # persistent permutation
    assert torch.equal(s[:, :30].argsort(dim=1), key[:, :30].argsort(dim=1))       # ranked by the random key only
    x, v = data["test"]["fields"], data["test"]["vel"]
    b = 2 * N + 40
    _, m_true = run_engine(model, norm, PhysCache(diag, 1.0), x, v, b, T - 1)
    _, m_shuf = run_engine(model, norm, PhysCache(diag, 1.0, shuffle=True, seed=3), x, v, b, T - 1)
    assert not torch.equal(m_true[-1]["time"] * N + m_true[-1]["patch"], m_shuf[-1]["time"] * N + m_shuf[-1]["patch"])


def test_physics_only_cache_keeps_the_most_active_tokens(model, norm, data, diag):
    x, v = data["test"]["fields"], data["test"]["vel"]
    budget = 2 * N + 40
    _, full_meta = run_engine(model, norm, PhysCache(diag, 1.0), x, v, None, T - 1)
    _, metas = run_engine(model, norm, PhysCache(diag, 1.0), x, v, budget, T - 1)
    old_kept = metas[-1]["phys"][:, :40]
    old_all = full_meta[-1]["phys"][:, : (T - 3) * N]
    assert (old_kept.mean(dim=1) > old_all.mean(dim=1)).all()


def test_large_budget_reproduces_full_cache(model, norm, data, diag):
    x, v = data["test"]["fields"], data["test"]["vel"]
    full = run_rollout(model, norm, FullCache(), x[:, :L], v[:, :L], K, None, W)
    same = run_rollout(model, norm, PhysCache(diag, 0.5), x[:, :L], v[:, :L], K, N_FULL, W)
    small = run_rollout(model, norm, PhysCache(diag, 0.5), x[:, :L], v[:, :L], K, 2 * N + 8, W)
    assert full.preds.shape == (3, K, 2, 32, 32)
    assert torch.allclose(full.preds, same.preds, atol=1e-5)
    assert not torch.allclose(full.preds, small.preds, atol=1e-5)
    assert full.occupancy == [N * t for t in range(1, T)] and max(small.occupancy) == 2 * N + 8
    assert len(full.latency_ctx) == L and len(full.latency_roll) == K - 1


def test_eviction_discards_keys_values_and_metadata_jointly(model, norm, data, diag):
    x, v = data["test"]["fields"], data["test"]["vel"]
    eng, _ = run_engine(model, norm, PhysCache(diag, 0.5), x, v, 2 * N + 30, T - 1)
    assert eng.cache.n_tokens == eng.meta["time"].shape[1] == 2 * N + 30
    z = norm.encode(x)
    for b in range(3):                       # layer-0 keys depend only on the token itself -> recompute and compare
        for j in range(0, eng.cache.n_tokens, 7):
            s, p = int(eng.meta["time"][b, j]), int(eng.meta["patch"][b, j])
            k0 = model.blocks[0].qkv(model.embed(z[b:b + 1, s - 1], s - 1))[1][0, :, p]
            assert torch.allclose(eng.cache.k[b, 0, :, j], k0, atol=1e-5)


def test_rollout_never_receives_future_ground_truth(model, norm, data, diag, pde):
    x, v = data["test"]["fields"], data["test"]["vel"]
    garbage = x.clone()
    garbage[:, L:] = torch.randn_like(garbage[:, L:])
    for pol in (FullCache(), PhysCache(diag, 0.5)):
        a = run_rollout(model, norm, pol, x[:, :L], v[:, :L], K, 2 * N + 20, W, wind_period=pde.period_frames)
        b = run_rollout(model, norm, pol, garbage[:, :L], v[:, :L], K, 2 * N + 20, W, wind_period=pde.period_frames)
        assert torch.equal(a.preds, b.preds)
    # the autoregressive inputs are the model's own predictions
    eng = RolloutEngine(model, norm, FullCache(), None, W)
    pred = None
    for t in range(L):
        pred = eng.feed(x[:, t], v[:, t])
    assert torch.allclose(pred, run_rollout(model, norm, FullCache(), x[:, :L], v[:, :L], K, None, W).preds[:, 0])


def test_forecast_wind_uses_only_observed_context():
    pde = PDEConfig(T=25)
    vel = pde_sim.simulate(2, pde, seed=5)["vel"]
    ctx = vel[:, :10]
    for t in range(1, 25):
        got = forecast_wind(ctx, t, pde.period_frames)
        assert torch.allclose(got, vel[:, t - 1], atol=1e-6)            # exact because the wind is periodic
    assert torch.equal(forecast_wind(ctx, 17, None), ctx[:, 9])          # without a period: hold the last observation
    poisoned = vel.clone()
    poisoned[:, 10:] = float("nan")                                      # future wind is never read
    assert torch.isfinite(forecast_wind(poisoned[:, :10], 24, pde.period_frames)).all()


def test_attention_approximation_bound_eq_40():
    torch.manual_seed(0)
    for _ in range(200):
        n, d = 40, 16
        alpha = torch.softmax(3 * torch.randn(n), dim=0).double()
        v = torch.randn(n, d).double()
        v_max = float(v.norm(dim=1).max())
        evicted = torch.rand(n) < 0.4
        evicted[0] = False                                               # some attention mass is retained
        m = float(alpha[evicted].sum())
        o = (alpha[:, None] * v).sum(0)
        o_ret = (alpha[~evicted, None] * v[~evicted]).sum(0) / (1.0 - m)
        assert float((o - o_ret).norm()) <= 2.0 * v_max * m + 1e-9


def test_noise_injection_is_seeded_and_paired(model, norm, data, diag):
    x, v = data["test"]["fields"], data["test"]["vel"]
    kw = dict(K=K, budget=2 * N + 20, w=W, noise_sigma=0.03)
    a = run_rollout(model, norm, PhysCache(diag, 0.5), x[:, :L], v[:, :L], noise_seed=1, **kw)
    b = run_rollout(model, norm, PhysCache(diag, 0.5), x[:, :L], v[:, :L], noise_seed=1, **kw)
    c = run_rollout(model, norm, PhysCache(diag, 0.5), x[:, :L], v[:, :L], noise_seed=2, **kw)
    clean = run_rollout(model, norm, PhysCache(diag, 0.5), x[:, :L], v[:, :L], K, 2 * N + 20, W)
    assert torch.equal(a.preds, b.preds) and not torch.equal(a.preds, c.preds) and not torch.equal(a.preds, clean.preds)


# --------------------------------------------------------------------------- #
# E. Symbolic filters
# --------------------------------------------------------------------------- #
def test_butterworth_mask_and_cutoff_calibration(data, norm):
    mask = butterworth_mask(32, 32, 6.0, 4)
    assert mask[0, 0] == 1.0 and mask.min() > 0 and mask.max() <= 1.0
    assert mask[0, 1] > mask[0, 6] > mask[0, 12]
    assert float(mask[0, 6]) == pytest.approx(1 / math.sqrt(2), rel=1e-6)          # -3 dB at the cutoff
    f = data["train"]["fields"]
    power = mean_power(f, norm.mean.flatten(), norm.std.flatten())
    cut = {}
    for energy in (0.95, 0.99):
        filt = SpectralDiagnosticFilter(32, 32, energy=energy).calibrate(f, norm.mean.flatten(), norm.std.flatten())
        kept = float((filt.mask.double() ** 2 * power).sum() / power.sum())
        assert energy <= kept < energy + 0.005                                      # smallest cutoff meeting the target
        cut[energy] = filt.k_c
    assert cut[0.95] < cut[0.99]
    with pytest.raises(RuntimeError):
        SpectralDiagnosticFilter(32, 32)(f[:1, 0])


def test_spectral_filter_removes_noise_keeps_mean_and_signal(data, norm):
    f = data["train"]["fields"]
    filt = SpectralDiagnosticFilter(32, 32).calibrate(f, norm.mean.flatten(), norm.std.flatten())
    x = f[:, 3]
    y = filt(x)
    assert y.shape == x.shape and y.dtype == x.dtype
    assert torch.allclose(y.mean(dim=(-1, -2)), x.mean(dim=(-1, -2)), atol=1e-6)    # k = 0 passes unchanged
    assert (y - x).pow(2).mean() < 0.02 * (x - x.mean(dim=(-1, -2), keepdim=True)).pow(2).mean()
    noise = torch.randn(4, 2, 32, 32)
    assert filt(noise).var() < 0.5 * noise.var()


def test_spectral_filter_makes_diagnostics_robust_to_noise(pde, data, norm):
    f, v = data["train"]["fields"], data["train"]["vel"]
    std = norm.std.flatten()
    filt = SpectralDiagnosticFilter(32, 32).calibrate(f, norm.mean.flatten(), std)
    plain = PhysicalDiagnostics(pde, PATCH, std).calibrate(f, v)
    robust = PhysicalDiagnostics(pde, PATCH, std, pre_filter=filt).calibrate(f, v)
    x, xp, vel = data["test"]["fields"][:, 4], data["test"]["fields"][:, 3], data["test"]["vel"][:, 4]
    gen = torch.Generator().manual_seed(0)
    noise = lambda: 0.03 * torch.randn(x.shape, generator=gen) * norm.std          # noqa: E731
    xn, xpn = x + noise(), xp + noise()
    w = (1 / 3, 1 / 3, 1 / 3)

    def corr(d):
        clean, noisy = d.score(x, xp, vel, w).flatten().numpy(), d.score(xn, xpn, vel, w).flatten().numpy()
        return ev.rank_agreement(noisy, clean)["spearman"]

    assert corr(robust) > corr(plain)
    quiet = torch.stack([torch.ones(32, 32), torch.zeros(32, 32)])[None]
    qn = quiet + 0.03 * torch.randn(quiet.shape, generator=gen) * norm.std
    qn2 = quiet + 0.03 * torch.randn(quiet.shape, generator=gen) * norm.std
    assert robust.score(qn, qn2, vel[:1], w).mean() < plain.score(qn, qn2, vel[:1], w).mean()   # less hoarding of noise


def test_transport_filter_traces_characteristics(pde):
    tf = UpstreamTransportSymbolicFilter(pde, PATCH)
    assert tf.centers.shape == (N, 2) and torch.allclose(tf.centers[0], torch.tensor([1.5, 1.5]).double())
    pos = tf.initial_positions(2, N, "cpu", torch.float64)
    vel = torch.tensor([[0.031, -0.017], [-0.05, 0.02]]).double().view(2, 2, 1, 1)
    start = pos.clone()
    cur = pos
    for step in range(1, 6):                                              # constant wind: x_p + v (t - s) dt (mod L)
        ctx = StepContext(step + 1, torch.zeros(2, 2, 32, 32), None, vel, vel, False, N, W)
        cur = tf.advance(torch.cat([cur, tf.initial_positions(2, N, "cpu", torch.float64)], dim=1), ctx)[:, :N]
        expected = (start + vel.view(2, 1, 2) * step * pde.dt_frame) % 32.0
        assert torch.allclose(cur, expected, atol=1e-9)
    grid_vel = vel.expand(2, 2, 32, 32).contiguous()                      # non-uniform code path, same field
    assert torch.allclose(tf.velocity_at(grid_vel, start), tf.velocity_at(vel, start), atol=1e-12)
    first = StepContext(1, torch.zeros(2, 2, 32, 32), None, vel, None, False, N, W)
    assert torch.equal(tf.advance(start, first), start)


def test_transport_gate_prefers_tokens_advected_into_active_regions(pde, diag):
    tf = UpstreamTransportSymbolicFilter(pde, PATCH, floor=0.2)
    activity = torch.zeros(1, N)
    activity[0, 27] = 1.0                                                  # one active query patch
    pos = torch.stack([tf.centers[27], tf.centers[27] + torch.tensor([16.0, 16.0])]).view(1, 2, 2) % 32
    age = torch.tensor([[3.0, 3.0]])
    reach = tf.reachability(pos, age, activity.double())
    assert reach[0, 0] > 5 * reach[0, 1]                                   # advected onto the front vs far from it
    meta = {"pos": pos, "time": torch.tensor([[1, 1]])}
    ctx = StepContext(4, torch.zeros(1, 2, 32, 32), None, torch.zeros(1, 2, 1, 1), None, False, N, W)
    gate = tf.gate(meta, ctx, activity)
    assert gate.max() == pytest.approx(1.0) and gate.min() >= 0.2 and gate[0, 0] > gate[0, 1]
    wide = tf.reachability(pos, torch.tensor([[40.0, 40.0]]), activity.double())
    assert wide[0, 1] > reach[0, 1]                                        # diffusive radius grows with age
    assert torch.equal(tf.gate(meta, ctx, None), torch.ones(1, 2, dtype=pos.dtype))


def test_transport_gate_reorders_utility(model, norm, data, diag, pde):
    x, v = data["test"]["fields"], data["test"]["vel"]
    tf = UpstreamTransportSymbolicFilter(pde, PATCH, floor=0.0)
    budget = 2 * N + 30
    _, base = run_engine(model, norm, PhysCache(diag, 1.0), x, v, budget, T - 1)
    eng, gated = run_engine(model, norm, PhysCache(diag, 1.0, transport=tf), x, v, budget, T - 1)
    assert "pos" in gated[-1] and gated[-1]["pos"].shape == (3, budget, 2)
    assert (gated[-1]["pos"] >= 0).all() and (gated[-1]["pos"] < 32).all()
    assert not torch.equal(base[-1]["time"] * N + base[-1]["patch"], gated[-1]["time"] * N + gated[-1]["patch"])
    assert eng.cache.n_tokens == budget


def test_projection_filter_bounds_and_gentleness(data, norm):
    f = data["train"]["fields"]
    proj = PhysicalProjectionFilter(32, 32).calibrate(f, norm.mean.flatten(), norm.std.flatten())
    wild = f[:2, 3] + 2.0 * torch.randn(2, 2, 32, 32)
    y = proj(wild)
    assert (y >= proj.lo - 1e-6).all() and (y <= proj.hi + 1e-6).all()
    assert (proj.lo.flatten() <= f.amin(dim=(0, 1, 3, 4))).all() and (proj.hi.flatten() >= f.amax(dim=(0, 1, 3, 4))).all()
    x = f[:, 5]
    rel = (proj(x) - x).pow(2).mean().sqrt() / x.std()
    assert rel < 0.01                                                      # physical fields pass almost unchanged
    noise = 0.03 * torch.randn(x.shape) * norm.std
    assert (proj(x + noise) - x).pow(2).mean() < (noise).pow(2).mean()     # part of the noise is projected out
    spec = SpectralDiagnosticFilter(32, 32).calibrate(f, norm.mean.flatten(), norm.std.flatten())
    assert proj.k_c > spec.k_c                                             # gentler than the diagnostic filter


def test_regime_gate_weights_and_lambda_schedule(pde, data, norm):
    f, v = data["train"]["fields"], data["train"]["vel"]
    gate = DynamicRegimeSymbolicGate(pde, PATCH, norm.std.flatten(), delta=0.3, lam_span=0.25, tau_age=4.0)
    with pytest.raises(RuntimeError):
        gate.token_weights((1 / 3, 1 / 3, 1 / 3), StepContext(2, f[:2, 1], f[:2, 0], v[:2, 1], v[:2, 0], False, N, W))
    gate.calibrate(f, v)
    assert gate.pe_ref > 0 and gate.da_ref > 0
    base = (0.4, 0.3, 0.3)
    x = data["test"]["fields"][:, 3]
    pe, da = gate.indicators(x, data["test"]["vel"][:, 3])
    assert pe.shape == da.shape == (3, N) and (pe >= 0).all() and (da >= 0).all()
    assert pe[0].std() < 1e-6                                              # uniform wind -> uniform Peclet number
    speed = data["test"]["vel"][:, 3].flatten(1).norm(dim=1)
    assert torch.allclose(pe[:, 0], speed * PATCH / pde.D_mean, rtol=1e-4)

    def weights(scale):
        ctx = StepContext(4, x, None, data["test"]["vel"][:, 3] * scale, None, False, N, W)
        return gate.token_weights(base, ctx)

    slow, fast = weights(0.05), weights(20.0)
    for w in (slow, fast):
        assert w.shape == (3, N, 3) and (w >= 0).all()
        assert torch.allclose(w.sum(-1), torch.ones(3, N), atol=1e-6)      # stays on the simplex
    assert (fast[..., 0] <= slow[..., 0] + 1e-6).all()                     # transport dominated -> less temporal weight
    assert (fast[..., 1:].sum(-1) >= slow[..., 1:].sum(-1) - 1e-6).all()   # ... more spatial / residual weight
    assert fast[..., 0].mean() < base[0] < slow[..., 0].mean() + 0.3
    age = torch.tensor([0.0, 1.0, 4.0, 16.0, 200.0])
    lam = gate.lam(age, 0.5)
    assert float(lam[0]) == pytest.approx(0.25) and float(lam[-1]) == pytest.approx(0.75, abs=1e-6)
    assert (lam[1:] > lam[:-1]).all()                                      # older tokens lean on the physical prior
    assert float(lam[2]) == pytest.approx(0.25 + 0.5 * (1 - math.exp(-1.0)))
    off = DynamicRegimeSymbolicGate(pde, PATCH, norm.std.flatten(), use_regime=False, use_schedule=False)
    assert off.lam(age, 0.5) == 0.5
    ctx = StepContext(4, x, None, data["test"]["vel"][:, 3], None, False, N, W)
    assert torch.allclose(off.token_weights(base, ctx), torch.tensor(base).expand(3, N, 3))


def test_symbolic_physcache_composes_all_four_filters(model, norm, data, pde):
    f, v = data["train"]["fields"], data["train"]["vel"]
    mean, std = norm.mean.flatten(), norm.std.flatten()
    spec = SpectralDiagnosticFilter(32, 32).calibrate(f, mean, std)
    sdiag = PhysicalDiagnostics(pde, PATCH, std, pre_filter=spec).calibrate(f, v)
    proj = PhysicalProjectionFilter(32, 32).calibrate(f, mean, std)
    pol = PhysCache(sdiag, 0.5, (1 / 3, 1 / 3, 1 / 3), 0.5, name="Symbolic-PhysCache",
                    regime_gate=DynamicRegimeSymbolicGate(pde, PATCH, std).calibrate(f, v),
                    transport=UpstreamTransportSymbolicFilter(pde, PATCH), projection=proj)
    x, vel = data["test"]["fields"], data["test"]["vel"]
    budget = 2 * N + 40
    for sigma in (0.0, 0.03):
        res = run_rollout(model, norm, pol, x[:, :L], vel[:, :L], K, budget, W, wind_period=pde.period_frames,
                          noise_sigma=sigma, noise_seed=0)
        assert res.preds.shape == (3, K, 2, 32, 32) and torch.isfinite(res.preds).all()
        assert max(res.occupancy) == budget and max(res.candidates) <= budget + N
        assert (res.preds >= proj.lo - 1e-5).all() and (res.preds <= proj.hi + 1e-5).all()   # projected state
        meta = res.engine.meta
        t = L + K - 1
        for s in (t - 1, t):
            assert ((meta["time"] == s).sum(dim=1) == N).all()
        assert meta["phys"].min() >= 0 and meta["phys"].max() <= 1 and "pos" in meta


# --------------------------------------------------------------------------- #
# F. Evaluation metrics and the counterfactual oracle
# --------------------------------------------------------------------------- #
def test_metrics_vanish_for_a_perfect_forecast(data, pde, norm):
    f, v = data["test"]["fields"], data["test"]["vel"]
    truth = f[:, L:L + K]
    met = ev.rollout_metrics(truth, truth, f[:, L - 1], v[:, L:L + K], pde, norm)
    for k in ("mse_h", "mae", "e_grad", "spec_err", "spec_hf", "spec_hf_signed", "mass_drift", "var_drift"):
        assert float(met[k].abs().max()) < 1e-6, k
    assert met["mse_h"].shape == (3, K)
    assert float(met["e_pde"].mean()) == pytest.approx(ev.truth_residual(truth, f[:, L - 1], v[:, L:L + K], pde, norm), rel=1e-5)
    shifted = truth + 0.5 * norm.std
    met = ev.rollout_metrics(shifted, truth, f[:, L - 1], v[:, L:L + K], pde, norm)
    assert ev.pooled_rmse(met["mse_h"]) == pytest.approx(0.5, rel=1e-4)
    assert float(met["mass_drift"].mean()) == pytest.approx(0.5, rel=1e-4)
    assert float(met["e_grad"].abs().max()) < 1e-8                           # a constant offset has no gradient error
    assert ev.relative_degradation(0.33, 0.30) == pytest.approx(10.0)        # Eq. 65
    assert ev.memory_reduction(384, 1536) == pytest.approx(75.0)             # Eq. 68


def test_radial_spectrum_bins_and_parseval():
    y, x = torch.meshgrid(torch.arange(32.0), torch.arange(32.0), indexing="ij")
    f = torch.cos(2 * math.pi * 3 * x / 32) + 0.5 * torch.sin(2 * math.pi * 5 * y / 32)
    s = ev.radial_spectrum(f)
    assert s.shape == (17,)
    assert float(s[3]) == pytest.approx(0.5, rel=1e-5) and float(s[5]) == pytest.approx(0.125, rel=1e-5)
    assert float(s.sum()) == pytest.approx(float(f.pow(2).mean()), rel=1e-5)
    assert ev.radial_spectrum(torch.randn(2, 4, 2, 32, 32)).shape == (2, 4, 2, 17)


def test_spectral_error_is_sensitive_to_small_scale_noise(data, pde, norm):
    f, v = data["test"]["fields"], data["test"]["vel"]
    truth = f[:, L:L + K]
    noisy = truth + 0.05 * torch.randn_like(truth) * norm.std
    met = ev.rollout_metrics(noisy, truth, f[:, L - 1], v[:, L:L + K], pde, norm)
    assert float(met["spec_hf"].mean()) > 0.5 and float(met["spec_err"].mean()) > 0
    assert float(met["spec_hf_signed"].mean()) > 0.5                       # white noise adds small-scale energy
    assert float(met["e_pde"].mean()) > 10 * ev.truth_residual(truth, f[:, L - 1], v[:, L:L + K], pde, norm)


def test_evaluate_policy_and_latency_report(model, norm, data, diag, pde):
    e = ev.evaluate_policy(model, norm, PhysCache(diag, 0.5), data["test"], pde, L, K, 2 * N + 32, W)
    assert e["tokens_final"] == 2 * N + 32 and e["tokens_max_transient"] == 3 * N + 32
    assert e["kv_bytes_peak"] == 2 * model.cfg.n_layers * (2 * N + 32) * model.cfg.d_model * 4
    assert len(e["rmse_h"]) == K and e["rmse"] > 0
    full = ev.evaluate_policy(model, norm, FullCache(), data["test"], pde, L, K, None, W)
    assert ev.memory_reduction(e["kv_bytes_peak"], full["kv_bytes_peak"]) == pytest.approx(100 * (1 - (2 * N + 32) / N_FULL))
    threads = torch.get_num_threads()
    lat = ev.measure_latency(model, norm, SlidingWindow(), data["test"], pde, L, K, 2 * N, W, repeats=2, warmup=0)
    assert lat["step_ms"] > 0 and lat["throughput_fields_per_s"] > 0 and lat["rollout_ms"] > lat["context_ms"]
    assert torch.get_num_threads() == threads                             # thread setting is restored


def test_paired_bootstrap_and_rank_agreement():
    torch.manual_seed(0)
    a = torch.rand(12, 5)
    res = ev.paired_bootstrap(a, a + 0.1, n_boot=300, stat="rmse")
    assert res["diff"] < 0 and res["hi"] < 0 and res["frac_a_lt_b"] == 1.0
    res = ev.paired_bootstrap(torch.ones(8), torch.zeros(8), n_boot=100, stat="mean")
    assert res["diff"] == pytest.approx(1.0) and res["lo"] == pytest.approx(1.0)
    x = np.arange(50.0)
    perfect = ev.rank_agreement(x, 3 * x + 1)
    assert perfect["spearman"] == pytest.approx(1.0) and perfect["kendall"] == pytest.approx(1.0)
    assert perfect["p_at_k"] == 1.0 and perfect["k"] == 5
    rev = ev.rank_agreement(x, -x)
    assert rev["spearman"] == pytest.approx(-1.0) and rev["p_at_k"] == 0.0
    assert math.isnan(ev.rank_agreement(np.ones(10), x[:10])["spearman"])


def test_stratified_sampling_and_group_labels():
    gen = torch.Generator().manual_seed(0)
    time = torch.arange(1, 5).repeat_interleave(64)
    p, a = torch.rand(256), torch.rand(256)
    eligible = time <= 2
    sample = ev.stratified_token_sample(time, p, a, eligible, 0.5, 0.5, 3, gen)
    assert len(sample) == 2 * 4 * 3 and all(bool(eligible[i]) for i in sample) and len(set(sample)) == len(sample)
    for s in (1, 2):
        for hp in (False, True):
            for ha in (False, True):
                cell = [i for i in sample if time[i] == s and (p[i] >= 0.5) == hp and (a[i] >= 0.5) == ha]
                assert len(cell) == 3
    assert ev.stratified_token_sample(time, p, a, eligible, 0.5, 0.5, None, gen) == list(range(128))
    labels = ev.group_labels(0.5, 0.5, np.array([0.9, 0.9, 0.1, 0.1]), np.array([0.9, 0.1, 0.9, 0.1]))
    assert labels.tolist() == ["HH", "HL", "LH", "LL"]


def test_counterfactual_oracle_importance(model, norm, data, diag, pde):
    m64 = ev.double_model(model)
    assert m64.pos_space.dtype == torch.float64 and model.pos_space.dtype == torch.float32
    x = data["test"]["fields"][:1].double()
    v = data["test"]["vel"][:1].double()
    truth = x[0, L:L + K]
    ref, first = ev.decision_state(m64, norm, PhysCache(diag, 0.5, always_score=True), x[:, :L], v[:, :L])
    assert ref.t == L and ref.cache.n_tokens == L * N and ref.meta["phys"].shape == (1, L * N)
    block1 = list(range(N))                                       # all tokens of the first temporal block
    sets = [[], [5], [N + 9], block1, [5]]
    losses = ev.counterfactual_losses(m64, norm, ref, first, truth, sets, v[:, :L], pde.period_frames, chunk=3)
    assert losses.shape == (5, K) and losses.dtype == torch.float64
    # the reference equals an ordinary full-cache rollout
    plain = run_rollout(m64, norm, FullCache(), x[:, :L], v[:, :L], K, None, W, wind_period=pde.period_frames)
    ref_mse = (norm.encode(plain.preds[0].double()) - norm.encode(truth)).pow(2).mean(dim=(1, 2, 3))
    assert torch.allclose(losses[0], ref_mse, atol=1e-10)
    # the first forecast is produced before the removal -> identical for every counterfactual
    assert torch.allclose(losses[:, 0], losses[0, 0].expand(5), atol=1e-12)
    assert torch.equal(losses[1], losses[4])                      # deterministic, independent of the chunking
    imp = ev.oracle_from_losses(losses[1:], losses[0], horizons=(2, K))
    assert imp[K].shape == (4,) and float(imp[K][2].abs()) > float(imp[K][0].abs()) > 0   # a block matters more than a token
    assert float(ev.oracle_from_losses(losses[:1], losses[0], (K,))[K].abs()) == 0.0
    # masking a token set == physically evicting it from the cache at decision time
    eng = RolloutEngine(m64, norm, FullCache(), None, W)
    for t in range(L):
        pred = eng.feed(x[:, t], v[:, t])
    keep = torch.arange(N, L * N).view(1, -1)
    eng.cache = eng.cache.gather(keep)
    eng.meta = {k: val[:, N:] for k, val in eng.meta.items()}
    errs = [(norm.encode(pred) - norm.encode(truth[0])).pow(2).mean()]
    for j in range(1, K):
        pred = eng.feed(pred, forecast_wind(v[:, :L], L + j, pde.period_frames), True)
        errs.append((norm.encode(pred) - norm.encode(truth[j])).pow(2).mean())
    assert torch.allclose(losses[3], torch.stack(errs), atol=1e-10)
