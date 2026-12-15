"""Fast CPU unit tests for osj_bimanual_v2 (no GPU / MuJoCo / robosuite / network).

Run:  python -m pytest -q test_osj_bimanual_v2.py     (or:  python test_osj_bimanual_v2.py)
"""

import inspect
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import osj_bimanual_v2 as m  # noqa: E402

DEV = torch.device("cpu")
TEST_COORDS = [(-0.14, -0.14), (0.14, -0.16)]
TEST_YANK = np.array([0.045, 0.040, 0.095])


def synth_pool(n_demo: int = 4, length: int = 40, seed: int = 0) -> m.DemoPool:
    rng = np.random.RandomState(seed)
    eps = []
    kinds = list(m.KIND_NAMES)
    for i in range(n_demo):
        eps.append({
            "av": rng.randint(0, 255, (length, 3, 128, 128), dtype=np.uint8),
            "w0": rng.randint(0, 255, (length, 3, 128, 128), dtype=np.uint8),
            "w1": rng.randint(0, 255, (length, 3, 128, 128), dtype=np.uint8),
            "pr": rng.randn(length, 10).astype(np.float32),
            "act": rng.uniform(-1, 1, (length, 14)).astype(np.float32),
            "kind": kinds[i % 4], "seed": 1000 + i, "meta": {},
        })
    return m.pool_from_episodes(eps)


@pytest.fixture(scope="module")
def pool():
    return synth_pool()


# ---------------------------------------------------------------- 1. forward/backward for each arm
@pytest.mark.parametrize("arm", ["B0", "XP", "XPK", "XPR", "XPKRY"])
def test_arm_trains_two_steps_finite(arm, pool):
    cfg = m.ARMS[arm]
    torch.manual_seed(0)
    model, pm, ps, hist = m.train_model(
        pool, cfg, steps=2, batch=4, device=DEV, seed=0, pretrained=False, burnin_max=3, log_every=10**9,
        log=lambda s: None,
    )
    assert len(hist) == 2
    for h in hist:
        assert np.isfinite(h["loss"]) and np.isfinite(h["grad_norm"]), (arm, h)
    for n, p in model.named_parameters():
        assert torch.isfinite(p).all(), f"{arm}: non-finite param {n}"
    # closed loop API: batch-1, [B,4,14] in [-1,1]
    g = torch.Generator().manual_seed(1)
    av, w0, w1 = (torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, generator=g) for _ in range(3))
    pr = torch.randn(1, 10, generator=g)
    model.reset_state()
    a = model.act_closed_loop(av, w0, w1, pr, torch.zeros(1, 56))
    assert a.shape == (1, 4, 14) and torch.isfinite(a).all() and a.abs().max() <= 1.0
    # batched too
    model.reset_state()
    a4 = model.act_closed_loop(av.repeat(3, 1, 1, 1), w0.repeat(3, 1, 1, 1), w1.repeat(3, 1, 1, 1), pr.repeat(3, 1), torch.zeros(3, 56))
    assert a4.shape == (3, 4, 14)


def test_training_batch_shapes_and_chunk_dim(pool):
    cfg = m.ARMS["XPKRY"]
    D = m.DeviceDemos(pool, DEV, pool.pr.mean(0), pool.pr.std(0) + 1e-4)
    model = m.build_model(cfg, pretrained=False)
    bt = m.sample_batch(D, cfg, 4, 7, burnin_max=3, model=model)
    assert bt["av"].shape == (4, 7, 3, 128, 128)
    assert bt["ac"].shape == (4, 7, 56) and bt["pv"].shape == (4, 7, 56)


# ---------------------------------------------------------------- 2. recurrent state / reset / API
def test_recurrent_q_reset_and_determinism():
    model = m.build_model(m.ARMS["XPK"], pretrained=False).eval()
    g = torch.Generator().manual_seed(3)

    def obs(i):
        gg = torch.Generator().manual_seed(100 + i)
        return (
            torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, generator=gg),
            torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, generator=gg),
            torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, generator=gg),
            torch.randn(1, 10, generator=gg),
        )

    z = torch.zeros(1, 56)
    pa = torch.rand(1, 56, generator=g) * 0.5 + 0.1
    model.reset_state()
    assert model._q is None
    a0 = model.act_closed_loop(*obs(0), z)
    q0 = model._q.clone()
    assert q0.shape == (1, model.tok_dim)
    a1 = model.act_closed_loop(*obs(1), pa)
    q1 = model._q.clone()
    assert not torch.allclose(q0, q1), "q_t must evolve across plan steps"
    # explicit reset -> replaying the first obs reproduces the first action and q exactly
    model.reset_state()
    assert model._q is None
    a0b = model.act_closed_loop(*obs(0), z)
    assert torch.allclose(a0, a0b, atol=1e-6) and torch.allclose(q0, model._q, atol=1e-6)
    # implicit reset: all-zero prev_action (episode start) re-initialises q without reset_state()
    model.act_closed_loop(*obs(1), pa)
    a0c = model.act_closed_loop(*obs(0), z)
    assert torch.allclose(a0, a0c, atol=1e-6), "zero prev_action must act as an episode boundary"
    # state at step 2 depends on history (lock is genuinely recurrent)
    model.reset_state()
    model.act_closed_loop(*obs(5), z)
    a1_other = model.act_closed_loop(*obs(1), pa)
    assert not torch.allclose(a1, a1_other, atol=1e-6)
    # stateless baseline keeps the same API
    base = m.build_model(m.ARMS["B0"], pretrained=False).eval()
    base.reset_state()
    assert base.act_closed_loop(*obs(0), z).shape == (1, 4, 14)


def test_burn_in_masking_matches_unmasked_prefix():
    """Masked (invalid) leading steps are held, so burn-in over [pad, x0, x1] == burn-in over [x0, x1]."""
    model = m.build_model(m.ARMS["XPK"], pretrained=False).eval()
    g = torch.Generator().manual_seed(7)
    mk = lambda n: torch.randint(0, 255, (1, n, 3, 128, 128), dtype=torch.uint8, generator=g)  # noqa: E731
    av, w0, w1 = mk(2), mk(2), mk(2)
    pr = torch.randn(1, 2, 10, generator=g)
    s_a = model.burn_in(av, w0, w1, pr, torch.ones(1, 2, dtype=torch.bool))
    pad = lambda x: torch.cat([x[:, :1], x], 1)  # noqa: E731
    s_b = model.burn_in(pad(av), pad(w0), pad(w1), pad(pr), torch.tensor([[False, True, True]]))
    assert torch.allclose(s_a["q"], s_b["q"], atol=1e-5)
    assert bool(s_a["has_prev"][0]) and bool(s_b["has_prev"][0])


# ---------------------------------------------------------------- 3/4. clutter + perturbation generators
def _near(p, q, tol=1e-9):
    return abs(p[0] - q[0]) <= tol and abs(p[1] - q[1]) <= tol


def test_clutter_never_emits_test_layout_and_respects_constraints():
    counts, identical, varied = set(), 0, 0
    for seed in range(4000):
        rng = np.random.RandomState(seed)
        bx, by = rng.uniform(-0.07, 0.07), rng.uniform(-0.19, -0.11)
        lay = m.sample_clutter_layout(rng, bx, by)
        n = lay["n"]
        counts.add(n)
        assert 1 <= n <= 3 and len(lay["pos"]) == n and len(lay["rgb"]) == n
        identical += lay["identical"]
        varied += (not lay["identical"])
        for (x, y) in lay["pos"]:
            for tc in TEST_COORDS:
                assert not _near((x, y), tc, 1e-9), f"emitted a test coordinate at seed {seed}"
            assert abs(x) >= abs(bx) + m.CENTER_MARGIN - 1e-9, "target must stay the most central block"
            assert m._box_gap(x - bx, y - by) >= m.CLEAR_GAP - 1e-9, "distractor too close to target"
            assert m.CLUTTER_X[0] <= x <= m.CLUTTER_X[1] and m.CLUTTER_Y[0] <= y <= m.CLUTTER_Y[1]
        # exact test layout (as a set) never reproduced
        tset = {tuple(np.round(t, 6)) for t in TEST_COORDS}
        assert {tuple(np.round(p, 6)) for p in lay["pos"]} != tset
        if lay["identical"]:
            assert all(c == m.TARGET_RGB for c in lay["rgb"])
    assert counts == {1, 2, 3}
    assert identical > 0 and varied > 0


def test_clutter_forced_counts_and_np_random_api():
    for n in (1, 2, 3):
        lay = m.sample_clutter_layout(np.random, 0.0, -0.15, n=n)
        assert lay["n"] == n


def test_perturbation_never_equals_locked_yank_and_source_has_no_test_literals():
    steps = set()
    for seed in range(3000):
        step, delta = m.sample_perturbation(np.random.RandomState(seed))
        steps.add(step)
        assert 6 <= step <= 19
        assert not np.allclose(delta, TEST_YANK, atol=1e-9)
        assert -0.09 <= delta[0] <= 0.09 and 0.0 <= delta[1] <= 0.09 and 0.06 <= delta[2] <= 0.13
    assert len(steps) > 5
    for fn in (m.sample_clutter_layout, m.sample_perturbation, m._box_gap):
        src = inspect.getsource(fn)
        for lit in ("0.14", "0.16", "0.045, 0.040", "0.095", "LOCKED"):
            assert lit not in src, f"{fn.__name__} source contains test literal {lit!r}"
    assert not any(c in m.CLUTTER_PALETTE for c in m.LOCKED_DISTRACTOR_RGBA)


def test_locked_constants_match_baseline_and_demo_seeds_disjoint():
    assert m.LOCKED_YANK == (0.045, 0.040, 0.095) and m.LOCKED_YANK_STEP == 12
    assert m.LOCKED_DISTRACTOR_XY == ((-0.14, -0.14), (0.14, -0.16))
    assert m.LOCKED_EVAL_SEED0 == 200 and m.LOCKED_EVAL_N == 30
    for base in m.SEED_BASE.values():  # collection uses base .. base+max(40, need*8) attempts
        assert base > m.LOCKED_EVAL_SEED0 + m.LOCKED_EVAL_N + 500


# ---------------------------------------------------------------- 5. SADL strictly FP32
def test_sadl_runs_fp32_under_bf16_autocast():
    torch.manual_seed(0)
    sadl = m.OfficialSADLRegularizer(0.06, 0.06)
    sadl_roll = m.OfficialSADLRegularizer(0.06, 0.06)
    h = torch.randn(6, 5, 256)
    z = torch.randn(6, 5, 256)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        l1 = sadl(h.bfloat16(), z.bfloat16())["loss"]
        l2 = sadl_roll(torch.randn(6, 4, 256).bfloat16(), torch.randn(6, 4, 256).bfloat16())["loss"]
        # a bf16 matmul inside the autocast region really is bf16 (so the guard is meaningful)
        assert (torch.randn(4, 4) @ torch.randn(4, 4)).dtype == torch.bfloat16
    for l in (l1, l2):
        assert l.dtype == torch.float32 and torch.isfinite(l)
    src = inspect.getsource(m.OfficialSADLRegularizer.forward)
    assert "enabled=False" in src


def test_rollout_loss_uses_separate_sadl_instance(pool):
    cfg = m.ARMS["XPR"]
    model = m.build_model(cfg, pretrained=False)
    sadl, sadl_roll = m.OfficialSADLRegularizer(0.06, 0.06), m.OfficialSADLRegularizer(0.06, 0.06)
    assert sadl is not sadl_roll and sadl.ccm is not sadl_roll.ccm
    D = m.DeviceDemos(pool, DEV, pool.pr.mean(0), pool.pr.std(0) + 1e-4)
    bt = m.sample_batch(D, cfg, 4, 7, model=model)
    loss, st = m.compute_loss(model, sadl, sadl_roll, bt, cfg, 0, 10)
    assert {"roll", "roll_sadl", "roll_tan"} <= set(st) and torch.isfinite(loss)


# ---------------------------------------------------------------- 6. presets, selection, IO, latency helper
def test_arm_presets():
    assert m.ARMS["B0"].steps == 750
    for k, c in m.ARMS.items():
        if k != "B0":
            assert c.steps == 2000
    assert not m.ARMS["B0"].spatial and not m.ARMS["X"].spatial
    assert m.ARMS["XP"].spatial and not m.ARMS["XP"].lock and not m.ARMS["XP"].roll
    assert m.ARMS["XPK"].lock and not m.ARMS["XPK"].roll
    assert m.ARMS["XPR"].roll and not m.ARMS["XPR"].lock
    assert m.ARMS["XPKR"].lock and m.ARMS["XPKR"].roll
    assert m.ARMS["XPKY"].mix == "y" and m.ARMS["XPKY"].lock and not m.ARMS["XPKY"].roll
    assert m.ARMS["XPKRY"].mix == "y" and m.ARMS["XPKRY"].lock and m.ARMS["XPKRY"].roll
    for mix, cnt in m.MIX_COUNTS.items():
        if mix in ("clean96", "x", "y"):
            assert sum(cnt.values()) == 96
    assert sum(m.MIX_COUNTS["clean28"].values()) == 28
    assert m.MIX_COUNTS["y"]["clean_perturb"] + m.MIX_COUNTS["y"]["clutter_perturb"] == 24


def test_demo_selection():
    kind = np.array(["clean"] * 96 + ["clutter"] * 48 + ["clean_perturb"] * 12 + ["clutter_perturb"] * 12)
    assert m.select_demo_indices(kind, "clean28") == list(range(28))
    assert m.select_demo_indices(kind, "clean96") == list(range(96))
    x = m.select_demo_indices(kind, "x")
    assert len(x) == 96 and x[:48] == list(range(48)) and x[48:] == list(range(96, 144))
    y = m.select_demo_indices(kind, "y")
    assert len(y) == 96 and sum(kind[i] == "clean_perturb" for i in y) == 12 and sum(kind[i] == "clutter_perturb" for i in y) == 12
    small = np.array(["clean"] * 48 + ["clutter"] * 48 + ["clean_perturb"] * 12 + ["clutter_perturb"] * 12)
    with pytest.raises(ValueError, match="--n-clean 96"):
        m.select_demo_indices(small, "clean96")


def test_bundle_roundtrip_and_subset(pool):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "pool.npz")
        m.save_bundle(pool, p)
        q = m.load_bundle(p)
    assert len(q) == len(pool) and (q.av == pool.av).all() and (q.offsets == pool.offsets).all()
    assert list(q.kind) == list(pool.kind) and (q.seed == pool.seed).all()
    for k in ("av", "w0", "w1", "pr", "act", "kind", "seed"):
        assert hasattr(q, k)
    s = q.subset([2, 0])
    assert len(s) == 2 and s.av.shape[0] == int(s.offsets[-1]) and (s.seed == np.array([1002, 1000])).all()


def test_latency_stats_and_effective_rank():
    st = m.latency_stats(list(np.linspace(1.0, 5.0, 101)))
    assert abs(st["p50"] - 3.0) < 1e-9 and st["max"] == 5.0 and st["p99"] <= st["max"] and st["n"] == 101
    assert m.latency_stats([])["p50"] is None
    z = torch.randn(256, 32)
    assert m.effective_rank(z) > 25
    assert m.effective_rank(torch.randn(256, 1) @ torch.randn(1, 32)) < 1.5


def test_bench_latency_runs_on_cpu():
    model = m.build_model(m.ARMS["XPKRY"], pretrained=False).eval()
    st = m.bench_latency(model, DEV, n=3)
    assert st["n"] == 3 and st["p99"] is not None and st["budget_ms"] == 6.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q", "-x"]))
