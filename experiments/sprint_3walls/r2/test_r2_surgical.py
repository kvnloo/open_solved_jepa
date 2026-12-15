"""Fast CPU unit tests for the Round-2 surgical scripts (no GPU / MuJoCo / LIBERO / network / SigLIP).

Run from code/r2:   python -m pytest -q test_r2_surgical.py
"""

from __future__ import annotations

import inspect
import py_compile
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import r2_common as C  # noqa: E402
import r2_wall1_frozen_gru as W1  # noqa: E402
import r2_wall2_motor_sidecar as W2  # noqa: E402
import r2_wall3_bimanual_staged as W3  # noqa: E402

torch.manual_seed(0)


# ---------------------------------------------------------------- compile
@pytest.mark.parametrize("f", ["r2_common.py", "r2_wall1_frozen_gru.py", "r2_wall2_motor_sidecar.py", "r2_wall3_bimanual_staged.py"])
def test_py_compile(f):
    py_compile.compile(str(HERE / f), doraise=True)


# ---------------------------------------------------------------- wall 1
def _head(n=0):
    return W1.ResidualGRUHead(torch.ones(6) * 0.5)


def test_w1_residual_zero_equivalence():
    h = _head()
    x = torch.randn(7, W1.FEAT_DIM); ab = torch.rand(7, 5, 7) * 2 - 1
    worst = W1.verify_zero_equivalence(h, ab, x, tol=1e-6)
    assert worst < 1e-6
    # gripper dim untouched even after the head is perturbed
    nn.init.normal_(h.out.weight, std=0.5)
    d, _, _ = h.step(x, h.init_hidden(7, x.device))
    a = W1.ResidualGRUHead.compose(ab, d)
    assert torch.equal(a[..., 6], ab[..., 6])


def _ep(L, feat=W1.FEAT_DIM):
    x = torch.zeros(L, feat); x[:, 0] = torch.arange(L).float()
    return {"L": L, "x": x, "a_base": torch.zeros(L, 5, 7), "tgt": torch.zeros(L, 5, 7)}


def test_w1_exact_5tick_cadence_vs_coarse():
    eps = [_ep(200)]
    rng = np.random.default_rng(0)
    for _ in range(20):
        X, _, _, M = W1.sample_arm_batch("A", eps, 1, rng, "cpu")
        t = X[0, :, 0][M[0] > 0]
        assert torch.all((t[1:] - t[:-1]) == 5), "arm A must advance exactly 5 ticks per recurrent update"
        assert len(t) >= 30, "arm A must cover the full horizon (not <=8 updates)"
        X, _, _, M = W1.sample_arm_batch("C", eps, 1, rng, "cpu")
        t = X[0, :, 0][M[0] > 0]
        assert len(t) <= 8
        if len(t) > 1:
            assert set(((t[1:] - t[:-1]).int().tolist())) <= {10, 15, 20, 30}


def test_w1_finite_grads_and_hidden_carry():
    h = _head()
    eps = []
    for _ in range(3):
        e = _ep(60); e["x"][:, 1:] = torch.randn(60, W1.FEAT_DIM - 1); e["tgt"] = torch.rand(60, 5, 7) - 0.5
        eps.append(e)
    for arm in ("A", "C"):
        h = _head()
        log = W1.train_arm(arm, h, eps, steps=3, B=4, lr=1e-3, device="cpu", seed=0, tbptt=8, log_every=1)
        assert np.isfinite(log["final_loss"])
        assert all(torch.isfinite(p).all() for p in h.parameters())
    # raw grads finite and reach the zero-init output layer
    h = _head(); x = torch.randn(4, W1.FEAT_DIM); hid = h.init_hidden(4, x.device)
    d, hid, _ = h.step(x, hid); d2, hid, _ = h.step(x, hid)
    (W1.ResidualGRUHead.compose(torch.zeros(4, 5, 7), d2)[..., :6] - 0.3).pow(2).sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in h.parameters())
    assert h.out.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------- wall 2
def _side(arm, trained=True):
    s = W2.MotorSidecar(arm, torch.randn(768, 6), torch.randn(768), torch.ones(6) * 0.3)
    if trained:  # emulate non-zero learned weights (zero-init heads would make every residual vanish)
        for n_, p_ in s.named_parameters():
            if n_.startswith(("out.", "v_net.2")):
                nn.init.normal_(p_, std=0.3)
    return s


def _inputs(B=3):
    z = torch.randn(B, 256); e_neut = torch.randn(B, 768); r = torch.randn(B, 768) * 0.2
    return z, e_neut + r, e_neut, r, torch.rand(B, 5, 7) * 0.2 - 0.1


@pytest.mark.parametrize("arm", ["D2", "D3"])
def test_w2_exact_oddness(arm):
    s = _side(arm).eval()
    z, e, en, r, ab = _inputs()
    with torch.no_grad():
        _, aux = s(z, e, en, ab)
        _, aux_m = s(z, en - r, en, ab)  # r_verb -> -r_verb  =>  c_dir -> -c_dir
    assert torch.allclose(aux["c_dir"], -aux_m["c_dir"], atol=1e-6)
    assert torch.allclose(aux["odd"], -aux_m["odd"], atol=1e-6), "a_odd(x,-m) must equal -a_odd(x,m)"
    assert aux["odd"].abs().max() > 0  # non-trivial


def test_w2_pure_algebra_oddness_and_even_invariance():
    U = W2.orthonormal(torch.eye(6) + 0.3 * torch.randn(6, 6))
    c = torch.randn(4, 6); v = torch.randn(4, 5, 6); a = torch.randn(4, 5, 6); sp = torch.rand(4, 1) + 0.5
    _, ev1, od1 = W2.motor_compose(a, v, sp, U, W2.axis_code(c))
    _, ev2, od2 = W2.motor_compose(a, v, sp, U, W2.axis_code(-c))
    assert torch.allclose(od1, -od2, atol=1e-6) and torch.allclose(ev1, ev2, atol=1e-6)
    assert torch.allclose(U.T @ U, torch.eye(6), atol=1e-5)


def test_w2_speed_monotone_in_tempo():
    s = _side("D3").eval()
    z, e, en, r, ab = _inputs(1)
    ab = ab * 0.1
    e, en = e * 0.001, en * 0.001  # keep c_tempo near 0 so tanh is not saturated
    wt = s.w_tempo / s.w_tempo.norm() ** 2
    lr, nrm = [], []
    with torch.no_grad():
        for t in torch.linspace(-0.6, 0.6, 9):
            a, aux = s(z, e + t * wt, en + t * wt, ab)  # same r_verb, c_tempo shifts by t
            lr.append(float(aux["log_rho"])); nrm.append(float(a[..., :6].norm()))
    assert all(b > a for a, b in zip(lr, lr[1:])), lr
    assert all(b >= a - 1e-7 for a, b in zip(nrm, nrm[1:])), nrm


class _FakeBase(nn.Module):
    def __init__(self):
        super().__init__()
        self.tangent_head_l = nn.Linear(256 + 768, 256); self.action_encoder = nn.Linear(35, 64)
        self.actor = nn.Linear(256 * 2 + 64, 35)
        self.bn = nn.BatchNorm1d(4)

    def tangent_head(self, z, e, detach_state=True):
        return self.tangent_head_l(torch.cat([z, e], -1)), None

    class _IA:
        pass

    @property
    def intent_actor(self):
        outer = self

        class A:
            @staticmethod
            def action_mean(z, m, pe):
                return torch.tanh(outer.actor(torch.cat([z, m, pe], -1)))
        return A


def _fake_cache(n_task=3, n=64):
    eps = []
    for g in range(n_task):
        eps.append({"gid": g, "split": "train", "z": torch.randn(n, 256), "prev": torch.zeros(n, 35),
                    "tgt": torch.rand(n, 3, 5, 7) * 0.6 - 0.3})
    return {"eps": eps, "E": torch.randn(n_task, 5, 768), "EN": torch.randn(n_task, 5, 768)}


@pytest.mark.parametrize("arm", ["D1", "D2", "D3"])
def test_w2_frozen_base_invariance(arm):
    base = C.freeze(_FakeBase())
    fp0 = C.state_fingerprint(base)
    cache = _fake_cache()
    side = _side(arm)
    assert not any(p.requires_grad for p in base.parameters())
    base_ids = {id(p) for p in base.parameters()}
    assert not any(id(p) in base_ids for p in side.parameters())
    W2.train_arm(arm, base, side, cache, torch.device("cpu"), steps=4, B=16, lr=1e-2, seed=0)
    assert C.state_fingerprint(base) == fp0, "BASE changed during sidecar training"
    z = torch.randn(2, 256); e = torch.randn(2, 768)
    a_b, _ = W2.base_actions(base, z, torch.zeros(2, 35), e)
    a, _ = side(z, e, torch.randn(2, 768), a_b)
    assert torch.equal(a[..., 6], a_b[..., 6]), "gripper must stay on BASE"


def test_w2_d1_zero_init_equals_base():
    s = _side("D1", trained=False).eval(); z, e, en, r, ab = _inputs()
    with torch.no_grad():
        a, _ = s(z, e, en, ab)
    assert torch.allclose(a, ab.clamp(-1, 1), atol=1e-7)


def test_w2_zero_unseen_adverb_leakage():
    train_texts = ["put the bowl on the plate"] + [p + "put the bowl on the plate" for p in W2.VARIANTS[1:]]
    C.assert_no_test_leakage(train_texts, extra_forbidden=["turn off the stove"])
    for adv in C.UNSEEN_ADVERBS:
        with pytest.raises(AssertionError):
            C.assert_no_test_leakage([f"{adv} put the bowl"])
    with pytest.raises(AssertionError):
        C.assert_no_test_leakage(["turn off the stove"], extra_forbidden=["Turn off the stove"])
    assert set(C.SEEN_SLOW_PREFIXES + C.SEEN_FAST_PREFIXES) == set(W2.VARIANTS[1:])
    src = inspect.getsource(W2.train_arm) + inspect.getsource(W2.build_cache)
    for adv in C.UNSEEN_ADVERBS:
        assert adv not in src.lower().replace("unseen_adverbs", "")


# ---------------------------------------------------------------- wall 3
def test_w3_phase_switch_hysteresis_and_dwell():
    sw = W3.PhaseSwitch(lo=0.04, hi=0.06, miss=0.01, min_dwell=2)
    seq = [0.08, 0.08, 0.05, 0.055, 0.05, 0.045, 0.08]  # dithering inside the band never flips
    assert [sw.update(g) for g in seq[:5]] == [W3.APPROACH] * 5
    sw.reset()
    out = [sw.update(g) for g in [0.08, 0.08, 0.03, 0.03, 0.05, 0.055, 0.03, 0.07, 0.07]]
    assert out[:3] == [W3.APPROACH, W3.APPROACH, W3.HOLD]
    assert out[4] == W3.HOLD and out[5] == W3.HOLD  # inside the band: stay in HOLD
    assert out[-1] == W3.APPROACH  # clear re-open
    sw.reset(); sw.dwell = 0
    assert sw.update(0.03) == W3.APPROACH  # min dwell blocks a 1-plan flip
    sw.reset()
    for g in [0.08, 0.08, 0.03, 0.03]:
        sw.update(g)
    assert sw.update(0.005) in (W3.HOLD, W3.APPROACH)
    sw.reset()
    thr = W3.fit_phase_thresholds(np.concatenate([np.random.RandomState(0).normal(0.08, .003, 300), np.random.RandomState(1).normal(0.03, .003, 300)]))
    assert thr["lo"] < thr["otsu"] < thr["hi"] and 0.03 < thr["otsu"] < 0.08


def test_w3_no_privileged_state_in_policy_source():
    src = "".join(inspect.getsource(o) for o in (W3.StagedPolicy, W3.PhaseSwitch, W3.fit_phase_thresholds, W3.functional_plan))
    for tok in ("body_xpos", "red_block", "sim.data", "get_joint_qpos", "distractors", "_eef0_xpos", "_eef1_xpos", "env."):
        assert tok not in src, f"privileged token {tok!r} in staged policy"


def test_w3_n168_mix_counts():
    kinds = np.array(["clean"] * 96 + ["clutter"] * 48 + ["clean_perturb"] * 12 + ["clutter_perturb"] * 12)
    np.random.RandomState(0).shuffle(kinds)
    idx = W3.m.select_demo_indices(kinds, "all168")
    assert len(idx) == 168 and len(set(idx)) == 168
    sel = kinds[idx]
    assert (sel == "clean").sum() == 96 and (sel == "clutter").sum() == 48
    assert (sel == "clean_perturb").sum() + (sel == "clutter_perturb").sum() == 24  # recovery
    assert "XPKRY_N168" in W3.m.ARMS and W3.m.ARMS["XPKRY_N168"].mix == "all168"


@pytest.fixture(scope="module")
def spatial_lock():
    return W3.m.TriCamBimanualSpatial(pretrained=False, use_lock=True).eval()


def _batch(seed):
    g = torch.Generator().manual_seed(seed)
    im = lambda: torch.randint(0, 255, (1, 3, 128, 128), dtype=torch.uint8, generator=g)  # noqa: E731
    return im(), im(), im(), torch.randn(1, 10, generator=g)


def test_w3_functional_step_matches_closed_loop(spatial_lock):
    mdl = spatial_lock; mdl.reset_state()
    q = torch.zeros(1, mdl.tok_dim); has = torch.zeros(1, dtype=torch.bool)
    prev = torch.zeros(1, 56)
    for i in range(3):
        av, w0, w1, pr = _batch(i)
        ref = mdl.act_closed_loop(av, w0, w1, pr, prev)
        with torch.inference_mode():
            out, q = W3.functional_plan(mdl, av, w0, w1, pr, prev, q, has)
        has = torch.ones_like(has)
        assert (ref - out).abs().max() < 1e-5, f"step {i}"
        prev = ref.reshape(1, -1).clone() + 0.01


def test_w3_staged_anchors_lock_in_hold(spatial_lock):
    mdl = spatial_lock; mdl.reset_state()
    pol = W3.StagedPolicy(mdl, np.zeros(10, np.float32), np.ones(10, np.float32), W3.PhaseSwitch(0.04, 0.06, -1e9, 1))
    prev = torch.zeros(1, 56)
    frozen = None
    for i, gap in enumerate([0.08, 0.08, 0.02, 0.02, 0.02]):
        av, w0, w1, pr = _batch(i)
        pr[0, 3], pr[0, 4] = gap, 0.0
        plan = pol.act_closed_loop(av, w0, w1, pr, prev)
        prev = plan.reshape(1, -1).clone() + 0.01
        if i == 2:
            frozen = pol.frozen_q.clone()
        if i >= 2:
            assert torch.equal(mdl._q, frozen), "lock must stay anchored during HOLD"
    assert pol.sw.trace[-1] == W3.HOLD and pol.cap is mdl.cap
    # pruned model is output-identical
    pr_m = W3.prune_for_inference(mdl); mdl.reset_state(); pr_m.reset_state()
    av, w0, w1, pr = _batch(9)
    z = torch.zeros(1, 56)
    assert (mdl.act_closed_loop(av, w0, w1, pr, z) - pr_m.act_closed_loop(av, w0, w1, pr, z)).abs().max() < 1e-6
    assert not hasattr(pr_m, "predictor")
