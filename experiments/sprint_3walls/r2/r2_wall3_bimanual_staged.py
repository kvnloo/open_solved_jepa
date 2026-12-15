#!/usr/bin/env python3
"""R2 Wall-3: bimanual handoff — observation-only staged lock (G1), N=168 training (G2), latency (L1/L2).

Modes
  staged     G1: wrap an XPKRY checkpoint with an observation-only PhaseSwitch (gripper-0 aperture, from the 10-D
             proprio the policy already receives).  APPROACH: lock runs normally.  HOLD: the recurrent lock state is
             anchored to its last APPROACH value so a block occluded / yanked / re-identified mid-carry cannot re-bind
             the lock to a distractor.  Locked-seed paired eval (BASE-unwrapped vs staged) on clean/midair_yank/clutter_2red.
  train_n168 G2: train XPKRY on ALL 168 pool demos (96 clean + 48 clutter + 12 clean_perturb + 12 clutter_perturb)
             then locked-seed eval.
  latency    L1/L2: end-to-end (numpy -> H2D -> compute -> D2H) p50/p95/p99 for raw FP32, pruned FP32 (predictor /
             pred_proj removed: unused at inference) and torch.compile(reduce-overhead) on an explicit-state functional step.
             Gate: p95 < 6 ms.  bf16 is NOT used by default.

No privileged simulator state is read by the policy: PhaseSwitch / StagedPolicy only see the normalised 10-D proprio.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_common import (  # noqa: E402
    LATENCY_P95_TARGET_MS, fetch_if_gcs, latency_stats, pick_device, seed_everything, setup_repo_imports, sync_to_gcs, write_json,
)

import numpy as np  # noqa: E402
import torch  # noqa: E402

setup_repo_imports()
import osj_bimanual_v2 as m  # noqa: E402

m.MIX_COUNTS["all168"] = {"clean": 96, "clutter": 48, "clean_perturb": 12, "clutter_perturb": 12}
m.ARMS["XPKRY_N168"] = m.ArmCfg("XPKRY_N168", "all168", steps=2500, spatial=True, lock=True, roll=True, recovery=True)

APPROACH, HOLD = 0, 1
DEFAULT_CKPT = "gs://kraj-gpu-credits-phase0/open-solved-jepa-sprint/bim_r1/XPKRY_s11/ckpt.pt"
DEFAULT_POOL = "gs://kraj-gpu-credits-phase0/open-solved-jepa-sprint/shared/bimanual_pool/pool.npz"


# ------------------------------------------------------------------------------------------------
# Observation-only phase switch
# ------------------------------------------------------------------------------------------------


def otsu_threshold(x: np.ndarray, bins: int = 64) -> float:
    h, edges = np.histogram(x, bins=bins)
    c = 0.5 * (edges[:-1] + edges[1:]); w = h.astype(np.float64)
    w0 = np.cumsum(w); w1 = w.sum() - w0
    mu0 = np.cumsum(w * c) / np.maximum(w0, 1e-9); mu1 = (np.sum(w * c) - np.cumsum(w * c)) / np.maximum(w1, 1e-9)
    between = w0 * w1 * (mu0 - mu1) ** 2
    return float(c[int(np.argmax(between))])


def fit_phase_thresholds(gaps: np.ndarray) -> dict[str, float]:
    """Fit hysteresis thresholds on gripper-0 aperture (qpos[3]-qpos[4]) from demo proprio ONLY (no sim state)."""
    thr = otsu_threshold(gaps)
    span = float(np.percentile(gaps, 95) - np.percentile(gaps, 5))
    closed = gaps[gaps < thr]
    miss = float(0.6 * np.median(closed)) if len(closed) else float("-inf")  # fully closed on nothing
    return {"lo": thr - 0.10 * span, "hi": thr + 0.10 * span, "miss": miss, "otsu": thr}


class PhaseSwitch:
    """Schmitt-trigger over a scalar aperture; min dwell (in plans) prevents chatter.  Observation-only."""

    def __init__(self, lo: float, hi: float, miss: float = float("-inf"), min_dwell: int = 2):
        assert lo < hi
        self.lo, self.hi, self.miss, self.min_dwell = lo, hi, miss, min_dwell
        self.reset()

    def reset(self) -> None:
        self.phase, self.dwell, self.trace = APPROACH, 0, []

    def update(self, gap: float) -> int:
        self.dwell += 1
        if self.dwell >= self.min_dwell:
            if self.phase == APPROACH and self.miss <= gap < self.lo:
                self.phase, self.dwell = HOLD, 0
            elif self.phase == HOLD and (gap > self.hi or gap < self.miss):
                self.phase, self.dwell = APPROACH, 0
        self.trace.append(self.phase)
        return self.phase


class StagedPolicy:
    """Wraps a Spatial+lock model.  Takes RAW 10-D proprio (use pr_mean=0, pr_std=1 in m.evaluate), normalises per-model."""

    def __init__(self, model, pr_mean: np.ndarray, pr_std: np.ndarray, switch: PhaseSwitch):
        self.model, self.sw = model, switch
        self._mean = torch.as_tensor(pr_mean, dtype=torch.float32)
        self._std = torch.as_tensor(pr_std, dtype=torch.float32)
        self.last_q = None
        self.frozen_q = None
        self.traces: list[list[int]] = []

    # ---- evaluate()/rollout interface ----
    @property
    def cap(self):
        return self.model.cap

    @cap.setter
    def cap(self, v):
        self.model.cap = v

    def eval(self):
        self.model.eval(); return self

    def reset_state(self) -> None:
        if self.sw.trace:
            self.traces.append(list(self.sw.trace))
        self.model.reset_state(); self.sw.reset(); self.last_q = self.frozen_q = None

    @torch.inference_mode()
    def act_closed_loop(self, av, w0, w1, pr, prev_a):
        fresh = bool(prev_a.abs().amax() == 0)
        if fresh:
            self.sw.reset(); self.last_q = self.frozen_q = None
        gap = float(pr[0, 3] - pr[0, 4])
        before = self.sw.phase
        phase = self.sw.update(gap)
        if phase == HOLD and before == APPROACH:
            self.frozen_q = self.last_q  # anchor = lock state at the end of the approach
        pr_n = (pr.float().cpu() - self._mean) / self._std
        mdl = self.model
        if phase == HOLD and self.frozen_q is not None:
            mdl._q = self.frozen_q
        plan = mdl.act_closed_loop(av, w0, w1, pr_n.to(pr.device), prev_a)
        if phase == HOLD and self.frozen_q is not None:
            mdl._q = self.frozen_q  # discard the drifted update
        else:
            self.last_q = None if mdl._q is None else mdl._q.clone()
        return plan


# ------------------------------------------------------------------------------------------------
# Explicit-state functional step (compile-friendly; mathematically identical to act_closed_loop)
# ------------------------------------------------------------------------------------------------


def functional_plan(model, av, w0, w1, pr, prev_a, q_prev, has_prev):
    fresh = prev_a.abs().amax(dim=-1) == 0
    tok, ctx, pe = model._enc_flat(av, w0, w1, pr)
    hp = has_prev & ~fresh
    qi = model.lock.init(tok, pe)
    qu = model.lock.update(q_prev, tok, pe)
    q = torch.where(hp[:, None], qu, qi)
    _, z, _ = model._slots_fuse(tok, ctx, pe, q, need_attn=False)
    mm = model.task_tangent(z.float())
    pa = model.action_encoder(prev_a[:, None, :].float())[:, 0]
    a = model.intent_actor.action_mean(z.float(), mm, pa)
    return a.view(-1, model.chunk_steps, 14).clamp(-1.0, 1.0), q


def prune_for_inference(model):
    """Deep copy without the world-model predictor (unused by act_closed_loop)."""
    mdl = copy.deepcopy(model)
    for name in ("predictor", "pred_proj"):
        if hasattr(mdl, name):
            delattr(mdl, name)
    return mdl.eval()


# ------------------------------------------------------------------------------------------------
# Latency
# ------------------------------------------------------------------------------------------------


def _synth_obs(rng: np.random.RandomState) -> dict[str, np.ndarray]:
    img = lambda: rng.randint(0, 255, (128, 128, 3), dtype=np.uint8)  # noqa: E731
    return {"agentview_image": img(), "robot0_eye_in_hand_image": img(), "robot1_eye_in_hand_image": img(),
            "robot0_eef_pos": rng.randn(3).astype(np.float32), "robot0_gripper_qpos": rng.randn(2).astype(np.float32),
            "robot1_eef_pos": rng.randn(3).astype(np.float32), "robot1_gripper_qpos": rng.randn(2).astype(np.float32)}


def bench_path(step_fn, device, n: int = 400, warm: int = 30) -> dict[str, Any]:
    rng = np.random.RandomState(0)
    obs = _synth_obs(rng); pa = rng.uniform(-1, 1, (1, 56)).astype(np.float32)
    ms = []
    for i in range(warm + n):
        m._sync(device); t0 = time.perf_counter()
        step_fn(obs, pa if i else np.zeros_like(pa))
        m._sync(device); dt = (time.perf_counter() - t0) * 1e3
        if i >= warm:
            ms.append(dt)
    st = latency_stats(ms)
    st["p95_lt_6ms"] = bool(st["p95"] is not None and st["p95"] < LATENCY_P95_TARGET_MS)
    return st


def latency_report(model, device, n: int, compile_: bool) -> dict[str, Any]:
    pm, ps = np.zeros(10, np.float32), np.ones(10, np.float32)
    out: dict[str, Any] = {"device": str(device), "target_p95_ms": LATENCY_P95_TARGET_MS}
    model.cap = None
    out["raw_fp32"] = bench_path(lambda o, pa: m.plan_once(model, o, pm, ps, pa, device), device, n)
    pruned = prune_for_inference(model).to(device); pruned.cap = None
    out["pruned_fp32"] = bench_path(lambda o, pa: m.plan_once(pruned, o, pm, ps, pa, device), device, n)
    if compile_ and hasattr(pruned, "lock"):
        cf = torch.compile(functional_plan, mode="reduce-overhead" if device.type == "cuda" else "default")
        st = {"q": torch.zeros(1, pruned.tok_dim, device=device), "has": torch.zeros(1, dtype=torch.bool, device=device)}

        def step(o, pa):
            t = lambda k: torch.from_numpy(np.ascontiguousarray(np.transpose(o[k], (2, 0, 1)))[None]).to(device)  # noqa: E731
            pr = torch.from_numpy(((m.extract_bimanual_proprio(o) - pm) / ps).astype(np.float32)[None]).to(device)
            with torch.inference_mode():
                a, q = cf(pruned, t("agentview_image"), t("robot0_eye_in_hand_image"), t("robot1_eye_in_hand_image"), pr,
                          torch.from_numpy(pa).to(device), st["q"], st["has"])
            st["q"] = q.clone(); st["has"] = torch.ones_like(st["has"])
            return a[0].float().cpu().numpy()

        out["compiled_fp32"] = bench_path(step, device, n)
    return out


# ------------------------------------------------------------------------------------------------
# Modes
# ------------------------------------------------------------------------------------------------


def pool_gaps(demos: str) -> np.ndarray:
    pool = m.load_bundle(demos)
    pr = np.asarray(pool.pr, dtype=np.float32)
    return pr[:, 3] - pr[:, 4]


def run_staged(args, device, out: Path) -> dict[str, Any]:
    model, cfg, pm, ps = m.load_ckpt(args.ckpt, device)
    assert model.uses_lock, "staged mode needs a lock (XPK*) checkpoint"
    thr = fit_phase_thresholds(pool_gaps(args.demos))
    base_metrics, _ = m.evaluate(model, device, pm, ps, args.eval_episodes)
    sw = PhaseSwitch(thr["lo"], thr["hi"], thr["miss"], args.min_dwell)
    pol = StagedPolicy(model, pm, ps, sw)
    st_metrics, _ = m.evaluate(pol, device, np.zeros(10, np.float32), np.ones(10, np.float32), args.eval_episodes)
    n_sw = [int(np.sum(np.abs(np.diff(t)))) for t in pol.traces if len(t) > 1]
    res = {"mode": "staged", "thresholds": thr, "min_dwell": args.min_dwell, "base": base_metrics, "staged": st_metrics,
           "phase": {"episodes": len(pol.traces), "mean_switches": float(np.mean(n_sw)) if n_sw else None,
                     "max_switches": int(max(n_sw)) if n_sw else None},
           "paired_delta_sr": {r: st_metrics[r]["sr"] - base_metrics[r]["sr"] for r in m.REGIMES}}
    return res


def run_train(args, device, out: Path) -> dict[str, Any]:
    cfg = m.ARMS["XPKRY_N168"]
    pool = m.load_bundle(args.demos)
    sel = pool.subset(m.select_demo_indices(pool.kind, cfg.mix))
    kinds = {k: int((sel.kind == k).sum()) for k in m.KIND_NAMES}
    assert kinds.get("clean") == 96 and kinds.get("clutter") == 48 and len(sel) == 168, kinds
    sy = m.GcsSyncer(args.gcs_sync, out)
    model, pm, ps, _ = m.train_model(sel, cfg, steps=args.steps, device=device, seed=args.seed, pretrained=not args.no_pretrained,
                                    out_dir=out, syncer=sy, sync_every=500)
    m.save_ckpt(out / "ckpt.pt", model, cfg, pm, ps, {"seed": args.seed, "n_demos": len(sel), "kinds": kinds})
    metrics, _ = m.evaluate(model, device, pm, ps, args.eval_episodes)
    return {"mode": "train_n168", "kinds": kinds, "seed": args.seed, "steps": args.steps or cfg.steps, "metrics": metrics}


def run_latency(args, device, out: Path) -> dict[str, Any]:
    if args.ckpt and args.ckpt != "none":
        model, cfg, _, _ = m.load_ckpt(args.ckpt, device)
    else:
        cfg = m.ARMS["XPKRY"]; model = m.build_model(cfg, pretrained=False).to(device).eval()
    return {"mode": "latency", "arm": cfg.name, **latency_report(model, device, args.n_latency, not args.no_compile)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["staged", "train_n168", "latency"], required=True)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--demos", default=DEFAULT_POOL)
    ap.add_argument("--eval-episodes", type=int, default=m.LOCKED_EVAL_N)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--min-dwell", type=int, default=2)
    ap.add_argument("--n-latency", type=int, default=400)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="out/wall3")
    ap.add_argument("--gcs-sync", default=None)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device); seed_everything(args.seed)
    res = {"staged": run_staged, "train_n168": run_train, "latency": run_latency}[args.mode](args, device, out)
    write_json(out / "wall3_results.json", res)
    sync_to_gcs(out, args.gcs_sync)
    print(json.dumps(res, indent=2, default=str)[:6000])
    m.close_envs() if args.mode != "latency" else None


if __name__ == "__main__":
    main()
