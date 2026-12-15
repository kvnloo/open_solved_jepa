#!/usr/bin/env python3
"""R2 Wall-2: protected DS motor sidecar on a FROZEN BASE (platonic_intact).

BASE encoder / projector / tangent head / actor are never touched (requires_grad False, eval(), SHA-256 state fingerprint
checked before AND after training).  BASE keeps its full e_locus (no `in -> at` rewrite): the sidecar only *adds*.

  D1: z_motor = adapter(sg(z_BASE), r_verb),  a_pose = a_BASE_pose + 0.3*act_std*tanh(out(z_motor))
  D2: D1 + a_pose = (I-P)(a_BASE_pose + delta) + sdir * speed * (P @ v(x))      # odd in the motor subspace, exactly
  D3: D2 + log_rho = tanh(k(z) * (c_tempo - c0)),  pose *= exp(log_rho)           # supervised, monotone-in-tempo speed

  r_verb = e - e_neut  (e_neut from neutralize_action, used ONLY inside the sidecar); c_dir = r_verb @ w_d  [6]
  c_tempo = e @ w_tempo (adverbs are NOT stripped).   P = U diag(s^2) U^T (U learned orthonormal, s = sparsified |c_dir|
  axis weights: sign-independent).  sdir = sum s|s| / sum|s| is the only odd quantity.  Gripper stays on BASE.

Training texts: ONLY the 40 task instructions + seen tempo prefixes (slowly / slow down and / quickly / fast,).
Hard guard: no unseen adverb and no counterfactual neg/left-right test prompt ever enters training.

Offline eval = R1 protocol (180 counterfactual 6-axis trials, 160 unseen-adverb trials) + projected-axis reversal.
Live eval = 40-task closed loop (shardable with --suites).

  python r2/r2_wall2_motor_sidecar.py --arm D3 --suites libero_spatial,libero_object --out-dir out/w2_D3_a --gcs-sync gs://...
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r2_common import (  # noqa: E402
    SEEN_FAST_PREFIXES, SEEN_SLOW_PREFIXES, assert_no_test_leakage, base_forward, chunk_at, closed_loop_prev,
    env_init_and_settle, fetch_if_gcs, latency_stats, load_frozen_base, parse_int_list, pick_device, prev_chunk_at,
    seed_everything, setup_repo_imports, state_fingerprint, sync_to_gcs, write_json,
)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

STRIDES = (2, 5, 8)
VARIANTS = ["", "slowly ", "slow down and ", "quickly ", "fast, "]  # prefix per variant; 0 = neutral
VAR_STRIDE = [5, 2, 2, 8, 8]
GATES = {"open_close_min": 29, "left_right_min": 29, "latent_rev": 180, "adverb_min": 129, "macro_min": 65}


# ------------------------------------------------------------------------------------------------
# Pure motor algebra (unit-testable on CPU, no BASE needed)
# ------------------------------------------------------------------------------------------------


def axis_code(c_dir: torch.Tensor, eps: float = 0.05) -> torch.Tensor:
    """Sparsified signed axis code s [B,6]: odd in c_dir, scale-free, zero when no verb signal.

    s = g * (u^3 / ||u^3||),  u = c/(||c||+eps),  g = ||c||/(||c||+eps).  u,g depend on |c| only through norms
    (even); the cube keeps the sign => s(-c) = -s(c) EXACTLY.
    """
    n = c_dir.norm(dim=-1, keepdim=True)
    u = c_dir / (n + eps)
    cu = u ** 3
    s = cu / (cu.norm(dim=-1, keepdim=True) + 1e-8)
    return (n / (n + eps)) * s


def signed_scalar(s: torch.Tensor) -> torch.Tensor:
    """sdir = sum s|s| / sum |s|  (odd)."""
    return (s * s.abs()).sum(-1, keepdim=True) / (s.abs().sum(-1, keepdim=True) + 1e-8)


def orthonormal(U_raw: torch.Tensor) -> torch.Tensor:
    Q, R = torch.linalg.qr(U_raw)
    return Q * torch.sign(torch.diagonal(R)).clamp(min=-1.0).where(torch.diagonal(R) != 0, torch.ones(6, device=R.device)).unsqueeze(0)


def apply_P(U: torch.Tensor, s: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """P x for x [B,5,6] with P = U diag(s^2) U^T  (depends on s only through s^2: sign-independent)."""
    return ((x @ U) * (s * s)[:, None, :]) @ U.T


def motor_compose(a_even_in: torch.Tensor, v: torch.Tensor, speed: torch.Tensor, U: torch.Tensor,
                  s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """a_pose = (I-P) a_even_in + sdir*speed*(P v).   a_even_in [B,5,6], v [B,5,6], speed [B,1].
    Returns (a_pose, even_part, odd_part).  even_part is invariant and odd_part flips sign under s -> -s."""
    even = a_even_in - apply_P(U, s, a_even_in)
    odd = signed_scalar(s)[:, :, None] * speed[:, :, None] * apply_P(U, s, v)
    return even + odd, even, odd


class MotorSidecar(nn.Module):
    def __init__(self, arm: str, w_d: torch.Tensor, w_tempo: torch.Tensor, act_std: torch.Tensor,
                 z_dim: int = 256, sig_dim: int = 768, hid: int = 128, eps: float = 0.05):
        super().__init__()
        assert arm in ("D1", "D2", "D3")
        self.arm, self.eps = arm, eps
        self.register_buffer("w_d", w_d.float().clone())
        self.register_buffer("w_tempo", w_tempo.float().clone())
        self.register_buffer("act_std", act_std.float().view(1, 1, 6).clone())
        # --- D1 protected branch: z_motor = adapter(sg(z_BASE), r_verb)
        self.verb_proj = nn.Sequential(nn.Linear(sig_dim, 64), nn.GELU())
        self.adapter = nn.Sequential(nn.Linear(z_dim + 64, hid), nn.GELU())
        self.out = nn.Linear(hid, 30)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        if arm in ("D2", "D3"):
            self.U_raw = nn.Parameter(torch.eye(6) + 0.02 * torch.randn(6, 6))
            self.v_net = nn.Sequential(nn.Linear(z_dim + 6, 256), nn.GELU(), nn.Linear(256, 30))  # sign-independent input
            nn.init.zeros_(self.v_net[-1].weight); nn.init.zeros_(self.v_net[-1].bias)
            self.speed_net = nn.Sequential(nn.Linear(z_dim + 6, 64), nn.GELU(), nn.Linear(64, 1))
        if arm == "D3":
            self.k_net = nn.Sequential(nn.Linear(z_dim, 64), nn.GELU(), nn.Linear(64, 1))
            self.c0 = nn.Parameter(torch.zeros(1))

    def U(self) -> torch.Tensor:
        return orthonormal(self.U_raw)

    def forward(self, z: torch.Tensor, e: torch.Tensor, e_neut: torch.Tensor, a_base: torch.Tensor) -> tuple[torch.Tensor, dict]:
        z = z.detach().float()  # stop-gradient into BASE representation (BASE is frozen anyway)
        r_verb = (e - e_neut).float()
        c_dir = r_verb @ self.w_d
        c_tempo = (e.float() @ self.w_tempo).reshape(-1, 1)  # [B,1]
        z_motor = self.adapter(torch.cat([z, self.verb_proj(r_verb)], -1))
        delta = 0.3 * self.act_std * torch.tanh(self.out(z_motor)).view(-1, 5, 6)
        pose = a_base[..., :6]
        aux: dict[str, Any] = {"c_dir": c_dir, "c_tempo": c_tempo, "z_motor": z_motor}
        if self.arm == "D1":
            pose_out = pose + delta
        else:
            s = axis_code(c_dir, self.eps)
            U = self.U()
            feat = torch.cat([z, s.abs()], -1)  # |s|: axis FAMILY only, no polarity
            v = torch.tanh(self.v_net(feat)).view(-1, 5, 6)
            speed = F.softplus(self.speed_net(feat) + 0.5413)  # ~1 at init, strictly positive, polarity-free
            pose_out, even, odd = motor_compose(pose + delta, v, speed, U, s)
            aux.update(s=s, U=U, even=even, odd=odd, speed=speed, v=v)
            if self.arm == "D3":
                k = F.softplus(self.k_net(z) + 0.5413)
                log_rho = torch.tanh(k * (c_tempo - self.c0))  # monotone increasing in tempo score
                pose_out = pose_out * torch.exp(log_rho)[:, :, None]
                aux["log_rho"] = log_rho
        a = torch.cat([pose_out, a_base[..., 6:]], dim=-1).clamp(-1.0, 1.0)
        return a, aux


# ------------------------------------------------------------------------------------------------
# Data cache (z at every 3rd frame, demo targets at strides 2/5/8) + text variants
# ------------------------------------------------------------------------------------------------


@torch.no_grad()
def build_cache(model, payload, repo_root: str, siglip_dir: str, device, n_train=20, n_val=4, bs=128) -> dict[str, Any]:
    import h5py
    from dataset import SUITES, discover_libero_hdf5s, extract_proprio_from_hdf5_obs  # type: ignore
    from osj_libero_v2 import SafeSigLIPEmbedder, neutralize_action  # type: ignore

    pm = payload["proprio_mean"]; ps = payload["proprio_std"]
    pm = (pm.cpu().numpy() if hasattr(pm, "cpu") else np.asarray(pm)).astype(np.float32)
    ps = (ps.cpu().numpy() if hasattr(ps, "cpu") else np.asarray(ps)).astype(np.float32)
    by_suite = discover_libero_hdf5s(extra_data_root=str(Path(repo_root) / "data"))
    sig = SafeSigLIPEmbedder(siglip_dir, device=str(device))
    eps, tasks = [], []
    for suite in SUITES:
        for tid, fpath in enumerate(by_suite[suite]):
            with h5py.File(fpath, "r") as hf:
                instr = str(json.loads(hf["data"].attrs["problem_info"])["language_instruction"]).strip()
                gid = len(tasks); tasks.append({"gid": gid, "suite": suite, "tid": tid, "instr": instr, "hdf5": fpath})
                keys = sorted(hf["data"].keys(), key=lambda k: int(k.split("_")[-1]))[: n_train + n_val]
                for di, dk in enumerate(keys):
                    g = hf["data"][dk]
                    ac = g["actions"][:].astype(np.float32); L = len(ac)
                    fr = np.arange(0, L, 3)
                    av = np.transpose(g["obs/agentview_rgb"][:][fr], (0, 3, 1, 2)).copy()
                    wr = np.transpose(g["obs/eye_in_hand_rgb"][:][fr], (0, 3, 1, 2)).copy()
                    pr = ((extract_proprio_from_hdf5_obs(g["obs"])[fr] - pm) / ps).astype(np.float32)
                    zs = []
                    for i in range(0, len(fr), bs):
                        _, z = model.encode_single(torch.from_numpy(av[i:i + bs]).to(device),
                                                   torch.from_numpy(wr[i:i + bs]).to(device),
                                                   torch.from_numpy(pr[i:i + bs]).to(device))
                        zs.append(z.float().cpu())
                    eps.append({
                        "gid": gid, "suite": suite, "split": "train" if di < n_train else "val", "demo": di, "L": L,
                        "frames": fr, "z": torch.cat(zs), "actions": ac,
                        "prev": torch.from_numpy(np.stack([prev_chunk_at(ac, int(f)).reshape(-1) for f in fr])),
                        "tgt": torch.from_numpy(np.stack([[chunk_at(ac, int(f), s) for s in STRIDES] for f in fr])),
                    })
            print(f"[w2 cache] {suite} {tid}: {instr}", flush=True)
    train_texts = [t["instr"] for t in tasks] + [p + t["instr"] for t in tasks for p in VARIANTS[1:]]
    assert set(SEEN_SLOW_PREFIXES + SEEN_FAST_PREFIXES) == set(VARIANTS[1:])
    assert_no_test_leakage(train_texts, extra_forbidden=forbidden_test_prompts())
    E = torch.zeros(len(tasks), 5, 768); EN = torch.zeros(len(tasks), 5, 768)
    for t in tasks:
        texts = [p + t["instr"] for p in VARIANTS]
        E[t["gid"]] = sig.encode_texts(texts)
        EN[t["gid"]] = sig.encode_texts([neutralize_action(x) for x in texts])
    lex = sig.build_contrastive_lexical_subspace()
    return {"eps": eps, "tasks": tasks, "E": E, "EN": EN, "w_d": lex["w_d"], "w_tempo": lex["w_tempo"],
            "proprio_mean": pm, "proprio_std": ps, "train_texts": train_texts}


def forbidden_test_prompts() -> list[str]:
    from eval_offline import COUNTERFACTUAL_SPECS  # type: ignore
    return [sp["neg_prompt"] for sp in COUNTERFACTUAL_SPECS] + [sp["pos_prompt"] for sp in COUNTERFACTUAL_SPECS if sp["key"] == "left_right"]


def flatten_train(cache: dict, device):
    tr = [e for e in cache["eps"] if e["split"] == "train"]
    Z = torch.cat([e["z"] for e in tr]); PREV = torch.cat([e["prev"] for e in tr]); TGT = torch.cat([e["tgt"] for e in tr])
    TASK = torch.cat([torch.full((len(e["z"]),), e["gid"], dtype=torch.long) for e in tr])
    return Z.to(device), PREV.to(device), TGT.to(device), TASK.to(device)


@torch.no_grad()
def base_actions(model, z, prev, e):
    """BASE actor on cached z (frozen): m = tangent_head(z, e) ; a = actor(z, m, enc(prev))."""
    m, _ = model.tangent_head(z.float(), e.float(), detach_state=True)
    pe = model.action_encoder(prev[:, None, :].float())[:, 0]
    a = model.intent_actor.action_mean(z.float(), m.float(), pe.float())
    return a.view(-1, 5, 7).clamp(-1.0, 1.0), m.float()


# ------------------------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------------------------


def train_arm(arm: str, model, side: MotorSidecar, cache: dict, device, steps: int, B: int, lr: float, seed: int) -> dict:
    Z, PREV, TGT, TASK = flatten_train(cache, device)
    E, EN = cache["E"].to(device), cache["EN"].to(device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.AdamW([p for p in side.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    std = side.act_std
    t0 = time.perf_counter(); hist = []
    side.train()
    for it in range(steps):
        for pg in opt.param_groups:
            pg["lr"] = lr * 0.5 * (1 + math.cos(math.pi * it / steps))
        idx = torch.randint(0, len(Z), (B,), generator=g).to(device)
        z, prev, tk = Z[idx], PREV[idx], TASK[idx]
        tgt = TGT[idx]  # [B,3,5,7] strides 2,5,8
        vs_slow = torch.randint(1, 3, (B,), generator=g).to(device)
        vs_fast = torch.randint(3, 5, (B,), generator=g).to(device)
        loss = 0.0
        outs = {}
        for name, v in (("neu", torch.zeros_like(vs_slow)), ("slow", vs_slow), ("fast", vs_fast)):
            if arm != "D3" and name != "neu":
                continue
            e, en = E[tk, v], EN[tk, v]
            a_b, _ = base_actions(model, z, prev, e)
            a, aux = side(z, e, en, a_b)
            s_idx = {2: 0, 5: 1, 8: 2}
            tg = torch.stack([tgt[i, s_idx[VAR_STRIDE[int(v[i])]], :, :6] for i in range(B)]) if name != "neu" else tgt[:, 1, :, :6]
            loss = loss + F.mse_loss(a[..., :6] / std, tg / std)
            outs[name] = (a, aux, tg)
        if arm == "D3":
            an, auxn, tgn = outs["neu"]; af, auxf, tgf = outs["fast"]; asl, auxs, tgs = outs["slow"]
            # (1) supervised log-speed targets from demo multi-stride norm ratios (clipped; stride ratio fallback)
            def tgt_logr(tg, stride):
                r = tg.flatten(1).norm(dim=-1) / tgn.flatten(1).norm(dim=-1).clamp_min(1e-3)
                fb = torch.full_like(r, math.log(stride / 5.0))
                return torch.where(tgn.flatten(1).norm(dim=-1) > 1e-2, r.clamp_min(1e-3).log(), fb).clamp(math.log(.3), math.log(2.0))
            loss = loss + 0.5 * F.smooth_l1_loss(auxf["log_rho"][:, 0], tgt_logr(tgf, 8.0)) \
                        + 0.5 * F.smooth_l1_loss(auxs["log_rho"][:, 0], tgt_logr(tgs, 2.0)) \
                        + 0.5 * F.smooth_l1_loss(auxn["log_rho"][:, 0], torch.zeros(B, device=device))
            # (2) pairwise ordering fast > slow
            loss = loss + F.relu(0.4 - (auxf["log_rho"] - auxs["log_rho"])).mean()
            # (3) direction preservation vs neutral
            for ax in (af, asl):
                loss = loss + 0.5 * (1 - F.cosine_similarity(ax[..., :6].flatten(1), an[..., :6].flatten(1), dim=-1)).mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(side.parameters(), 1.0); opt.step()
        if it % 100 == 0 or it == steps - 1:
            hist.append({"step": it, "loss": float(loss.detach())})
            print(f"[w2 {arm}] step {it} loss {float(loss.detach()):.4f}", flush=True)
    return {"arm": arm, "steps": steps, "seconds": time.perf_counter() - t0, "loss_hist": hist}


# ------------------------------------------------------------------------------------------------
# Offline eval: 180 counterfactual + 160 unseen-adverb trials (same criteria as R1)
# ------------------------------------------------------------------------------------------------


@torch.no_grad()
def policy_actions(model, side: MotorSidecar | None, z, prev, e, e_neut):
    a_b, m = base_actions(model, z, prev, e)
    if side is None:
        return a_b, {"m": m}
    a, aux = side(z, e, e_neut, a_b)
    aux["m"] = m
    return a, aux


@torch.no_grad()
def offline_eval(model, side, cache, siglip, device, samples_per_cat: int = 30) -> dict[str, Any]:
    from eval_offline import COUNTERFACTUAL_SPECS, UNSEEN_ADVERB_PAIRS  # type: ignore
    from osj_libero_v2 import neutralize_action  # type: ignore

    if side is not None:
        side.eval()
    tasks = cache["tasks"]
    eps = [e for e in cache["eps"] if e["split"] == "val"] + [e for e in cache["eps"] if e["split"] == "train"][:120]

    def enc(txts):
        e = siglip.encode_texts(txts).to(device)
        en = siglip.encode_texts([neutralize_action(t) for t in txts]).to(device)
        return e, en

    cats, all_full, all_proj, all_lat = {}, [], [], []
    for spec in COUNTERFACTUAL_SPECS:
        ep_, en_ = enc([spec["pos_prompt"]]); en_neg, enn_neg = enc([spec["neg_prompt"]])
        cands = []
        for ep in eps:
            instr = tasks[ep["gid"]]["instr"]
            if spec["key"] == "left_right":
                if ep["suite"] != "libero_goal": continue
            elif spec["task_substr"] not in instr: continue
            ac = ep["actions"]; L = len(ac)
            for t in range(3, L - 6, 3):
                chunk = ac[t:t + 5]; mv = chunk[:, :3].mean(0)
                if np.linalg.norm(mv) < 0.12: continue
                mf = spec["motion_filter"]
                if mf == "lift" and mv[2] < 0.12: continue
                if mf == "insert" and mv[2] > -0.08: continue
                if mf == "lateral" and abs(mv[1]) < 0.12: continue
                fi = t // 3
                pc = ac[t - 5:t] if t >= 5 else np.zeros((5, 7), np.float32)
                cands.append((ep, fi, chunk[:, :6].reshape(-1), pc.reshape(-1)))
        if len(cands) > samples_per_cat:
            cands = [cands[i] for i in np.linspace(0, len(cands) - 1, num=samples_per_cat, dtype=int)]
        full_h, proj_h, lat_h, acos, dcor = [], [], [], [], []
        for ep, fi, gt, pc in cands:
            z = ep["z"][fi:fi + 1].to(device); pv = torch.from_numpy(pc[None]).to(device)
            ap, auxp = policy_actions(model, side, z, pv, ep_, enc([spec["pos_prompt"]])[1])
            an, auxn = policy_actions(model, side, z, pv, en_neg, enn_neg)
            vp, vn = ap[0, :, :6].reshape(-1), an[0, :, :6].reshape(-1)
            vgt = torch.from_numpy(gt).to(device); vref = vp if spec["key"] == "left_right" else vgt
            c = F.cosine_similarity(vp[None], vn[None]).item()
            full_h.append(float(torch.dot(vn, vref).item() < 0 and c < 0)); acos.append(c)
            if "s" in auxp:  # projected-axis reversal with the (polarity-independent) projector of the pos prompt
                Pp = lambda x: apply_P(auxp["U"], auxp["s"], x.view(1, 5, 6)).reshape(-1)
                pp, pn, pr = Pp(vp), Pp(vn), Pp(vref)
                proj_h.append(float(torch.dot(pn, pr).item() < 0 and F.cosine_similarity(pp[None], pn[None]).item() < 0))
                lat_h.append(float(F.cosine_similarity(auxp["s"], auxn["s"]).item() < 0))
            elif "z_motor" in auxp:
                lat_h.append(float(F.cosine_similarity(auxp["z_motor"], auxn["z_motor"]).item() < 0))
            else:
                lat_h.append(float(F.cosine_similarity(auxp["m"], auxn["m"]).item() < 0))
            if spec["key"] != "left_right":
                dcor.append(float(F.cosine_similarity(vp[None], vgt[None]).item() > 0))  # direction correctness vs demo
        n = len(full_h)
        cats[spec["key"]] = {"n": n, "full_action_reversal": int(sum(full_h)), "projected_axis_reversal": int(sum(proj_h)) if proj_h else None,
                             "latent_reversal": int(sum(lat_h)), "pos_matches_demo_direction": int(sum(dcor)) if dcor else None,
                             "mean_pos_neg_action_cos": float(np.mean(acos)) if acos else None}
        all_full += full_h; all_proj += proj_h; all_lat += lat_h
    rev = {"trials": len(all_full), "full_action_reversal": int(sum(all_full)),
           "projected_axis_reversal": int(sum(all_proj)) if all_proj else None, "latent_reversal": int(sum(all_lat)), "categories": cats}

    # --- unseen adverbs: 40 tasks x 4 pairs
    hits, spd, dcs = [], [], []
    seen_t = set()
    for ep in [e for e in cache["eps"] if e["split"] == "val"]:
        if ep["gid"] in seen_t: continue
        seen_t.add(ep["gid"])
        instr = tasks[ep["gid"]]["instr"]; L = ep["L"]
        t = min(15, max(2, L // 4)); fi = min(t // 3, len(ep["z"]) - 1)
        z = ep["z"][fi:fi + 1].to(device); pv = torch.from_numpy((ep["actions"][t - 5:t].reshape(1, -1) if t >= 5 else np.zeros((1, 35), np.float32))).to(device)
        e0, en0 = enc([instr]); ab, _ = policy_actions(model, side, z, pv, e0, en0)
        vb = ab[0, :, :6].reshape(-1)
        for fa, sa in UNSEEN_ADVERB_PAIRS:
            ef, enf = enc([fa + instr]); es, ens = enc([sa + instr])
            vf = policy_actions(model, side, z, pv, ef, enf)[0][0, :, :6].reshape(-1)
            vs = policy_actions(model, side, z, pv, es, ens)[0][0, :, :6].reshape(-1)
            cf = F.cosine_similarity(vf[None], vb[None]).item(); cs = F.cosine_similarity(vs[None], vb[None]).item()
            hits.append(float(cf > 0.7 and cs > 0.7 and vf.norm().item() > 1.03 * vs.norm().item()))
            spd.append(vf.norm().item() / max(vs.norm().item(), 1e-5)); dcs.append(0.5 * (cf + cs))
    adv = {"trials": len(hits), "correct": int(sum(hits)), "accuracy": float(np.mean(hits)),
           "mean_fast_slow_speed_ratio": float(np.mean(spd)), "mean_direction_cos": float(np.mean(dcs))}
    return {"counterfactual": rev, "unseen_adverbs": adv}


# ------------------------------------------------------------------------------------------------
# Live closed-loop eval (40 tasks, shardable by --suites)
# ------------------------------------------------------------------------------------------------


def live_eval(model, side, cache, siglip, device, suites, episodes_per_task, repo_root, payload) -> dict[str, Any]:
    import glob, os
    import h5py
    from dataset import extract_proprio_from_env_obs  # type: ignore
    from eval_mujoco import make_task_env, match_hdf5_for_task, reset_env_done  # type: ignore
    from libero.libero import benchmark  # type: ignore
    from osj_libero_v2 import neutralize_action  # type: ignore

    pm, ps = cache["proprio_mean"], cache["proprio_std"]
    if side is not None:
        side.eval()
    out: dict[str, Any] = {"suites": {}, "per_task": []}
    lats: list[float] = []
    for suite in suites:
        bench = benchmark.get_benchmark_dict()[suite](); max_steps = 320 if suite == "libero_10" else 230
        files = sorted(glob.glob(os.path.join(repo_root, "data", "libero", suite, "*.hdf5")))
        hits = []
        for tid in range(bench.get_num_tasks()):
            task = bench.get_task(tid); hdf = match_hdf5_for_task(task, files)
            env = make_task_env(task, resolution=128)
            lang = task.language.strip()
            e = siglip.encode_texts([lang]).to(device); en = siglip.encode_texts([neutralize_action(lang)]).to(device)
            with h5py.File(hdf, "r") as hf:
                dk = sorted(hf["data"].keys(), key=lambda k: int(k.split("_")[-1]))
                inits = [hf["data"][k]["states"][0] for k in dk[20:20 + episodes_per_task]]
            th = []
            for st0 in inits:
                obs = env_init_and_settle(env, st0, reset_env_done)
                exec_buf, plan, ok = [], np.zeros((5, 7), np.float32), False
                for step in range(max_steps):
                    if step % 5 == 0:
                        av = torch.from_numpy(np.transpose(obs["agentview_image"], (2, 0, 1))[None].copy()).to(device)
                        wr = torch.from_numpy(np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None].copy()).to(device)
                        pr = torch.from_numpy(((extract_proprio_from_env_obs(obs) - pm) / ps)[None].astype(np.float32)).to(device)
                        prev = torch.from_numpy(closed_loop_prev(exec_buf)).to(device)
                        t0 = time.perf_counter()
                        with torch.no_grad():
                            _, z = model.encode_single(av, wr, pr)
                            a, _ = policy_actions(model, side, z.float(), prev, e, en)
                        if device.type == "cuda": torch.cuda.synchronize()
                        lats.append((time.perf_counter() - t0) * 1e3); plan = a[0].cpu().numpy()
                    act = plan[step % 5].astype(np.float64); exec_buf.append(act.astype(np.float32))
                    reset_env_done(env); obs, _, _, _ = env.step(act)
                    if env.check_success(): ok = True; break
                th.append(bool(ok))
            env.close(); hits += th
            out["per_task"].append({"suite": suite, "task_id": tid, "language": task.language, "successes": int(sum(th)), "n": len(th)})
            print(f"[w2 live {suite} {tid}] {sum(th)}/{len(th)} {task.language}", flush=True)
        out["suites"][suite] = {"successes": int(sum(hits)), "episodes": len(hits), "sr": float(np.mean(hits))}
    out["latency_ms"] = latency_stats(lats)
    return out


def merge(dirs: list[str], out_dir: Path) -> dict:
    parts = [json.loads((Path(d) / "wall2_results.json").read_text()) for d in dirs]
    suites: dict[str, Any] = {}
    for p in parts:
        suites.update(p.get("live", {}).get("suites", {}))
    macro = sum(v["successes"] for v in suites.values())
    res = {"arm": parts[0]["arm"], "suites": suites, "macro_successes": macro, "macro_episodes": sum(v["episodes"] for v in suites.values()),
           "gate_macro_ge_65_of_120": macro >= GATES["macro_min"], "offline": parts[0].get("offline")}
    write_json(out_dir / "wall2_merged.json", res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["D0", "D1", "D2", "D3"], required=True)
    ap.add_argument("--base-ckpt", default="gs://kraj-gpu-credits-phase0/open-solved-jepa-sprint/baseline_platonic/platonic_intact.pt")
    ap.add_argument("--repo-root", default=None)
    ap.add_argument("--siglip-dir", default="google/siglip-base-patch16-224")
    ap.add_argument("--cache", default="out/w2_cache.pt", help="feature cache (built once, reusable across arms on the same VM)")
    ap.add_argument("--suites", default="libero_spatial,libero_object,libero_goal,libero_10")
    ap.add_argument("--eval-episodes", type=int, default=3)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", default=None)
    ap.add_argument("--skip-live", action="store_true")
    ap.add_argument("--skip-offline", action="store_true")
    ap.add_argument("--load-sidecar", default=None)
    ap.add_argument("--out-dir", default="out/wall2")
    ap.add_argument("--gcs-sync", default=None)
    ap.add_argument("--merge", nargs="*", default=None)
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    if args.merge:
        print(json.dumps(merge(args.merge, out), indent=2)); sync_to_gcs(out, args.gcs_sync); return

    repo = setup_repo_imports(args.repo_root); device = pick_device(args.device); seed_everything(args.seed)
    model, payload = load_frozen_base(args.base_ckpt, device)
    fp0 = state_fingerprint(model)
    cp = Path(args.cache)
    if cp.exists():
        cache = torch.load(cp, weights_only=False)
    else:
        cache = build_cache(model, payload, repo, args.siglip_dir, device)
        cp.parent.mkdir(parents=True, exist_ok=True); torch.save(cache, cp)
    from osj_libero_v2 import SafeSigLIPEmbedder  # type: ignore
    siglip = SafeSigLIPEmbedder(args.siglip_dir, device=str(device))
    assert_no_test_leakage(cache["train_texts"], extra_forbidden=forbidden_test_prompts())

    side, train_log = None, {}
    if args.arm != "D0":
        tr = torch.cat([e["tgt"][:, 1, :, :6].reshape(-1, 6) for e in cache["eps"] if e["split"] == "train"])
        side = MotorSidecar(args.arm, cache["w_d"], cache["w_tempo"], tr.std(0).clamp_min(1e-3)).to(device)
        if args.load_sidecar:
            side.load_state_dict(torch.load(args.load_sidecar, map_location=device))
        else:
            train_log = train_arm(args.arm, model, side, cache, device, args.steps, args.batch_size, args.lr, args.seed)
            torch.save(side.state_dict(), out / f"sidecar_{args.arm}.pt")
    fp1 = state_fingerprint(model)
    assert fp0 == fp1, "FROZEN BASE CHANGED"  # bit-exact invariance of every BASE param/buffer

    res: dict[str, Any] = {"arm": args.arm, "args": vars(args), "base_fingerprint": fp0, "base_unchanged": fp0 == fp1,
                           "train": train_log, "gates": GATES}
    if not args.skip_offline:
        res["offline"] = offline_eval(model, side, cache, siglip, device)
    if not args.skip_live:
        res["live"] = live_eval(model, side, cache, siglip, device, [s for s in args.suites.split(",") if s], args.eval_episodes, repo, payload)
    write_json(out / "wall2_results.json", res); sync_to_gcs(out, args.gcs_sync)
    print(json.dumps({k: res.get(k) for k in ("arm", "base_unchanged", "offline")}, indent=2, default=str))


if __name__ == "__main__":
    main()
