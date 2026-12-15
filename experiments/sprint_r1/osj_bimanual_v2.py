"""OSJ Bimanual Handoff & Clutter JEPA v2 harness (3 cameras + 10-D proprio -> 14-DoF x 4 chunk).

Self-contained successor to ``repo/src/bimanual_handoff.py``.  One file holds:

  * the locked baseline model ``TriCamBimanualINTACT`` (arm B0/B1/B2/X, bit-for-bit the baseline arch),
  * (P)  Spatial Instance-Query CNN   : 2-layer / 4-head spatial cross-attention over the unpooled
                                        16x16 tokens of all 3 cameras with 4 learned queries
                                        [target, arm0, arm1, handoff],
  * (K)  Recurrent Target Identity Locking: gated-GRU query ``q_t`` carried across plan steps,
  * (R)  autoregressive Rollout-SADL     : H=4 own-latent rollout, FP32 SADL on the rolled-out
                                        trajectory + cumulative multi-step tangent loss,
  * (Y)  randomized perturbation-recovery demo mix (24 of the 96 demos),
  * the randomized clutter / perturbation generators (training only; never the LOCKED test layout),
  * the LOCKED evaluation (seeds 200.., clean / mid-air yank / 2 identical red distractors),
    diagnostics (initial grasp, wrong-object grasp, transfer|grasp), batch-1 latency and effective ranks,
  * demo collection to a single fast bundle, GCS rsync, and the 3-panel GIF + storyboard renderer.

Scientific-integrity contract (enforced by construction, tested in ``test_osj_bimanual_v2.py``):
  1. The deployed policy sees ONLY 3x RGB 128x128 + the 10-D dual-arm proprio.  No object coordinates.
  2. Locked eval envs are identical to the baseline (``distractor_mode="locked"`` / ``"none"``,
     yank [0.045, 0.040, 0.095] at step 12, seeds 200..229).
  3. Training clutter / perturbations are randomized; they never contain the locked test numbers.
  4. SADL regularizers (incl. Rollout-SADL) run strictly inside ``torch.autocast(enabled=False)`` (FP32).

robosuite / mujoco / PIL are imported lazily so the unit test (and ``--help``) run on a CPU laptop.

Typical use (see bottom of file / README in the report):
  python osj_bimanual_v2.py --collect-demos-only --out-demos pool.npz --n-clean 96 --n-clutter 48 --n-recovery 24
  python osj_bimanual_v2.py --arm XPK --demos pool.npz --seed 11 --eval-episodes 30 --out-dir runs/XPK_s11
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# --------------------------------------------------------------------------------------
# SADL path discovery (works from <sprint>/code, <sprint>/repo/src, or via $OSJ_REPO)
# --------------------------------------------------------------------------------------


def _find_sadl_dir() -> Path:
    here = Path(__file__).resolve().parent
    cands: list[Path] = []
    if os.environ.get("OSJ_REPO"):
        cands.append(Path(os.environ["OSJ_REPO"]))
    cands += [here.parent / "repo", here.parent, here / "repo", here, Path.cwd() / "repo", Path.cwd()]
    for c in cands:
        d = c / "third_party" / "SADL" / "src" / "model"
        if (d / "module.py").exists():
            return d
    raise FileNotFoundError(
        "Could not locate third_party/SADL/src/model; set OSJ_REPO to the repo root containing third_party/SADL"
    )


SADL_MODEL_DIR = _find_sadl_dir()
if str(SADL_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(SADL_MODEL_DIR))

from module import SIGReg, ARPredictor, Embedder, IntentActionActor, MLP  # type: ignore  # noqa: E402
from collapse_study.regularizers import CanonicalCapacityMatching  # type: ignore  # noqa: E402

# --------------------------------------------------------------------------------------
# LOCKED evaluation constants -- identical to bimanual_handoff.py.  NEVER used for training data.
# --------------------------------------------------------------------------------------
LOCKED_YANK = (0.045, 0.040, 0.095)
LOCKED_YANK_STEP = 12
LOCKED_DISTRACTOR_XY = ((-0.14, -0.14), (0.14, -0.16))
LOCKED_DISTRACTOR_RGBA = ((0.90, 0.13, 0.13, 1.0), (0.92, 0.16, 0.14, 1.0))
LOCKED_EVAL_SEED0 = 200
LOCKED_EVAL_N = 30
EP_STEPS = 185
Z_REST = 0.824
LIFT_M = 0.03
LATENCY_BUDGET_MS = 6.0

KIND_NAMES = ("clean", "clean_perturb", "clutter", "clutter_perturb")
SEED_BASE = {"clean": 1000, "clutter": 2000, "clean_perturb": 4000, "clutter_perturb": 5000}

# Training-time clutter randomization region (table coords).  Deliberately a *region*, not coordinates.
CLUTTER_X = (-0.30, 0.30)
CLUTTER_Y = (-0.30, -0.02)
BLOCK_HALF_X, BLOCK_HALF_Y = 0.017, 0.070
CLEAR_GAP = 0.045  # min box-to-box gap between any distractor and the target block
DIST_GAP = 0.030  # min box-to-box gap between distractors
CENTER_MARGIN = 0.05  # distractor |x| must exceed target |x| by this -> target identifiable as "most central"
CLUTTER_PALETTE = (
    (0.90, 0.13, 0.13),  # target-identical red
    (0.92, 0.16, 0.14),
    (0.80, 0.22, 0.18),
    (0.95, 0.45, 0.10),  # orange
    (0.88, 0.60, 0.12),
    (0.20, 0.08, 0.08),  # dark
    (0.32, 0.12, 0.10),
)
TARGET_RGB = (0.90, 0.13, 0.13)
_FALLBACK_SLOTS = ((-0.27, -0.27), (0.27, -0.27), (-0.27, -0.06))


# --------------------------------------------------------------------------------------
# Pure-numpy randomized generators (training only)
# --------------------------------------------------------------------------------------


def _box_gap(dx: float, dy: float) -> float:
    return max(abs(dx) - 2 * BLOCK_HALF_X, abs(dy) - 2 * BLOCK_HALF_Y)


def sample_clutter_layout(rng: Any, bx: float, by: float, n: int | None = None) -> dict[str, Any]:
    """Randomized distractor layout for TRAINING demos.

    ``rng`` is ``np.random`` or a ``RandomState`` (only ``.uniform`` is used).  Distractors are identical
    blocks placed (a) outside a clearance zone around the target, (b) strictly farther from the table
    centre line than the target (so the target is always identifiable by relative centre position),
    (c) mutually separated.  Colors: 50% identical to the target red, else varied red/orange/dark.
    """
    if n is None:
        n = 1 + min(2, int(rng.uniform(0.0, 3.0)))
    pos: list[tuple[float, float]] = []
    for k in range(n):
        placed = None
        for _ in range(300):
            x = float(rng.uniform(CLUTTER_X[0], CLUTTER_X[1]))
            y = float(rng.uniform(CLUTTER_Y[0], CLUTTER_Y[1]))
            if abs(x) < abs(bx) + CENTER_MARGIN:
                continue
            if _box_gap(x - bx, y - by) < CLEAR_GAP:
                continue
            if any(_box_gap(x - px, y - py) < DIST_GAP for px, py in pos):
                continue
            placed = (x, y)
            break
        if placed is None:
            placed = _FALLBACK_SLOTS[k % len(_FALLBACK_SLOTS)]
        pos.append(placed)
    identical = float(rng.uniform(0.0, 1.0)) < 0.5
    rgb = []
    for _ in range(n):
        if identical:
            rgb.append(TARGET_RGB)
        else:
            rgb.append(CLUTTER_PALETTE[min(len(CLUTTER_PALETTE) - 1, int(rng.uniform(0.0, len(CLUTTER_PALETTE))))])
    return {"n": n, "pos": pos, "rgb": rgb, "identical": identical}


def sample_perturbation(rng: Any) -> tuple[int, np.ndarray]:
    """Randomized mid-air perturbation (step, delta[3]) for TRAINING recovery demos (continuous, never the locked yank)."""
    step = 6 + min(13, int(rng.uniform(0.0, 14.0)))
    delta = np.array(
        [rng.uniform(-0.09, 0.09), rng.uniform(0.0, 0.09), rng.uniform(0.06, 0.13)],
        dtype=np.float64,
    )
    return step, delta


# --------------------------------------------------------------------------------------
# FP32 SADL wrapper and helpers (local copy of cka_losses.OfficialSADLRegularizer)
# --------------------------------------------------------------------------------------


def effective_rank(z: torch.Tensor, eps: float = 1e-8) -> float:
    """Roy & Vetterli (2007) spectral-entropy effective rank of centred [N, D] features."""
    with torch.no_grad():
        zf = z.detach().float().cpu()
        zf = zf - zf.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(zf)
        p = s * s
        p = p / p.sum().clamp_min(eps)
        ent = -(p * (p + eps).log()).sum()
        return float(torch.exp(ent).item())


class OfficialSADLRegularizer(nn.Module):
    """zju3dv/SADL CanonicalCapacityMatching + SIGReg.  Always evaluated in FP32 (autocast disabled)."""

    def __init__(self, sigreg_weight: float = 0.015, sadl_weight: float = 0.01) -> None:
        super().__init__()
        self.ccm = CanonicalCapacityMatching(
            SIGReg(knots=17, num_proj=1024),
            output_weight=sigreg_weight,
            bridge_weight=sadl_weight,
            ridge=1e-3,
            snr=9.0,
            mode="reference_excitation_free_energy",
            demand_alpha=0.5,
        )

    def forward(self, h_seq: torch.Tensor, z_seq: torch.Tensor) -> dict[str, torch.Tensor]:
        shape = (len(h_seq), h_seq.shape[1])
        if hasattr(self.ccm, "_output_collapse_reference") and getattr(self.ccm, "_logical_batch_shape", None) != shape:
            self.ccm._output_collapse_reference.fill_(float("nan"))
            self.ccm._collapse_reference_valid = False
            self.ccm._logical_batch_shape = shape
        with torch.autocast(device_type=h_seq.device.type, enabled=False):
            out = self.ccm(h_seq.float(), z_seq.float().transpose(0, 1))
        if isinstance(out, dict):
            return out
        return {"loss": out}


class SpatialSoftmax(nn.Module):
    """2D spatial softmax -> expected (x, y) keypoints (identical to repo models.SpatialSoftmax)."""

    def __init__(self, height: int, width: int, temperature: float = 1.0) -> None:
        super().__init__()
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height), torch.linspace(-1.0, 1.0, width), indexing="ij"
        )
        self.register_buffer("pos_x", pos_x.reshape(-1))
        self.register_buffer("pos_y", pos_y.reshape(-1))
        self.log_temp = nn.Parameter(torch.tensor(float(temperature)).log())

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        temp = self.log_temp.exp().clamp(0.05, 10.0)
        attn = F.softmax(feat.reshape(b, c, h * w) / temp, dim=-1)
        exp_x = torch.sum(attn * self.pos_x[None, None, :], dim=-1)
        exp_y = torch.sum(attn * self.pos_y[None, None, :], dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)


def extract_bimanual_proprio(obs: dict[str, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [
            obs["robot0_eef_pos"].astype(np.float32),
            obs["robot0_gripper_qpos"].astype(np.float32),
            obs["robot1_eef_pos"].astype(np.float32),
            obs["robot1_gripper_qpos"].astype(np.float32),
        ],
        axis=-1,
    )  # 10-D


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------


class TriCamBimanualINTACT(nn.Module):
    """Baseline (exact): 3-cam ResNet18 + SpatialSoftmax keypoints + 10-D proprio -> SADL + 4-slot INTACT."""

    uses_lock = False
    uses_spatial = False

    def __init__(self, proprio_dim: int = 10, embed_dim: int = 256, chunk_steps: int = 4, pretrained: bool = True) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.chunk_steps = chunk_steps
        self.act_dim = chunk_steps * 14
        self.cap: list | None = None  # latent capture (eval only)

        self.trunk = timm.create_model("resnet18", pretrained=pretrained, features_only=True, out_indices=(2, 3))
        self.kp_reduce = nn.Conv2d(128, 48, kernel_size=1)
        self.ssm = SpatialSoftmax(16, 16)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        self.pr_mlp = nn.Sequential(nn.Linear(proprio_dim, 128), nn.LayerNorm(128), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Linear(352 * 3 + 128, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, embed_dim)
        )
        self.projector = MLP(embed_dim, 1024, embed_dim, norm_fn=nn.BatchNorm1d)
        self.action_encoder = Embedder(input_dim=self.act_dim, emb_dim=embed_dim)
        self.predictor = ARPredictor(
            num_frames=3, depth=3, heads=8, mlp_dim=1024, input_dim=embed_dim, hidden_dim=embed_dim, dim_head=32
        )
        self.pred_proj = MLP(embed_dim, 1024, embed_dim, norm_fn=nn.BatchNorm1d)
        self.intent_actor = IntentActionActor(
            embed_dim=embed_dim, action_emb_dim=embed_dim, action_dim=self.act_dim, hidden_dim=1024, depth=3
        )
        self.task_tangent = nn.Sequential(
            nn.Linear(embed_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, embed_dim)
        )

    # -- episode state (no-op for stateless models) --
    def reset_state(self) -> None:
        pass

    def _prep(self, av: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor) -> torch.Tensor:
        cams = torch.cat([av, w0, w1], dim=0).float().div_(255.0)
        return (cams - self.mean) / self.std

    def encode_obs(self, av, w0, w1, pr):
        seq = av.ndim == 5
        if seq:
            b, t = av.shape[:2]
            av, w0, w1, pr = av.flatten(0, 1), w0.flatten(0, 1), w1.flatten(0, 1), pr.flatten(0, 1)
        f2, f3 = self.trunk(self._prep(av, w0, w1))
        feat = torch.cat([self.ssm(self.kp_reduce(f2)), f3.mean(dim=(-2, -1))], dim=-1)
        fa, fw0, fw1 = feat.chunk(3, dim=0)
        h = self.fuse(torch.cat([fa, fw0, fw1, self.pr_mlp(pr.float())], dim=-1))
        z = self.projector(h)
        if seq:
            return h.view(b, t, -1), z.view(b, t, -1)
        return h, z

    def encode_seq(self, av, w0, w1, pr, state: dict | None = None):
        h, z = self.encode_obs(av, w0, w1, pr)
        return h, z, {}

    def _encode_step(self, av, w0, w1, pr, fresh: torch.Tensor):
        return self.encode_obs(av, w0, w1, pr)

    @torch.inference_mode()
    def act_closed_loop(self, av, w0, w1, pr, prev_a) -> torch.Tensor:
        """(av,w0,w1: uint8 [B,3,128,128], pr: [B,10] normalised, prev_a: [B,56]) -> [B,4,14] in [-1,1].

        A plan whose ``prev_a`` is all-zero is an episode start (the rollout passes zeros on plan 0), which
        also resets any recurrent target lock, in addition to the explicit ``reset_state()``.
        """
        fresh = prev_a.abs().amax(dim=-1) == 0
        h, z = self._encode_step(av, w0, w1, pr, fresh)
        if self.cap is not None:
            self.cap.append((h.detach().float(), z.detach().float()))
        m = self.task_tangent(z.float())
        pe = self.action_encoder(prev_a[:, None, :].float())[:, 0]
        a = self.intent_actor.action_mean(z.float(), m, pe)
        return a.view(-1, self.chunk_steps, 14).clamp(-1.0, 1.0)


class XAttnBlock(nn.Module):
    """Pre-LN cross-attention block (queries attend keys/values) + FFN."""

    def __init__(self, dim: int = 128, heads: int = 4, ffn_mult: int = 2) -> None:
        super().__init__()
        assert dim % heads == 0
        self.h, self.dh = heads, dim // heads
        self.ln_q, self.ln_kv, self.ln_f = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(dim, dim) for _ in range(4))
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_mult * dim), nn.GELU(), nn.Linear(ffn_mult * dim, dim))

    def forward(self, q: torch.Tensor, kv: torch.Tensor, return_attn: bool = False):
        b, nq, d = q.shape
        nk = kv.shape[1]
        qn, kvn = self.ln_q(q), self.ln_kv(kv)
        qh = self.wq(qn).view(b, nq, self.h, self.dh).transpose(1, 2)
        kh = self.wk(kvn).view(b, nk, self.h, self.dh).transpose(1, 2)
        vh = self.wv(kvn).view(b, nk, self.h, self.dh).transpose(1, 2)
        if return_attn:
            att = ((qh @ kh.transpose(-1, -2)) / math.sqrt(self.dh)).softmax(-1)
            o = att @ vh.to(att.dtype) if att.dtype != vh.dtype else att @ vh
        else:
            att = None
            o = F.scaled_dot_product_attention(qh, kh, vh)
        o = o.transpose(1, 2).reshape(b, nq, d)
        x = q + self.wo(o.to(q.dtype) if o.dtype != q.dtype else o)
        x = x + self.ffn(self.ln_f(x))
        return x, att


def _pos_features(h: int, w: int, device, n_freq: int = 4) -> torch.Tensor:
    """Normalised image-plane (x, y) in [-1, 1] + sinusoidal harmonics -> [h*w, 2 + 4*n_freq]."""
    ys = torch.linspace(-1.0, 1.0, h, device=device)
    xs = torch.linspace(-1.0, 1.0, w, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    feats = [gx, gy]
    for k in range(1, n_freq + 1):
        feats += [torch.sin(math.pi * k * gx), torch.cos(math.pi * k * gx)]
        feats += [torch.sin(math.pi * k * gy), torch.cos(math.pi * k * gy)]
    return torch.stack(feats, dim=-1).reshape(h * w, -1)


class TargetLock(nn.Module):
    """Recurrent Target Identity Locking.

    q_0 = target_query(F_0, proprio_0)
    s_t = CrossAttn(q_prev, F_t, F_t);  cand = GRU([s_t, proprio_t, s_t * q_prev], q_prev)
    q_t = q_prev + g * (cand - q_prev),   g = sigmoid(MLP([s_t, q_prev, peak_attn]))   (confidence gate)
    The gate bias starts open (+1.5) so after a yank the lock can re-acquire the moved target.
    """

    def __init__(self, dim: int = 128, heads: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.init_query = nn.Parameter(torch.zeros(1, 1, dim))
        self.init_cond = nn.Linear(dim, dim)
        self.init_attn = XAttnBlock(dim, heads)
        self.init_out = nn.LayerNorm(dim)
        self.upd_attn = XAttnBlock(dim, heads)
        self.gru = nn.GRUCell(3 * dim, dim)
        self.gate = nn.Sequential(nn.Linear(2 * dim + 1, dim), nn.GELU(), nn.Linear(dim, 1))
        nn.init.normal_(self.init_query, std=0.02)
        nn.init.constant_(self.gate[-1].bias, 1.5)

    def init(self, tok: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
        q = self.init_query.expand(tok.shape[0], -1, -1) + self.init_cond(pe)[:, None]
        q, _ = self.init_attn(q, tok)
        return self.init_out(q[:, 0]).float()

    def update(self, q_prev: torch.Tensor, tok: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
        q_prev = q_prev.to(pe.dtype) if q_prev.dtype != pe.dtype and pe.dtype != torch.float32 else q_prev
        s, att = self.upd_attn(q_prev[:, None], tok, return_attn=True)
        s = s[:, 0]
        peak = att.mean(1).amax(dim=-1)  # [N,1] -> max attention mass on a single token
        cand = self.gru(torch.cat([s, pe, s * q_prev], dim=-1).float(), q_prev.float())
        g = torch.sigmoid(self.gate(torch.cat([s, q_prev, peak], dim=-1).float()))
        return (q_prev.float() + g * (cand - q_prev.float())).float()


class TriCamBimanualSpatial(TriCamBimanualINTACT):
    """P (+ optional K): spatial instance-query CNN replacing SpatialSoftmax; optional recurrent lock."""

    uses_spatial = True

    def __init__(
        self,
        proprio_dim: int = 10,
        embed_dim: int = 256,
        chunk_steps: int = 4,
        pretrained: bool = True,
        use_lock: bool = False,
        tok_dim: int = 128,
        heads: int = 4,
        layers: int = 2,
        n_slots: int = 4,
    ) -> None:
        super().__init__(proprio_dim, embed_dim, chunk_steps, pretrained)
        del self.kp_reduce, self.ssm, self.fuse
        self.uses_lock = use_lock
        self.tok_dim, self.n_slots = tok_dim, n_slots
        self._q: torch.Tensor | None = None

        self.tok_proj = nn.Conv2d(128, tok_dim, kernel_size=1)
        self.tok_norm = nn.LayerNorm(tok_dim)
        self.pos_mlp = nn.Linear(2 + 16, tok_dim)
        self.cam_emb = nn.Embedding(3, tok_dim)
        self.ctx_proj = nn.Sequential(nn.Linear(256 * 3, tok_dim), nn.LayerNorm(tok_dim), nn.GELU())
        self.q_embed = nn.Parameter(torch.zeros(n_slots, tok_dim))
        nn.init.normal_(self.q_embed, std=0.02)
        cond_dim = 128 + (tok_dim if use_lock else 0)
        self.q_cond = nn.Sequential(nn.Linear(cond_dim, 256), nn.GELU(), nn.Linear(256, n_slots * tok_dim))
        self.blocks = nn.ModuleList([XAttnBlock(tok_dim, heads) for _ in range(layers)])
        fuse_in = n_slots * tok_dim + tok_dim + 128 + (tok_dim if use_lock else 0)
        self.fuse = nn.Sequential(nn.Linear(fuse_in, 512), nn.LayerNorm(512), nn.GELU(), nn.Linear(512, embed_dim))
        if use_lock:
            self.lock = TargetLock(tok_dim, heads)

    # ---- state ----
    def reset_state(self) -> None:
        self._q = None

    # ---- encoder pieces ----
    def _enc_flat(self, av, w0, w1, pr):
        """flat [N,...] -> tokens [N,768,D], pooled ctx [N,D], proprio emb [N,128]."""
        n = av.shape[0]
        f2, f3 = self.trunk(self._prep(av, w0, w1))
        t = self.tok_proj(f2)  # [3N, D, 16, 16]
        hh, ww = t.shape[-2:]
        tok = self.tok_norm(t.flatten(2).transpose(1, 2))  # [3N, 256, D]
        tok = tok + self.pos_mlp(_pos_features(hh, ww, tok.device).to(tok.dtype))[None]
        tok = tok.view(3, n, hh * ww, -1).permute(1, 0, 2, 3)  # [N,3,256,D]
        tok = tok + self.cam_emb.weight.to(tok.dtype)[None, :, None, :]
        tok = tok.reshape(n, 3 * hh * ww, -1)
        pooled = f3.mean(dim=(-2, -1)).view(3, n, -1).permute(1, 0, 2).reshape(n, -1)
        return tok, self.ctx_proj(pooled), self.pr_mlp(pr.float())

    def _slots_fuse(self, tok, ctx, pe, q_t, need_attn: bool):
        n = tok.shape[0]
        cond = pe if q_t is None else torch.cat([pe, q_t.to(pe.dtype)], dim=-1)
        x = self.q_embed[None] + self.q_cond(cond).view(n, self.n_slots, -1)
        att = None
        for i, blk in enumerate(self.blocks):
            last = i == len(self.blocks) - 1
            x, a = blk(x, tok, return_attn=(need_attn and last))
            if last:
                att = a
        parts = [x.flatten(1), ctx, pe] + ([q_t.to(x.dtype)] if q_t is not None else [])
        h = self.fuse(torch.cat([p.to(x.dtype) for p in parts], dim=-1))
        return h, self.projector(h), att

    def lock_seq(self, tok, pe, q, hp, hold=None):
        """Run the recurrent lock over [B,T,...] tokens.  q:[B,D] start state, hp:[B] bool 'q is a real prev state'.

        hold:[B,T] bool -> step is skipped (state kept; used for masked burn-in padding).  Returns (q_seq[B,T,D], q, hp).
        """
        outs = []
        for t in range(tok.shape[1]):
            qi = self.lock.init(tok[:, t], pe[:, t])
            qu = self.lock.update(q, tok[:, t], pe[:, t])
            new = torch.where(hp[:, None], qu, qi)
            if hold is not None:
                new = torch.where(hold[:, t, None], q, new)
                hp = torch.where(hold[:, t], hp, torch.ones_like(hp))
            else:
                hp = torch.ones_like(hp)
            q = new
            outs.append(q)
        return torch.stack(outs, dim=1), q, hp

    def encode_seq(self, av, w0, w1, pr, state: dict | None = None):
        b, t = av.shape[:2]
        tok, ctx, pe = self._enc_flat(av.flatten(0, 1), w0.flatten(0, 1), w1.flatten(0, 1), pr.flatten(0, 1))
        q_flat = None
        if self.uses_lock:
            dev = tok.device
            q0 = state["q"] if state else torch.zeros(b, self.tok_dim, device=dev)
            hp0 = state["has_prev"] if state else torch.zeros(b, dtype=torch.bool, device=dev)
            q_seq, _, _ = self.lock_seq(tok.view(b, t, *tok.shape[1:]), pe.view(b, t, -1), q0.float(), hp0)
            q_flat = q_seq.flatten(0, 1)
        h, z, att = self._slots_fuse(tok, ctx, pe, q_flat, need_attn=self.training)
        return h.view(b, t, -1), z.view(b, t, -1), {"attn": att}

    @torch.no_grad()
    def burn_in(self, av, w0, w1, pr, valid: torch.Tensor, chunk: int = 8) -> dict:
        """Causal prefix burn-in (no grad).  valid:[B,nb] bool marks real (>=0) plan indices; invalid steps are held."""
        b, nb = valid.shape
        dev = valid.device
        q = torch.zeros(b, self.tok_dim, device=dev)
        hp = torch.zeros(b, dtype=torch.bool, device=dev)
        for s in range(0, nb, chunk):
            e = min(nb, s + chunk)
            n = e - s
            tok, _, pe = self._enc_flat(
                av[:, s:e].flatten(0, 1), w0[:, s:e].flatten(0, 1), w1[:, s:e].flatten(0, 1), pr[:, s:e].flatten(0, 1)
            )
            _, q, hp = self.lock_seq(tok.view(b, n, *tok.shape[1:]), pe.view(b, n, -1), q, hp, hold=~valid[:, s:e])
        return {"q": q.detach(), "has_prev": hp}

    def encode_obs(self, av, w0, w1, pr):
        if av.ndim == 5:  # sequence from a clean episode start (no external state)
            h, z, _ = self.encode_seq(av, w0, w1, pr, None)
            return h, z
        return self._encode_step(av, w0, w1, pr, torch.ones(av.shape[0], dtype=torch.bool, device=av.device))

    def _encode_step(self, av, w0, w1, pr, fresh: torch.Tensor):
        tok, ctx, pe = self._enc_flat(av, w0, w1, pr)
        q_t = None
        if self.uses_lock:
            b = av.shape[0]
            if self._q is None or self._q.shape[0] != b:
                q_prev = torch.zeros(b, self.tok_dim, device=av.device)
                hp = torch.zeros(b, dtype=torch.bool, device=av.device)
            else:
                q_prev, hp = self._q, ~fresh
            qi = self.lock.init(tok, pe)
            qu = self.lock.update(q_prev, tok, pe)
            q_t = torch.where(hp[:, None], qu, qi)
            self._q = q_t.detach()
        h, z, _ = self._slots_fuse(tok, ctx, pe, q_t, need_attn=False)
        return h, z


def slot_diversity_loss(att: torch.Tensor | None, margin: float = 0.85) -> torch.Tensor | None:
    """Query-collapse penalty: hinge on pairwise cosine of the S slot attention maps. att:[N,heads,S,Nk]."""
    if att is None:
        return None
    a = F.normalize(att.float().mean(1), dim=-1)  # [N,S,Nk]
    cos = a @ a.transpose(1, 2)
    s = cos.shape[-1]
    iu = torch.triu_indices(s, s, 1, device=cos.device)
    return F.relu(cos[:, iu[0], iu[1]] - margin).mean()


# --------------------------------------------------------------------------------------
# Arm presets
# --------------------------------------------------------------------------------------


@dataclass
class ArmCfg:
    name: str
    mix: str  # clean28 | clean96 | x | y
    steps: int = 2000
    spatial: bool = False  # P
    lock: bool = False  # K
    roll: bool = False  # R
    recovery: bool = False  # Y (documentation flag; mix == "y")
    horizon: int = 4
    roll_w: float = 0.5
    roll_sadl_w: float = 0.5
    roll_tan_w: float = 0.25
    div_w: float = 0.05
    lr: float = 6e-4
    wd: float = 1e-3
    batch: int = 64


ARMS: dict[str, ArmCfg] = {
    "B0": ArmCfg("B0", "clean28", steps=750),
    "B1": ArmCfg("B1", "clean28"),
    "B2": ArmCfg("B2", "clean96"),
    "X": ArmCfg("X", "x"),
    "XP": ArmCfg("XP", "x", spatial=True),
    "XPK": ArmCfg("XPK", "x", spatial=True, lock=True),
    "XPR": ArmCfg("XPR", "x", spatial=True, roll=True),
    "XPKR": ArmCfg("XPKR", "x", spatial=True, lock=True, roll=True),
    "XPKY": ArmCfg("XPKY", "y", spatial=True, lock=True, recovery=True),
    "XPKRY": ArmCfg("XPKRY", "y", spatial=True, lock=True, roll=True, recovery=True),
}
MIX_COUNTS = {
    "clean28": {"clean": 28},
    "clean96": {"clean": 96},
    "x": {"clean": 48, "clutter": 48},
    "y": {"clean": 36, "clutter": 36, "clean_perturb": 12, "clutter_perturb": 12},
}


def build_model(cfg: ArmCfg, pretrained: bool = True) -> TriCamBimanualINTACT:
    if cfg.spatial:
        return TriCamBimanualSpatial(pretrained=pretrained, use_lock=cfg.lock)
    return TriCamBimanualINTACT(pretrained=pretrained)


# --------------------------------------------------------------------------------------
# Demo pool: container, bundle IO, deterministic arm selection
# --------------------------------------------------------------------------------------


@dataclass
class DemoPool:
    av: np.ndarray  # uint8 [Ntot,3,H,W]
    w0: np.ndarray
    w1: np.ndarray
    pr: np.ndarray  # float32 [Ntot,10] (raw)
    act: np.ndarray  # float32 [Ntot,14]
    offsets: np.ndarray  # int64 [N+1]
    kind: np.ndarray  # '<U20' [N]
    seed: np.ndarray  # int64 [N]
    meta: list = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.kind)

    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def subset(self, idx: list[int]) -> "DemoPool":
        rows = [np.arange(self.offsets[i], self.offsets[i + 1]) for i in idx]
        sel = np.concatenate(rows)
        lens = np.array([len(r) for r in rows], dtype=np.int64)
        return DemoPool(
            av=self.av[sel], w0=self.w0[sel], w1=self.w1[sel], pr=self.pr[sel], act=self.act[sel],
            offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
            kind=self.kind[idx], seed=self.seed[idx], meta=[self.meta[i] for i in idx] if self.meta else [],
        )


def pool_from_episodes(eps: list[dict[str, Any]]) -> DemoPool:
    lens = np.array([len(e["act"]) for e in eps], dtype=np.int64)
    return DemoPool(
        av=np.concatenate([e["av"] for e in eps]).astype(np.uint8),
        w0=np.concatenate([e["w0"] for e in eps]).astype(np.uint8),
        w1=np.concatenate([e["w1"] for e in eps]).astype(np.uint8),
        pr=np.concatenate([e["pr"] for e in eps]).astype(np.float32),
        act=np.concatenate([e["act"] for e in eps]).astype(np.float32),
        offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64),
        kind=np.array([e["kind"] for e in eps]),
        seed=np.array([e["seed"] for e in eps], dtype=np.int64),
        meta=[e.get("meta", {}) for e in eps],
    )


def save_bundle(pool: DemoPool, path: str) -> None:
    d = dict(
        av=pool.av, w0=pool.w0, w1=pool.w1, pr=pool.pr, act=pool.act, offsets=pool.offsets,
        kind=pool.kind, seed=pool.seed, meta_json=np.array(json.dumps(pool.meta)),
    )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if str(path).endswith(".pt"):
        torch.save(d, path)
    else:
        np.savez(path, **d)  # uncompressed -> fast load


def load_bundle(path: str) -> DemoPool:
    path = fetch_if_gcs(path)
    if str(path).endswith(".pt"):
        d = torch.load(path, weights_only=False)
    else:
        d = np.load(path, allow_pickle=False)
    return DemoPool(
        av=np.asarray(d["av"]), w0=np.asarray(d["w0"]), w1=np.asarray(d["w1"]), pr=np.asarray(d["pr"]),
        act=np.asarray(d["act"]), offsets=np.asarray(d["offsets"]), kind=np.asarray(d["kind"]),
        seed=np.asarray(d["seed"]), meta=json.loads(str(np.asarray(d["meta_json"]))),
    )


def select_demo_indices(kind: np.ndarray, mix: str) -> list[int]:
    """Deterministic prefix selection per kind so arms share the same demos (X's 48 clean == B2's first 48 ...)."""
    out: list[int] = []
    for k, need in MIX_COUNTS[mix].items():
        have = [i for i, kk in enumerate(kind) if kk == k]
        if len(have) < need:
            extra = " (B2 needs 96 clean: regenerate with --n-clean 96)" if mix == "clean96" else ""
            raise ValueError(f"mix '{mix}' needs {need} '{k}' demos but the pool has {len(have)}{extra}")
        out += have[:need]
    return out


# --------------------------------------------------------------------------------------
# MuJoCo / robosuite (lazy)
# --------------------------------------------------------------------------------------
_ENV_CLS = None
_ENV_CACHE: dict[tuple[str, int], Any] = {}


def _setup_mujoco_runtime() -> None:
    os.makedirs("./.tmp_mujoco", exist_ok=True)
    os.environ.setdefault("TMPDIR", "./.tmp_mujoco")
    os.environ.setdefault("MUJOCO_GL", "egl")
    tempfile.tempdir = "./.tmp_mujoco"
    orig = logging.FileHandler

    class _SafeFH(orig):  # type: ignore[misc, valid-type]
        def __init__(self, filename, *a, **k):
            fn = str(filename)
            if fn.startswith("/tmp/"):
                fn = "./.tmp_mujoco/" + os.path.basename(fn)
            super().__init__(fn, *a, **k)

    if logging.FileHandler is orig:
        logging.FileHandler = _SafeFH  # type: ignore[misc]


def _get_env_cls():
    global _ENV_CLS
    if _ENV_CLS is not None:
        return _ENV_CLS
    _setup_mujoco_runtime()
    from robosuite.environments.manipulation.two_arm_env import TwoArmEnv
    from robosuite.models.arenas import TableArena
    from robosuite.models.objects import BoxObject
    from robosuite.models.tasks import ManipulationTask
    import robosuite.utils.transform_utils as T

    class RedBlockHandoffEnv(TwoArmEnv):
        """White table + red bar + blue pad.  distractor_mode: none | locked (eval, identical to baseline) | random (train)."""

        def __init__(self, distractor_mode: str = "none", n_random: int = 2, **kwargs) -> None:
            assert distractor_mode in ("none", "locked", "random")
            self.distractor_mode = distractor_mode
            self.n_random = n_random
            self.last_layout: dict | None = None
            super().__init__(**kwargs)

        def _load_model(self) -> None:
            super()._load_model()
            for robot, rotation, offset in zip(self.robots, (np.pi / 2, -np.pi / 2), (-0.25, 0.25)):
                xpos = robot.robot_model.base_xpos_offset["table"](0.8)
                rot = np.array((0.0, 0.0, rotation))
                xpos = T.euler2mat(rot) @ np.array(xpos) + np.array((0.0, offset, 0.0))
                robot.robot_model.set_base_xpos(xpos)
                robot.robot_model.set_base_ori(rot)
            arena = TableArena(table_full_size=(0.85, 0.95, 0.05), table_offset=(0.0, 0.0, 0.8))
            arena.set_origin([0.0, 0.0, 0.0])
            for g in arena.worldbody.findall(".//geom"):
                if g.get("name") in ("table_visual", "table_collision"):
                    g.set("rgba", "0.95 0.95 0.96 1")
                    if "material" in g.attrib:
                        del g.attrib["material"]
            arena.set_camera(camera_name="agentview", pos=[0.74, 0.0, 1.32], quat=[0.638, 0.304, 0.304, 0.638])
            self.red_block = BoxObject(
                name="red_block", size=[0.017, 0.070, 0.022], rgba=[0.90, 0.13, 0.13, 1.0],
                density=240.0, friction=[2.2, 0.04, 0.01],
            )
            self.blue_pad = BoxObject(
                name="blue_pad", size=[0.065, 0.085, 0.002], rgba=[0.14, 0.42, 0.90, 1.0], joints=None, obj_type="visual"
            )
            objs = [self.red_block, self.blue_pad]
            self.distractors = []
            if self.distractor_mode == "locked":
                for k, col in enumerate(LOCKED_DISTRACTOR_RGBA):
                    d = BoxObject(name=f"dist_{k}", size=[0.017, 0.070, 0.022], rgba=list(col), density=240.0)
                    self.distractors.append(d)
                    objs.append(d)
            elif self.distractor_mode == "random":
                for k in range(self.n_random):
                    d = BoxObject(name=f"dist_{k}", size=[0.017, 0.070, 0.022], rgba=[0.90, 0.13, 0.13, 1.0], density=240.0)
                    self.distractors.append(d)
                    objs.append(d)
            self.model = ManipulationTask(
                mujoco_arena=arena, mujoco_robots=[r.robot_model for r in self.robots], mujoco_objects=objs
            )
            pad_body = self.model.worldbody.find('.//body[@name="blue_pad_main"]')
            if pad_body is not None:
                pad_body.set("pos", "0.00 0.22 0.802")

        def _reset_internal(self) -> None:
            super()._reset_internal()
            bx = np.random.uniform(-0.07, 0.07)
            by = np.random.uniform(-0.19, -0.11)
            self.sim.data.set_joint_qpos(self.red_block.joints[0], np.array([bx, by, 0.824, 1.0, 0.0, 0.0, 0.0]))
            self.last_layout = None
            if self.distractor_mode == "locked":
                for d, (dx, dy) in zip(self.distractors, LOCKED_DISTRACTOR_XY):
                    self.sim.data.set_joint_qpos(d.joints[0], np.array([dx, dy, 0.824, 1.0, 0.0, 0.0, 0.0]))
            elif self.distractor_mode == "random":
                lay = sample_clutter_layout(np.random, float(bx), float(by), n=len(self.distractors))
                for d, (dx, dy), rgb in zip(self.distractors, lay["pos"], lay["rgb"]):
                    self.sim.data.set_joint_qpos(d.joints[0], np.array([dx, dy, 0.824, 1.0, 0.0, 0.0, 0.0]))
                    bid = self.sim.model.body_name2id(d.root_body)
                    # recolor only the visual geoms (group 1); collision geoms stay untouched
                    for gid in np.where((self.sim.model.geom_bodyid == bid) & (self.sim.model.geom_group == 1))[0]:
                        self.sim.model.geom_rgba[gid] = [rgb[0], rgb[1], rgb[2], 1.0]
                lay["target_xy"] = (float(bx), float(by))
                self.last_layout = lay

        def reward(self, action=None) -> float:
            return 1.0 if self._check_success() else 0.0

        def _check_success(self) -> bool:
            bpos = self.sim.data.body_xpos[self.sim.model.body_name2id(self.red_block.root_body)]
            pad_xy = np.array([0.00, 0.22])
            on_pad = np.linalg.norm(bpos[:2] - pad_xy) < 0.065 and (0.80 < bpos[2] < 0.86)
            arm0_away = np.linalg.norm(self._eef0_xpos - bpos) > 0.14
            return bool(on_pad and arm0_away)

    _ENV_CLS = RedBlockHandoffEnv
    return _ENV_CLS


def make_env(mode: str = "none", n_random: int = 2):
    """Cached env.  mode: 'none' (clean) | 'locked' (eval clutter, 2 identical reds) | 'random' (train clutter, n_random)."""
    key = (mode, n_random if mode == "random" else 0)
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    cls = _get_env_cls()
    from robosuite.controllers import load_controller_config

    env = cls(
        distractor_mode=mode, n_random=n_random,
        robots=["Panda", "Panda"], env_configuration="single-arm-opposed",
        controller_configs=load_controller_config(default_controller="OSC_POSE"),
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        camera_names=["agentview", "robot0_eye_in_hand", "robot1_eye_in_hand"],
        camera_heights=128, camera_widths=128, control_freq=20, ignore_done=True,
    )
    _ENV_CACHE[key] = env
    return env


def close_envs() -> None:
    for e in _ENV_CACHE.values():
        try:
            e.close()
        except Exception:
            pass
    _ENV_CACHE.clear()


# --------------------------------------------------------------------------------------
# Expert demos
# --------------------------------------------------------------------------------------


def collect_expert_episode(
    env, seed: int, perturb_step: int | None = None, perturb_delta: np.ndarray | None = None, max_dist_move: float = 0.03
) -> dict[str, Any] | None:
    """Scripted 6-stage expert (baseline logic).  Returns None unless the demo is physically valid:

    success (stage==6, hold>=5, env._check_success()), requested perturbation actually applied, and no
    distractor displaced by more than ``max_dist_move`` (xy).
    """
    np.random.seed(seed)
    obs = env.reset()
    bid = env.sim.model.body_name2id(env.red_block.root_body)
    dist_ids = [env.sim.model.body_name2id(d.root_body) for d in getattr(env, "distractors", [])]
    dist0 = [env.sim.data.body_xpos[i][:2].copy() for i in dist_ids]
    layout = getattr(env, "last_layout", None)

    av_l, w0_l, w1_l, pr_l, act_l = [], [], [], [], []
    stage, hold = 0, 0
    suspended_q = None
    applied = False

    for t in range(EP_STEPS):
        if perturb_step is not None and t == perturb_step and stage in (0, 1):
            q = env.sim.data.get_joint_qpos(env.red_block.joints[0]).copy()
            q[:3] += perturb_delta
            q[3:] = np.array([1.0, 0.0, 0.0, 0.0])
            suspended_q = q.copy()
            applied = True
        if suspended_q is not None and stage in (0, 1) and hold < 4:
            env.sim.data.set_joint_qpos(env.red_block.joints[0], suspended_q)
            env.sim.data.set_joint_qvel(env.red_block.joints[0], np.zeros(6))
            env.sim.forward()

        bpos = env.sim.data.body_xpos[bid].copy()
        bmat = env.sim.data.body_xmat[bid].reshape(3, 3)
        y_axis = bmat[:, 1]
        if y_axis[1] < 0:
            y_axis = -y_axis
        end0 = bpos - 0.044 * y_axis
        end1 = bpos + 0.044 * y_axis
        p0 = env._eef0_xpos.copy()
        p1 = env._eef1_xpos.copy()

        if stage == 0:
            t0 = end0 + np.array([0.0, 0.0, 0.065]); t1 = np.array([0.0, 0.24, 1.00]); g0, g1 = -1.0, -1.0
            if np.linalg.norm(p0 - t0) < 0.022:
                stage = 1; hold = 0
        elif stage == 1:
            t0 = end0 + np.array([0.0, 0.0, -0.004]); t1 = np.array([0.0, 0.20, 0.99])
            g0 = 1.0 if np.linalg.norm(p0 - t0) < 0.020 else -1.0
            g1 = -1.0
            if g0 > 0:
                hold += 1
                if hold >= 9:
                    stage = 2; hold = 0; suspended_q = None
        elif stage == 2:
            t0 = np.array([0.0, -0.044, 0.97]); t1 = end1 + np.array([0.0, 0.0, 0.060]); g0, g1 = 1.0, -1.0
            if np.linalg.norm(p0 - t0) < 0.022 and np.linalg.norm(p1 - t1) < 0.025:
                stage = 3; hold = 0
        elif stage == 3:
            t0 = np.array([0.0, -0.044, 0.97]); t1 = end1 + np.array([0.0, 0.0, -0.004]); g0 = 1.0
            g1 = 1.0 if np.linalg.norm(p1 - t1) < 0.020 else -1.0
            if g1 > 0:
                hold += 1
                if hold >= 10:
                    stage = 4; hold = 0
        elif stage == 4:
            t0 = np.array([0.0, -0.28, 1.02]); t1 = np.array([0.0, 0.25, 0.90]); g0, g1 = -1.0, 1.0
            if np.linalg.norm(p1 - t1) < 0.025 and p0[1] < -0.18:
                stage = 5; hold = 0
        elif stage == 5:
            t0 = np.array([0.0, -0.30, 1.02]); t1 = np.array([0.0, 0.23, 0.822]); g0, g1 = -1.0, 1.0
            if bpos[2] < 0.846:
                hold += 1
                if hold >= 5:
                    stage = 6; hold = 0
        else:
            t0 = np.array([0.0, -0.30, 1.02]); t1 = np.array([0.0, 0.28, 0.94]); g0, g1 = -1.0, -1.0
            hold += 1

        a0 = np.concatenate([np.clip(14.0 * (t0 - p0), -1.0, 1.0), np.zeros(3), [g0]])
        a1 = np.concatenate([np.clip(14.0 * (t1 - p1), -1.0, 1.0), np.zeros(3), [g1]])
        act = np.concatenate([a0, a1]).astype(np.float32)

        av_l.append(np.transpose(obs["agentview_image"], (2, 0, 1)).copy())
        w0_l.append(np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1)).copy())
        w1_l.append(np.transpose(obs["robot1_eye_in_hand_image"], (2, 0, 1)).copy())
        pr_l.append(extract_bimanual_proprio(obs))
        act_l.append(act)

        obs, _, _, _ = env.step(act.astype(np.float64))
        if stage == 6 and hold >= 5 and env._check_success():
            if perturb_step is not None and not applied:
                return None
            moved = max(
                [float(np.linalg.norm(env.sim.data.body_xpos[i][:2] - d0)) for i, d0 in zip(dist_ids, dist0)] or [0.0]
            )
            if moved > max_dist_move:
                return None
            return {
                "av": np.stack(av_l), "w0": np.stack(w0_l), "w1": np.stack(w1_l),
                "pr": np.stack(pr_l), "act": np.stack(act_l),
                "meta": {
                    "n_dist": len(dist_ids),
                    "layout": None if layout is None else {k: (np.asarray(v).tolist() if k in ("pos", "rgb", "target_xy") else v) for k, v in layout.items()},
                    "perturb_step": perturb_step, "perturb_delta": None if perturb_delta is None else [float(x) for x in perturb_delta],
                    "success_verified": True, "distractor_moved_m": moved,
                },
            }
    return None


def collect_pool(n_clean: int, n_clutter: int, n_recovery: int, log=print) -> DemoPool:
    """Collect clean / clutter / recovery demos with unique seeds (never in the locked eval range)."""
    plan = [
        ("clean", n_clean),
        ("clutter", n_clutter),
        ("clean_perturb", n_recovery // 2),
        ("clutter_perturb", n_recovery - n_recovery // 2),
    ]
    eps: list[dict[str, Any]] = []
    for kind, need in plan:
        got, attempts = 0, 0
        while got < need and attempts < max(40, need * 8):
            seed = SEED_BASE[kind] + attempts
            attempts += 1
            assert not (LOCKED_EVAL_SEED0 <= seed < LOCKED_EVAL_SEED0 + LOCKED_EVAL_N)
            pstep, pdelta = None, None
            if kind.endswith("perturb"):
                pstep, pdelta = sample_perturbation(np.random.RandomState(seed + 777))
            if kind.startswith("clutter"):
                n_d = 1 + (seed % 3)
                env = make_env("random", n_d)
            else:
                env = make_env("none")
            ep = collect_expert_episode(env, seed, pstep, pdelta)
            if ep is None:
                continue
            ep["kind"], ep["seed"] = kind, seed
            eps.append(ep)
            got += 1
            if got % 8 == 0 or got == need:
                log(f"  [{kind}] {got}/{need} demos (seed={seed}, attempts={attempts})")
        if got < need:
            raise RuntimeError(f"only {got}/{need} valid '{kind}' demos after {attempts} attempts")
    return pool_from_episodes(eps)


# --------------------------------------------------------------------------------------
# GCS helpers
# --------------------------------------------------------------------------------------


def fetch_if_gcs(path: str) -> str:
    if not str(path).startswith("gs://"):
        return path
    local = Path(tempfile.gettempdir()) / "osj_gcs_cache" / Path(path).name
    local.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["gcloud", "storage", "cp", path, str(local)], check=True)
    return str(local)


class GcsSyncer:
    """Non-blocking periodic ``gcloud storage rsync -r`` + blocking final sync.  Failures are logged, never fatal."""

    def __init__(self, uri: str | None, local: Path) -> None:
        self.uri, self.local, self.proc = uri, Path(local), None

    def maybe_start(self) -> None:
        if not self.uri:
            return
        if self.proc is not None and self.proc.poll() is None:
            return
        try:
            self.proc = subprocess.Popen(["gcloud", "storage", "rsync", "-r", str(self.local), self.uri])
        except Exception as e:  # pragma: no cover
            print(f"[gcs] sync start failed: {e}", flush=True)

    def final(self) -> None:
        if not self.uri:
            return
        try:
            if self.proc is not None:
                self.proc.wait()
            subprocess.run(["gcloud", "storage", "rsync", "-r", str(self.local), self.uri], check=False)
        except Exception as e:  # pragma: no cover
            print(f"[gcs] final sync failed: {e}", flush=True)


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------


class DeviceDemos:
    """GPU-resident concatenated demos + vectorised batch sampling (uint8 frames, normalised proprio)."""

    def __init__(self, pool: DemoPool, device: torch.device, pr_mean: np.ndarray, pr_std: np.ndarray) -> None:
        self.dev = device
        self.av = torch.from_numpy(pool.av).to(device)
        self.w0 = torch.from_numpy(pool.w0).to(device)
        self.w1 = torch.from_numpy(pool.w1).to(device)
        self.pr = torch.from_numpy(((pool.pr - pr_mean) / pr_std).astype(np.float32)).to(device)
        self.act = torch.from_numpy(pool.act).to(device)
        self.off = torch.from_numpy(pool.offsets[:-1]).to(device)
        self.len = torch.from_numpy(pool.lengths()).to(device)
        self.n = len(pool)

    def frames(self, d: torch.Tensor, local: torch.Tensor):
        g = self.off[d][:, None] + local
        return self.av[g], self.w0[g], self.w1[g], self.pr[g]

    def chunks(self, d: torch.Tensor, local: torch.Tensor, K: int):
        """demonstrated action chunk and previous chunk for each frame: ([B,T,K*14], [B,T,K*14])."""
        L = self.len[d][:, None, None]
        base = self.off[d][:, None, None]
        ar = torch.arange(K, device=self.dev)
        ci = torch.minimum((local[..., None] + ar).clamp_min(0), L - 1)
        ac = self.act[base + ci].flatten(2)
        src = local[..., None] - K + ar
        valid = (src >= 0)[..., None].float()
        pv = (self.act[base + src.clamp_min(0)] * valid).flatten(2)
        return ac, pv


def sample_batch(D: DeviceDemos, cfg: ArmCfg, B: int, T: int, K: int = 4, burnin_max: int = 12, burn_chunk: int = 8, model=None):
    dev = D.dev
    d = torch.randint(0, D.n, (B,), device=dev)
    L = D.len[d]
    if cfg.lock:
        hi = ((L - (T - 1) * K - 1 + K - 1) // K).clamp_min(1)
        p0 = (torch.rand(B, device=dev) * hi).long()
        local = torch.minimum((p0[:, None] + torch.arange(T, device=dev)) * K, (L - 1)[:, None])
    else:
        hi = (L - (T - 1) * K - 1).clamp_min(1)
        s0 = (torch.rand(B, device=dev) * hi).long()
        local = torch.minimum(s0[:, None] + torch.arange(T, device=dev) * K, (L - 1)[:, None])
    av, w0, w1, pr = D.frames(d, local)
    ac, pv = D.chunks(d, local, K)
    bt = {"av": av, "w0": w0, "w1": w1, "pr": pr, "ac": ac, "pv": pv}
    if cfg.lock:
        nb = int(min(burnin_max, int(p0.max().item())))
        if nb > 0:
            u = p0[:, None] - nb + torch.arange(nb, device=dev)
            valid = u >= 0
            bl = torch.minimum(u.clamp_min(0) * K, (L - 1)[:, None])
            bav, bw0, bw1, bpr = D.frames(d, bl)
            bt["state"] = model.burn_in(bav, bw0, bw1, bpr, valid, chunk=burn_chunk)
        else:
            bt["state"] = None
    return bt


def _cum_tangent_loss(model, z_seq, zhat, weights):
    """Sum_tau w_tau [(1-cos) + 0.25 Huber] between cumulative predicted tangent and sg(z_{2+tau}-z_2)."""
    z2 = z_seq[:, 2].detach().float()
    cur = z2
    dhat = torch.zeros_like(z2)
    total = z2.sum() * 0.0
    for tau in range(zhat.shape[1]):
        dhat = dhat + model.task_tangent(cur.detach())
        tgt = (z_seq[:, 3 + tau].detach().float() - z2)
        nz = tgt.norm(dim=-1) > 1e-4
        if nz.any():
            lc = (1.0 - F.cosine_similarity(dhat[nz], tgt[nz], dim=-1)).mean()
        else:
            lc = dhat.sum() * 0.0
        total = total + weights[tau] * (lc + 0.25 * F.smooth_l1_loss(dhat, tgt, beta=0.05))
        cur = zhat[:, tau].detach().float()
    return total


def compute_loss(model, sadl, sadl_roll, bt, cfg: ArmCfg, step: int, total_steps: int, K: int = 4):
    B, T = bt["av"].shape[:2]
    h_seq, z_seq, aux = model.encode_seq(bt["av"], bt["w0"], bt["w1"], bt["pr"], bt.get("state"))
    act_emb = model.action_encoder(bt["ac"])
    prefix = 3
    starts = list(range(T - prefix))
    ctx = torch.cat([z_seq[:, i : i + prefix] for i in starts], 0)
    ae = torch.cat([act_emb[:, i : i + prefix] for i in starts], 0)
    raw = model.predictor(ctx, ae)
    proj = model.pred_proj(raw.reshape(-1, model.embed_dim)).reshape_as(raw)
    wins = proj.split(B, 0)
    z_pred = torch.cat([wins[0]] + [w[:, -1:] for w in wins[1:]], 1)

    loss_fwd = (z_pred.float() - z_seq[:, 1:].float()).square().mean()
    loss_reg = sadl(h_seq, z_seq)["loss"]

    D = model.embed_dim
    zc = z_seq[:, :-1].reshape(-1, D)
    zn = z_seq[:, 1:].reshape(-1, D)
    ac = bt["ac"][:, :-1].reshape(-1, K * 14)
    pv = bt["pv"][:, :-1]
    if cfg.lock:  # 50% previous-action dropout per sample & frame
        pv = pv * (torch.rand(pv.shape[0], pv.shape[1], 1, device=pv.device) >= 0.5).float()
    pv = pv.reshape(-1, K * 14)
    m_loc = zn - zc
    m_hat = model.task_tangent(zc.detach().float())
    pe = model.action_encoder(pv[:, None, :])[:, 0]
    mu1, ls1 = model.intent_actor(zc.float(), m_loc.float(), pe.float())
    mu2, _ = model.intent_actor(zc.detach().float(), m_hat.float(), pe.float())

    loss_act_loc = 2.5 * F.smooth_l1_loss(mu1.float(), ac.float(), beta=0.02) + 0.2 * (
        0.5 * ((ac.float() - mu1.float()).square() * (-2 * ls1.float()).exp() + 2 * ls1.float()).mean()
    )
    loss_act_tan = 2.5 * F.smooth_l1_loss(mu2.float(), ac.float(), beta=0.02)
    loss_tan = F.smooth_l1_loss(m_hat.float(), m_loc.detach().float(), beta=0.05) + (
        1.0 - F.cosine_similarity(m_hat.float(), m_loc.detach().float(), dim=-1).mean()
    )
    loss = loss_fwd + loss_reg + loss_act_loc + loss_act_tan + loss_tan
    stats = {
        "fwd": loss_fwd.item(), "reg": float(loss_reg.item()), "act_loc": loss_act_loc.item(),
        "act_tan": loss_act_tan.item(), "tan": loss_tan.item(), "mae": (mu2.float() - ac.float()).abs().mean().item(),
    }

    if cfg.roll:
        H = cfg.horizon
        assert T >= 3 + H, "rollout needs T >= 3 + H frames"
        c = z_seq[:, :3]
        preds, raws = [], []
        for k in range(H):
            r = model.predictor(c, act_emb[:, k : k + 3])[:, -1]
            zh = model.pred_proj(r)
            preds.append(zh)
            raws.append(r)
            c = torch.cat([c[:, 1:], zh[:, None]], dim=1)
        zhat = torch.stack(preds, 1)  # [B,H,D]
        rawh = torch.stack(raws, 1)
        w = [0.4, 0.3, 0.2, 0.1][:H] if H == 4 else [1.0 / H] * H
        l_roll = sum(w[k] * (zhat[:, k].float() - z_seq[:, 3 + k].float()).square().mean() for k in range(H))
        l_sadl_r = sadl_roll(rawh, zhat)["loss"]  # FP32 (autocast disabled inside the regularizer)
        l_tan_r = _cum_tangent_loss(model, z_seq, zhat, w)
        loss = loss + cfg.roll_w * l_roll + cfg.roll_sadl_w * l_sadl_r + cfg.roll_tan_w * l_tan_r
        stats.update(roll=l_roll.item(), roll_sadl=float(l_sadl_r.item()), roll_tan=float(l_tan_r.item()))

    if cfg.spatial and model.training:
        div = slot_diversity_loss(aux.get("attn"))
        if div is not None:
            wdiv = cfg.div_w * max(0.0, 1.0 - step / max(1.0, 0.4 * total_steps))
            loss = loss + wdiv * div
            stats["div"] = float(div.item())
    return loss, stats


def train_model(
    pool: DemoPool,
    cfg: ArmCfg,
    *,
    steps: int | None = None,
    batch: int | None = None,
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
    pretrained: bool = True,
    burnin_max: int = 12,
    log_every: int = 150,
    out_dir: Path | None = None,
    syncer: GcsSyncer | None = None,
    sync_every: int = 0,
    log=print,
):
    steps = steps or cfg.steps
    B = batch or cfg.batch
    torch.manual_seed(seed)
    np.random.seed(seed)
    pr_mean = pool.pr.mean(axis=0).astype(np.float32)
    pr_std = np.clip(pool.pr.std(axis=0), 1e-4, None).astype(np.float32)
    D = DeviceDemos(pool, device, pr_mean, pr_std)
    model = build_model(cfg, pretrained=pretrained).to(device)
    sadl = OfficialSADLRegularizer(sigreg_weight=0.06, sadl_weight=0.06).to(device)
    sadl_roll = OfficialSADLRegularizer(sigreg_weight=0.06, sadl_weight=0.06).to(device) if cfg.roll else None
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    T = 3 + cfg.horizon if cfg.roll else 5
    use_amp = device.type == "cuda"
    t_start = time.time()
    model.train()
    hist: list[dict] = []
    for step in range(steps):
        lr = cfg.lr * 0.5 * (1.0 + math.cos(math.pi * step / steps))
        for pg in opt.param_groups:
            pg["lr"] = lr
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            bt = sample_batch(D, cfg, B, T, burnin_max=burnin_max, model=model)
            loss, stats = compute_loss(model, sadl, sadl_roll, bt, cfg, step, steps)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        stats.update(step=step + 1, loss=float(loss.item()), grad_norm=float(gn), lr=lr)
        hist.append(stats)
        if (step + 1) % log_every == 0 or step + 1 == steps:
            log(f"[{cfg.name}] step {step+1}/{steps} loss={stats['loss']:.4f} mae={stats['mae']:.4f} ({time.time()-t_start:.0f}s)")
            if out_dir is not None:
                with open(Path(out_dir) / "train_log.jsonl", "a") as f:
                    f.write(json.dumps(stats) + "\n")
        if out_dir is not None and sync_every and (step + 1) % sync_every == 0 and step + 1 < steps:
            save_ckpt(Path(out_dir) / "ckpt.pt", model, cfg, pr_mean, pr_std)
            if syncer:
                syncer.maybe_start()
    model.eval()
    return model, pr_mean, pr_std, hist


def save_ckpt(path: Path, model, cfg: ArmCfg, pr_mean, pr_std, extra: dict | None = None) -> None:
    torch.save(
        {"model": model.state_dict(), "cfg": dataclasses.asdict(cfg), "pr_mean": pr_mean, "pr_std": pr_std, "extra": extra or {}},
        path,
    )


def load_ckpt(path: str, device: torch.device, pretrained: bool = False):
    ck = torch.load(fetch_if_gcs(path), map_location="cpu", weights_only=False)
    cfg = ArmCfg(**ck["cfg"])
    model = build_model(cfg, pretrained=pretrained)
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), cfg, np.asarray(ck["pr_mean"]), np.asarray(ck["pr_std"])


# --------------------------------------------------------------------------------------
# Evaluation (LOCKED protocol) + diagnostics + latency
# --------------------------------------------------------------------------------------
REGIMES = ("clean", "midair_yank", "clutter_2red")


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def latency_stats(ms: list[float]) -> dict[str, float | None]:
    if not ms:
        return {"p50": None, "p95": None, "p99": None, "max": None, "n": 0}
    a = np.asarray(ms, dtype=np.float64)
    return {
        "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)), "max": float(a.max()), "n": int(len(a)),
    }


def plan_once(model, obs: dict, pr_mean, pr_std, prev_a: np.ndarray, device: torch.device, infer_bf16: bool = False) -> np.ndarray:
    """camera prep (numpy->uint8 tensors, H2D) -> encoder -> attention -> memory -> tangent -> actor -> host copy."""
    av = torch.from_numpy(np.ascontiguousarray(np.transpose(obs["agentview_image"], (2, 0, 1)))[None]).to(device)
    w0 = torch.from_numpy(np.ascontiguousarray(np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1)))[None]).to(device)
    w1 = torch.from_numpy(np.ascontiguousarray(np.transpose(obs["robot1_eye_in_hand_image"], (2, 0, 1)))[None]).to(device)
    pr = torch.from_numpy(((extract_bimanual_proprio(obs) - pr_mean) / pr_std).astype(np.float32)[None]).to(device)
    pa = torch.from_numpy(prev_a.astype(np.float32)).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(infer_bf16 and device.type == "cuda")):
        plan = model.act_closed_loop(av, w0, w1, pr, pa)
    return plan[0].float().cpu().numpy()  # .cpu() synchronises


def rollout_policy(
    env, model, pr_mean, pr_std, seed: int, device: torch.device,
    midair_yank: bool = False, record_frames: bool = False, infer_bf16: bool = False,
) -> dict[str, Any]:
    """Closed-loop rollout; dynamics identical to bimanual_handoff.rollout_learned_policy + diagnostics + timing."""
    np.random.seed(seed)
    obs = env.reset()
    model.reset_state()
    bid = env.sim.model.body_name2id(env.red_block.root_body)
    dist_ids = [env.sim.model.body_name2id(d.root_body) for d in getattr(env, "distractors", [])]
    frames, exec_buf = [], []
    prev_a = np.zeros((1, 4 * 14), dtype=np.float32)
    suspended_q = None
    succeeded, done_step = False, EP_STEPS
    lat_ms: list[float] = []
    g_run = w_run = t_run = 0
    grasp_step, wrong, transfer = None, False, False
    cap0 = len(model.cap) if model.cap is not None else 0

    for step in range(EP_STEPS):
        if midair_yank and step == LOCKED_YANK_STEP:
            q = env.sim.data.get_joint_qpos(env.red_block.joints[0]).copy()
            q[:3] += np.array(LOCKED_YANK)
            q[3:] = np.array([1.0, 0.0, 0.0, 0.0])
            suspended_q = q.copy()
        if suspended_q is not None:
            bpos_now = env.sim.data.body_xpos[bid]
            if np.linalg.norm(env._eef0_xpos - bpos_now) < 0.065 and step > 24 and exec_buf and exec_buf[-1][6] > 0.2:
                suspended_q = None
            else:
                env.sim.data.set_joint_qpos(env.red_block.joints[0], suspended_q)
                env.sim.data.set_joint_qvel(env.red_block.joints[0], np.zeros(6))
                env.sim.forward()

        if record_frames and step % 2 == 0:
            frames.append(obs["agentview_image"][::-1].copy())

        if step % 4 == 0:
            if exec_buf:
                rec = np.stack(exec_buf[-4:], axis=0)
                pc = np.zeros((4, 14), dtype=np.float32)
                pc[-len(rec):] = rec
                prev_a = pc.reshape(1, -1)
            _sync(device)
            t0 = time.perf_counter()
            plan = plan_once(model, obs, pr_mean, pr_std, prev_a, device, infer_bf16)
            _sync(device)
            lat_ms.append((time.perf_counter() - t0) * 1e3)

        act = plan[step % 4]
        exec_buf.append(act.astype(np.float32))
        obs, _, _, _ = env.step(act.astype(np.float64))

        # ---- diagnostics (evaluation-side only; never fed to the policy) ----
        bpos = env.sim.data.body_xpos[bid]
        e0, e1 = env._eef0_xpos, env._eef1_xpos
        lifted = bpos[2] > Z_REST + LIFT_M
        if lifted and suspended_q is None and np.linalg.norm(e0 - bpos) < 0.07 and act[6] > 0.2:
            g_run += 1
        else:
            g_run = 0
        if g_run >= 3 and grasp_step is None:
            grasp_step = step
        for i in dist_ids:
            dp = env.sim.data.body_xpos[i]
            if dp[2] > Z_REST + LIFT_M and np.linalg.norm(e0 - dp) < 0.07:
                w_run += 1
                break
        else:
            w_run = 0
        if w_run >= 3:
            wrong = True
        if grasp_step is not None and not transfer:
            if lifted and np.linalg.norm(e1 - bpos) < 0.07 and act[13] > 0.0:
                t_run += 1
            else:
                t_run = 0
            if t_run >= 3:
                transfer = True

        if env._check_success() and exec_buf[-1][13] < 0.0:
            succeeded, done_step = True, step + 1
            if record_frames:
                frames.append(obs["agentview_image"][::-1].copy())
            break

    caps = model.cap[cap0:] if model.cap is not None else []
    return {
        "success": succeeded, "steps": done_step, "frames": frames, "lat_ms": lat_ms,
        "initial_grasp": grasp_step is not None, "wrong_object": wrong, "transfer": transfer, "caps": caps,
    }


def warmup(model, device: torch.device, infer_bf16: bool = False, n: int = 8) -> None:
    obs = {
        "agentview_image": np.zeros((128, 128, 3), np.uint8), "robot0_eye_in_hand_image": np.zeros((128, 128, 3), np.uint8),
        "robot1_eye_in_hand_image": np.zeros((128, 128, 3), np.uint8),
        "robot0_eef_pos": np.zeros(3, np.float32), "robot0_gripper_qpos": np.zeros(2, np.float32),
        "robot1_eef_pos": np.zeros(3, np.float32), "robot1_gripper_qpos": np.zeros(2, np.float32),
    }
    pm, ps = np.zeros(10, np.float32), np.ones(10, np.float32)
    cap, model.cap = model.cap, None
    for _ in range(n):
        plan_once(model, obs, pm, ps, np.zeros((1, 56), np.float32), device, infer_bf16)
    model.cap = cap
    model.reset_state()


def bench_latency(model, device: torch.device, n: int = 300, infer_bf16: bool = False) -> dict[str, Any]:
    """Synthetic batch-1 end-to-end planning latency (same ``plan_once`` path as the rollouts)."""
    rng = np.random.RandomState(0)
    obs = {
        "agentview_image": rng.randint(0, 255, (128, 128, 3), dtype=np.uint8),
        "robot0_eye_in_hand_image": rng.randint(0, 255, (128, 128, 3), dtype=np.uint8),
        "robot1_eye_in_hand_image": rng.randint(0, 255, (128, 128, 3), dtype=np.uint8),
        "robot0_eef_pos": rng.randn(3).astype(np.float32), "robot0_gripper_qpos": rng.randn(2).astype(np.float32),
        "robot1_eef_pos": rng.randn(3).astype(np.float32), "robot1_gripper_qpos": rng.randn(2).astype(np.float32),
    }
    pm, ps = np.zeros(10, np.float32), np.ones(10, np.float32)
    pa = rng.uniform(-1, 1, (1, 56)).astype(np.float32)
    cap, model.cap = model.cap, None
    warmup(model, device, infer_bf16)
    ms = []
    for i in range(n):
        _sync(device)
        t0 = time.perf_counter()
        plan_once(model, obs, pm, ps, pa if i else np.zeros_like(pa), device, infer_bf16)
        _sync(device)
        ms.append((time.perf_counter() - t0) * 1e3)
    model.cap = cap
    st = latency_stats(ms)
    st["budget_ms"] = LATENCY_BUDGET_MS
    st["within_budget_p99"] = bool(st["p99"] is not None and st["p99"] <= LATENCY_BUDGET_MS)
    st["device"] = str(device)
    return st


def evaluate(model, device, pr_mean, pr_std, n_eps: int, infer_bf16: bool = False, keep_frames: bool = False, log=print):
    """LOCKED eval: seeds 200..200+n_eps-1 on clean / mid-air yank / 2-identical-red clutter."""
    model.eval()
    model.cap = []
    warmup(model, device, infer_bf16)
    env_clean = make_env("none")
    env_clut = make_env("locked")
    seeds = list(range(LOCKED_EVAL_SEED0, LOCKED_EVAL_SEED0 + n_eps))
    spec = {"clean": (env_clean, False), "midair_yank": (env_clean, True), "clutter_2red": (env_clut, False)}
    out: dict[str, Any] = {}
    runs: dict[str, list[dict]] = {}
    all_lat: list[float] = []
    for reg in REGIMES:
        env, yank = spec[reg]
        rs = [rollout_policy(env, model, pr_mean, pr_std, s, device, yank, keep_frames, infer_bf16) for s in seeds]
        runs[reg] = rs
        n = len(rs)
        grasped = [r for r in rs if r["initial_grasp"]]
        lat = [x for r in rs for x in r["lat_ms"]]
        all_lat += lat
        caps = [c for r in rs for c in r["caps"]]
        er_h = er_z = None
        if len(caps) >= 3:
            er_h = effective_rank(torch.cat([c[0] for c in caps]))
            er_z = effective_rank(torch.cat([c[1] for c in caps]))
        out[reg] = {
            "n_episodes": n,
            "sr": float(np.mean([r["success"] for r in rs])),
            "initial_grasp_rate": float(np.mean([r["initial_grasp"] for r in rs])),
            "wrong_object_grasp_rate": float(np.mean([r["wrong_object"] for r in rs])) if reg == "clutter_2red" else 0.0,
            "transfer_given_grasp_rate": (float(np.mean([r["transfer"] for r in grasped])) if grasped else None),
            "n_initial_grasp": len(grasped),
            "plan_latency_ms": latency_stats(lat),
            "encoder_eff_rank": er_h,
            "projector_eff_rank": er_z,
        }
        log(f"[eval:{reg}] sr={out[reg]['sr']:.3f} grasp={out[reg]['initial_grasp_rate']:.3f} "
            f"wrong={out[reg]['wrong_object_grasp_rate']:.3f} xfer|grasp={out[reg]['transfer_given_grasp_rate']} "
            f"p99={out[reg]['plan_latency_ms']['p99']}")
    out["overall"] = {
        "mean_sr": float(np.mean([out[r]["sr"] for r in REGIMES])),
        "plan_latency_ms": latency_stats(all_lat),
        "latency_within_budget_p99": bool(all_lat and latency_stats(all_lat)["p99"] <= LATENCY_BUDGET_MS),
        "latency_budget_ms": LATENCY_BUDGET_MS,
        "eval_seeds": [seeds[0], seeds[-1]],
    }
    model.cap = None
    return out, runs


# --------------------------------------------------------------------------------------
# Demo-mode renderer (3-panel GIF + storyboard, baseline style)
# --------------------------------------------------------------------------------------


def render_demo(runs: dict[str, list[dict]], metrics: dict, out_dir: Path) -> None:
    from PIL import Image, ImageDraw

    def pick(rs, prefer_fail=False):
        ok = [r for r in rs if r["success"]]
        bad = [r for r in rs if not r["success"]]
        if prefer_fail and bad:
            return bad[0]
        return ok[0] if ok else rs[0]

    sel = [pick(runs["midair_yank"]), pick(runs["clean"]), pick(runs["clutter_2red"])]
    titles = ["1. Mid-Air Perturbation Recovery", "2. Clean White-Table Handoff", "3. Multi-Red-Block Clutter Test"]
    subs = [
        f"Block yanked mid-air -> SR={metrics['midair_yank']['sr']*100:.0f}%",
        f"Left->Right->Blue Pad -> SR={metrics['clean']['sr']*100:.0f}%",
        f"2 duplicate red blocks -> SR={metrics['clutter_2red']['sr']*100:.0f}%",
    ]
    max_f = max(len(r["frames"]) for r in sel)
    gif = []
    for fi in range(max_f):
        panels = []
        for r, ttl, sub in zip(sel, titles, subs):
            idx = min(fi, len(r["frames"]) - 1)
            im = Image.fromarray(r["frames"][idx]).resize((256, 256), Image.NEAREST)
            cv = Image.new("RGB", (256, 314), (18, 22, 30))
            cv.paste(im, (0, 58))
            dr = ImageDraw.Draw(cv)
            dr.text((8, 6), ttl, fill=(240, 245, 255))
            dr.text((8, 24), sub, fill=(170, 198, 238))
            done = fi >= len(r["frames"]) - 1
            if done and r["success"]:
                st, col = f"SUCCESS @ {r['steps']} ticks", (80, 235, 130)
            elif done:
                st, col = "FAILED", (255, 110, 105)
            else:
                st, col = f"closed-loop tick {min(fi * 2, r['steps'])}", (245, 210, 95)
            dr.text((8, 40), st, fill=col)
            panels.append(cv)
        merged = Image.new("RGB", (256 * 3 + 16, 314), (10, 12, 16))
        for k, p in enumerate(panels):
            merged.paste(p, (k * 264, 0))
        gif.append(merged)
    gif += [gif[-1]] * 10
    out_dir.mkdir(parents=True, exist_ok=True)
    gif[0].save(out_dir / "demo_bimanual_v2.gif", save_all=True, append_images=gif[1:], duration=85, loop=0)
    picks = [0, min(14, len(gif) - 1), len(gif) // 2, len(gif) - 1]
    w, h = gif[0].size
    board = Image.new("RGB", (w, h * 4 + 18), (12, 14, 18))
    for i, pk in enumerate(picks):
        board.paste(gif[pk], (0, i * (h + 6)))
    board.save(out_dir / "demo_bimanual_v2_storyboard.png")


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect-demos-only", action="store_true", help="collect demo pool bundle and exit")
    p.add_argument("--out-demos", default="demos_pool.npz")
    p.add_argument("--n-clean", type=int, default=96, help="clean demos (B2 needs 96)")
    p.add_argument("--n-clutter", type=int, default=48)
    p.add_argument("--n-recovery", type=int, default=24, help="randomized perturbation-recovery demos (half clean / half clutter)")
    p.add_argument("--arm", choices=list(ARMS), default=None)
    p.add_argument("--demos", default=None, help="pool bundle (.npz/.pt, local or gs://)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None, help="override arm preset step count")
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--burnin-max", type=int, default=12, help="K arms: max plan-steps of causal prefix burn-in")
    p.add_argument("--eval-episodes", type=int, default=LOCKED_EVAL_N, help="seeds 200..200+N-1")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--demo-mode", action="store_true", help="render 3-panel GIF + storyboard for --ckpt")
    p.add_argument("--bench-latency", action="store_true", help="synthetic batch-1 latency gate (<=6 ms)")
    p.add_argument("--out-dir", default="runs/osj_v2")
    p.add_argument("--gcs-sync", default=None, help="gs://bucket/prefix for periodic + final rsync of --out-dir")
    p.add_argument("--sync-every", type=int, default=500)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--infer-bf16", action="store_true", help="bf16 autocast at inference (latency lever)")
    p.add_argument("--device", default=None)
    return p


def _device(arg: str | None) -> torch.device:
    d = torch.device(arg or ("cuda" if torch.cuda.is_available() else "cpu"))
    if d.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    return d


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    log = lambda s: print(s, flush=True)  # noqa: E731

    if args.collect_demos_only:
        t0 = time.time()
        log(f"collecting pool: clean={args.n_clean} clutter={args.n_clutter} recovery={args.n_recovery}")
        pool = collect_pool(args.n_clean, args.n_clutter, args.n_recovery, log)
        save_bundle(pool, args.out_demos)
        kinds = {k: int((pool.kind == k).sum()) for k in KIND_NAMES}
        log(f"saved {len(pool)} demos ({int(pool.offsets[-1])} frames) kinds={kinds} -> {args.out_demos} ({time.time()-t0:.0f}s)")
        sy = GcsSyncer(args.gcs_sync, Path(args.out_demos).parent)
        sy.final()
        close_envs()
        return

    device = _device(args.device)
    out_dir.mkdir(parents=True, exist_ok=True)
    syncer = GcsSyncer(args.gcs_sync, out_dir)

    if args.bench_latency:
        if args.ckpt:
            model, cfg, _, _ = load_ckpt(args.ckpt, device)
        else:
            cfg = ARMS[args.arm or "XPKRY"]
            model = build_model(cfg, pretrained=False).to(device).eval()
        st = bench_latency(model, device, infer_bf16=args.infer_bf16)
        log(json.dumps({"arm": cfg.name, **st}, indent=2))
        (out_dir / f"latency_{cfg.name}.json").write_text(json.dumps(st, indent=2))
        return

    if args.demo_mode:
        assert args.ckpt, "--demo-mode needs --ckpt"
        model, cfg, pm, ps = load_ckpt(args.ckpt, device)
        metrics, runs = evaluate(model, device, pm, ps, args.eval_episodes, args.infer_bf16, keep_frames=True, log=log)
        render_demo(runs, metrics, out_dir)
        log(f"demo written to {out_dir}")
        close_envs()
        syncer.final()
        return

    if args.eval_only:
        assert args.ckpt, "--eval-only needs --ckpt"
        model, cfg, pm, ps = load_ckpt(args.ckpt, device)
    else:
        assert args.arm and args.demos, "training needs --arm and --demos"
        cfg = ARMS[args.arm]
        pool = load_bundle(args.demos)
        idx = select_demo_indices(pool.kind, cfg.mix)
        sel = pool.subset(idx)
        log(f"arm={cfg.name} mix={cfg.mix} demos={len(sel)} frames={int(sel.offsets[-1])} "
            f"kinds={ {k: int((sel.kind == k).sum()) for k in KIND_NAMES} }")
        model, pm, ps, _ = train_model(
            sel, cfg, steps=args.steps, batch=args.batch, device=device, seed=args.seed,
            pretrained=not args.no_pretrained, burnin_max=args.burnin_max, out_dir=out_dir,
            syncer=syncer, sync_every=args.sync_every, log=log,
        )
        save_ckpt(out_dir / "ckpt.pt", model, cfg, pm, ps, {"seed": args.seed, "steps": args.steps or cfg.steps})
        syncer.maybe_start()

    metrics, _ = evaluate(model, device, pm, ps, args.eval_episodes, args.infer_bf16, log=log)
    metrics["arm"] = cfg.name
    metrics["seed"] = args.seed
    (out_dir / "eval_results.json").write_text(json.dumps(metrics, indent=2))
    log("EVAL: " + json.dumps(metrics, indent=2))
    close_envs()
    syncer.final()


if __name__ == "__main__":
    main()
