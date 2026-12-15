"""Shared helpers for the Round-2 surgical GPU scripts (wall1 / wall2 / wall3).

Import-safe on a CPU laptop: no robosuite / LIBERO / MuJoCo / transformers import happens at module import.
All three scripts ``from r2_common import ...`` (they live in the same directory; sync the whole ``code/`` tree).
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Headless EGL MuJoCo (must be set before robosuite/libero import; harmless on CPU).
os.makedirs("./.tmp_mujoco", exist_ok=True)
os.environ.setdefault("TMPDIR", "./.tmp_mujoco")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")
tempfile.tempdir = "./.tmp_mujoco"

import numpy as np
import torch
import torch.nn.functional as F

CODE_DIR = Path(__file__).resolve().parent.parent  # <sprint>/code
SPRINT_DIR = CODE_DIR.parent

# Unseen adverbs / counterfactual test prompts that must NEVER appear in any training / calibration text.
UNSEEN_ADVERBS = ("rapidly", "hurry", "swiftly", "hastily", "gently", "carefully", "cautiously", "delicately", "steadily")
SEEN_SLOW_PREFIXES = ["slowly ", "slow down and "]
SEEN_FAST_PREFIXES = ["quickly ", "fast, "]
LATENCY_P95_TARGET_MS = 6.0


def setup_repo_imports(repo_root: str | None = None) -> str:
    """Put ``<repo>/src``, ``<repo>/third_party/SADL/src/model`` and ``<sprint>/code`` on sys.path. Returns repo root."""
    root = Path(repo_root or os.environ.get("OSJ_REPO") or (SPRINT_DIR / "repo")).resolve()
    for p in (root / "src", root / "third_party" / "SADL" / "src" / "model", root / "third_party" / "SADL" / "src", CODE_DIR):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    return str(root)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(arg: str | None = None) -> torch.device:
    d = torch.device(arg or ("cuda" if torch.cuda.is_available() else "cpu"))
    if d.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False  # exact-equivalence checks run in true FP32
        torch.backends.cudnn.allow_tf32 = False
    return d


def unwrap_text_features(out: Any) -> torch.Tensor:
    """transformers>=5 returns BaseModelOutputWithPooling from SiglipModel.get_text_features."""
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "text_embeds") and out.text_embeds is not None:
        return out.text_embeds
    return out


def fetch_if_gcs(path: str, cache_dir: str = "./.gcs_cache") -> str:
    if not str(path).startswith("gs://"):
        return path
    dst = Path(cache_dir) / path.replace("gs://", "").replace("/", "__")
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["gcloud", "storage", "cp", path, str(dst)], check=True)
    return str(dst)


def sync_to_gcs(local_dir: Path, gcs_dest: str | None) -> None:
    if not gcs_dest:
        return
    subprocess.run(["gcloud", "storage", "rsync", "-r", str(local_dir), gcs_dest], check=False)


def latency_stats(ms: list[float]) -> dict[str, Any]:
    if not ms:
        return {"p50": None, "p95": None, "p99": None, "max": None, "n": 0}
    a = np.asarray(ms, dtype=np.float64)
    return {
        "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)), "max": float(a.max()), "n": int(len(a)),
    }


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def parse_int_list(s: str | None) -> list[int] | None:
    if s is None or s == "" or s == "all":
        return None
    return [int(x) for x in s.split(",") if x.strip() != ""]


def assert_no_test_leakage(texts: list[str], extra_forbidden: list[str] | None = None) -> None:
    """Hard guard: no unseen adverb and no reversed counterfactual prompt may reach training / calibration."""
    low = [t.lower() for t in texts]
    for w in UNSEEN_ADVERBS:
        for t in low:
            if w in t:
                raise AssertionError(f"leakage: unseen adverb '{w}' in training text '{t}'")
    for f in extra_forbidden or []:
        if f.lower() in low:
            raise AssertionError(f"leakage: forbidden test prompt '{f}' present in training texts")


# --------------------------------------------------------------------------------------
# Frozen-BASE loading + feature extraction (shared by wall1 / wall2)
# --------------------------------------------------------------------------------------


def load_frozen_base(ckpt_path: str, device: torch.device):
    """Load ``baseline_platonic/platonic_intact.pt`` as a frozen eval-mode UnifiedPlatonicJEPA.

    Returns (model, payload).  Every parameter has requires_grad=False and the module is in eval() (BatchNorm
    running statistics can therefore never drift).  ``payload`` carries proprio_mean / proprio_std / w_lex / u_act.
    """
    from models import UnifiedPlatonicJEPA  # type: ignore

    payload = torch.load(fetch_if_gcs(ckpt_path), map_location="cpu", weights_only=False)
    model = UnifiedPlatonicJEPA(
        proprio_dim=12, embed_dim=256, chunk_steps=5, single_act_dim=7, history_size=3, siglip_dim=768,
        fiber_rank=16, w_lex=payload["w_lex"], u_act=payload["u_act"], pretrained_backbone=False,
    )
    model.load_state_dict(payload["model_state"])
    return freeze(model).to(device), payload


def freeze(model: torch.nn.Module) -> torch.nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def state_fingerprint(model: torch.nn.Module) -> str:
    """SHA-256 over all parameters + buffers (bit-exact frozen-BASE invariance check)."""
    import hashlib

    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def base_forward(model, av, wr, pr, prev, e_siglip):
    """Frozen BASE (platonic_intact) pieces.  Identical math to ``act_direct`` but returns h,z,m,a.

    av/wr uint8 [B,3,128,128]; pr [B,12] normalised; prev [B,35]; e_siglip [B,768].
    Returns a_base [B,5,7] (clamped), z [B,256], m [B,256].
    """
    _, z = model.encode_single(av, wr, pr)
    m, _ = model.tangent_head(z, e_siglip, detach_state=True)
    prev_emb = model.action_encoder(prev[:, None, :].float())[:, 0]
    a = model.intent_actor.action_mean(z.float(), m.float(), prev_emb.float())
    return a.view(-1, model.chunk_steps, model.single_act_dim).clamp(-1.0, 1.0), z.float(), m.float()


def chunk_at(actions: np.ndarray, start: int, stride: int = 5, k: int = 5) -> np.ndarray:
    """Demonstrated [k,7] chunk at ``start`` with multi-stride resampling (same rule as LiberoV2Dataset)."""
    L = len(actions)
    if stride == k:
        idx = np.clip(np.arange(start, start + k), 0, L - 1)
        return actions[idx].astype(np.float32)
    t_src = np.linspace(start, min(start + stride, L - 1), num=k + 1)
    out = np.zeros((k, actions.shape[1]), dtype=np.float32)
    scale = float(stride) / float(k)
    for j in range(k):
        idx = int(np.clip(round(0.5 * (t_src[j] + t_src[j + 1])), 0, L - 1))
        out[j, :6] = np.clip(actions[idx, :6] * scale, -1.0, 1.0)
        out[j, 6] = actions[idx, 6]
    return out


def prev_chunk_at(actions: np.ndarray, f: int, stride: int = 5, k: int = 5) -> np.ndarray:
    """previous [k,7] chunk fed to BASE as prev_action (zeros at episode start, tail-padded like the dataset)."""
    if f - stride >= 0:
        return chunk_at(actions, f - stride, stride, k)
    p = np.zeros((k, 7), dtype=np.float32)
    avail = min(f, k)
    if avail > 0:
        p[-avail:] = actions[f - avail : f]
        p[-avail:, :6] = np.clip(p[-avail:, :6] * (float(stride) / float(k)), -1.0, 1.0)
    return p


def closed_loop_prev(exec_buf: list[np.ndarray], k: int = 5) -> np.ndarray:
    prev = np.zeros((1, k * 7), dtype=np.float32)
    if exec_buf:
        rec = np.stack(exec_buf[-k:], axis=0)
        pc = np.zeros((k, 7), dtype=np.float32)
        pc[-len(rec):] = rec
        prev = pc.reshape(1, -1)
    return prev


def env_init_and_settle(env, st0, reset_env_done):
    env.reset()
    reset_env_done(env)
    obs = env.set_init_state(st0)
    reset_env_done(env)
    for _ in range(3):
        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))
    return obs


def timer() -> float:
    return time.perf_counter()
