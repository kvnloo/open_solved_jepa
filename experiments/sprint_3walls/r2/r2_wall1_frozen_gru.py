#!/usr/bin/env python3
"""R2 Wall-1: frozen-BASE + zero-init 128-D causal GRU residual head, exact-5-tick (A) vs coarse-K=8 (C) training.

  a_pose = a_BASE_pose + gate * bounded_delta,   bounded_delta = 0.20 * act_std * tanh(raw)
  gripper stays on BASE;  output layer zero-init  =>  residual-zero equivalence at init (checked, <1e-6).

Arms (matched optimiser / batch / steps / features, only the *sequence protocol* differs):
  C : coarse burn-in mismatch (R1-style): 8-update windows, spacing in {10,15,20,30} ticks, hidden reset per window.
  A : exact deployment cadence: contiguous 5-tick trajectories over the FULL horizon (<=64 updates),
      hidden carried across TBPTT chunks (grad detached between chunks), reset only at episode boundaries.

Usage (4 A100s cover all 10 libero_10 tasks; every shard trains both heads on ALL 10 tasks, evaluates its --task-ids):
  python r2/r2_wall1_frozen_gru.py --task-ids 0,1,2 --out-dir out/wall1_s0 --gcs-sync gs://.../wall1/s0
  python r2/r2_wall1_frozen_gru.py --merge out/wall1_s0 out/wall1_s1 out/wall1_s2 out/wall1_s3 --out-dir out/wall1_merged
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
    base_forward, chunk_at, closed_loop_prev, env_init_and_settle, fetch_if_gcs, freeze, latency_stats,
    load_frozen_base, parse_int_list, pick_device, prev_chunk_at, seed_everything, setup_repo_imports,
    sync_to_gcs, write_json,
)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

FEAT_DIM = 256 + 256 + 35  # z, m, flattened a_base
HID = 128
LOG_UPDATES = (1, 8, 16, 32, 48)
THRESH = {"libero10_min": 16, "libero10_n": 30, "macro_min": 65, "macro_n": 120}


# ------------------------------------------------------------------------------------------------
# Model
# ------------------------------------------------------------------------------------------------


class ResidualGRUHead(nn.Module):
    """Causal 128-D GRU residual head on top of FROZEN BASE features [z, m, a_base_flat]."""

    def __init__(self, act_std: torch.Tensor, feat_dim: int = FEAT_DIM, hid: int = HID, scale: float = 0.20):
        super().__init__()
        self.hid, self.scale = hid, scale
        self.register_buffer("act_std", act_std.float().view(1, 1, 6).clone())
        self.in_proj = nn.Sequential(nn.Linear(feat_dim, hid), nn.GELU())
        self.cell = nn.GRUCell(hid, hid)
        self.out = nn.Linear(hid, 30)
        self.gate = nn.Linear(hid, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def init_hidden(self, B: int, device) -> torch.Tensor:
        return torch.zeros(B, self.hid, device=device)

    def step(self, x: torch.Tensor, h: torch.Tensor):
        """x [B,547], h [B,128] -> (delta_pose [B,5,6] already gated+bounded, h_new, gate [B,1])."""
        h_new = self.cell(self.in_proj(x), h)
        raw = self.out(h_new).view(-1, 5, 6)
        bounded = self.scale * self.act_std * torch.tanh(raw)
        g = torch.sigmoid(self.gate(h_new))
        return g.view(-1, 1, 1) * bounded, h_new, g

    @staticmethod
    def compose(a_base: torch.Tensor, delta_pose: torch.Tensor) -> torch.Tensor:
        a = a_base.clone()
        a[..., :6] = a[..., :6] + delta_pose
        return a.clamp(-1.0, 1.0)  # gripper (dim 6) untouched: BASE value, clamp is a no-op for |a|<=1


def make_x(z: torch.Tensor, m: torch.Tensor, a_base: torch.Tensor) -> torch.Tensor:
    return torch.cat([z, m, a_base.reshape(a_base.shape[0], -1)], dim=-1)


def verify_zero_equivalence(head: ResidualGRUHead, a_base: torch.Tensor, x: torch.Tensor, tol: float = 1e-6) -> float:
    """At init (zero out layer) the composed policy must equal BASE exactly, through several recurrent updates."""
    head.eval()
    h = head.init_hidden(x.shape[0], x.device)
    worst = 0.0
    with torch.no_grad():
        for _ in range(4):
            d, h, _ = head.step(x, h)
            worst = max(worst, float((ResidualGRUHead.compose(a_base, d) - a_base).abs().max()))
    if worst >= tol:
        raise AssertionError(f"residual-zero equivalence violated: max|a_res-a_base|={worst:.3e} >= {tol}")
    return worst


# ------------------------------------------------------------------------------------------------
# Data: cache frozen-BASE features for libero_10 demos
# ------------------------------------------------------------------------------------------------


def _to_np(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


@torch.no_grad()
def build_feature_cache(model, payload, repo_root: str, siglip_dir: str, device, train_demos=20, val_demos=3,
                        bs: int = 256, verbose: bool = True) -> dict[str, Any]:
    import h5py
    from dataset import discover_libero_hdf5s, extract_proprio_from_hdf5_obs  # type: ignore
    from osj_libero_v2 import SafeSigLIPEmbedder  # type: ignore

    pm, ps = _to_np(payload["proprio_mean"]).astype(np.float32), _to_np(payload["proprio_std"]).astype(np.float32)
    files = discover_libero_hdf5s(extra_data_root=str(Path(repo_root) / "data"))["libero_10"]
    assert len(files) == 10, f"expected 10 libero_10 hdf5, found {len(files)}"
    sig = SafeSigLIPEmbedder(siglip_dir, device=str(device))
    eps: list[dict[str, Any]] = []
    for tid, fpath in enumerate(files):
        with h5py.File(fpath, "r") as hf:
            instr = str(json.loads(hf["data"].attrs["problem_info"])["language_instruction"]).strip()
            e = sig.encode_texts([instr])[0].to(device)
            keys = sorted(hf["data"].keys(), key=lambda k: int(k.split("_")[-1]))[: train_demos + val_demos]
            for di, dk in enumerate(keys):
                g = hf["data"][dk]
                av = np.transpose(g["obs/agentview_rgb"][:], (0, 3, 1, 2)).copy()
                wr = np.transpose(g["obs/eye_in_hand_rgb"][:], (0, 3, 1, 2)).copy()
                pr = ((extract_proprio_from_hdf5_obs(g["obs"]) - pm) / ps).astype(np.float32)
                ac = g["actions"][:].astype(np.float32)
                L = len(ac)
                prevs = np.stack([prev_chunk_at(ac, f).reshape(-1) for f in range(L)]).astype(np.float32)
                zs, ms, as_ = [], [], []
                for i in range(0, L, bs):
                    sl = slice(i, i + bs)
                    a, z, m = base_forward(
                        model, torch.from_numpy(av[sl]).to(device), torch.from_numpy(wr[sl]).to(device),
                        torch.from_numpy(pr[sl]).to(device), torch.from_numpy(prevs[sl]).to(device),
                        e[None].expand(len(av[sl]), -1))
                    zs.append(z.cpu()); ms.append(m.cpu()); as_.append(a.cpu())
                z, m, a_b = torch.cat(zs), torch.cat(ms), torch.cat(as_)
                tgt = torch.from_numpy(np.stack([chunk_at(ac, f) for f in range(L)]))
                eps.append({"task": tid, "demo": di, "split": "train" if di < train_demos else "val", "L": L,
                            "x": make_x(z, m, a_b), "a_base": a_b, "tgt": tgt, "instr": instr, "hdf5": fpath})
        if verbose:
            print(f"[cache] task {tid} '{instr}' done", flush=True)
    allact = torch.cat([ep["tgt"][:, :, :6].reshape(-1, 6) for ep in eps if ep["split"] == "train"])
    return {"eps": eps, "act_std": allact.std(0).clamp_min(1e-3), "tasks": [e["instr"] for e in eps[::train_demos + val_demos]]}


# ------------------------------------------------------------------------------------------------
# Training (matched: same optimiser, batch size, #steps, features; only sequence protocol differs)
# ------------------------------------------------------------------------------------------------


def _pad_batch(seqs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]], device):
    T = max(s[0].shape[0] for s in seqs)
    B = len(seqs)
    X = torch.zeros(B, T, FEAT_DIM); AB = torch.zeros(B, T, 5, 7); TG = torch.zeros(B, T, 5, 7); M = torch.zeros(B, T)
    for i, (x, ab, tg) in enumerate(seqs):
        n = x.shape[0]
        X[i, :n], AB[i, :n], TG[i, :n], M[i, :n] = x, ab, tg, 1.0
    return X.to(device), AB.to(device), TG.to(device), M.to(device)


def sample_arm_batch(arm: str, train_eps: list[dict], B: int, rng: np.random.Generator, device):
    seqs = []
    for _ in range(B):
        ep = train_eps[int(rng.integers(len(train_eps)))]
        L = ep["L"]
        if arm == "A":  # exact 5-tick cadence, contiguous, FULL horizon
            idx = np.arange(int(rng.integers(0, 5)), L, 5)
        else:           # C: coarse K=8, spacing 10-30 ticks
            stride = int(rng.choice([10, 15, 20, 30]))
            s = int(rng.integers(0, max(1, L - 1)))
            idx = np.arange(s, min(L, s + 8 * stride), stride)[:8]
        idt = torch.from_numpy(idx)
        seqs.append((ep["x"][idt], ep["a_base"][idt], ep["tgt"][idt]))
    return _pad_batch(seqs, device)


def train_arm(arm: str, head: ResidualGRUHead, train_eps: list[dict], steps: int, B: int, lr: float, device,
              seed: int, tbptt: int = 16, log_every: int = 50) -> dict[str, Any]:
    assert arm in ("A", "C")
    rng = np.random.default_rng(seed)
    head.train()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    std = head.act_std
    t0 = time.perf_counter()
    hist = []
    for it in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr * 0.5 * (1 + math.cos(math.pi * it / max(1, steps)))
        X, AB, TG, M = sample_arm_batch(arm, train_eps, B, rng, device)
        Bn, T = M.shape
        h = head.init_hidden(Bn, device)  # reset ONLY at sequence (window / episode) boundary
        denom = M.sum().clamp_min(1.0)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        chunk = T if arm == "C" else tbptt
        for c0 in range(0, T, chunk):
            loss = 0.0
            for t in range(c0, min(T, c0 + chunk)):
                d, h, _ = head.step(X[:, t], h)
                a = ResidualGRUHead.compose(AB[:, t], d)
                err = ((a[..., :6] - TG[:, t, :, :6]) / std) ** 2  # [B,5,6]
                loss = loss + (err.mean((1, 2)) * M[:, t]).sum() / denom
            loss.backward()
            tot += float(loss.detach())
            h = h.detach()  # TBPTT: carry hidden state, cut the gradient only
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        if it % log_every == 0 or it == steps - 1:
            hist.append({"step": it, "loss": tot})
    return {"arm": arm, "steps": steps, "batch": B, "seconds": time.perf_counter() - t0, "loss_hist": hist,
            "final_loss": hist[-1]["loss"]}


# ------------------------------------------------------------------------------------------------
# Offline paired evaluation + drift diagnostics (exact 5-tick cadence on held-out demos)
# ------------------------------------------------------------------------------------------------


class DriftLogger:
    def __init__(self):
        self.rows: dict[int, list[dict[str, float]]] = {u: [] for u in LOG_UPDATES}

    def log(self, u: int, h_new, h_old, delta, act_std, gate):
        if u in self.rows:
            self.rows[u].append({
                "h_norm": float(h_new.norm(dim=-1).mean()),
                "dh_norm": float((h_new - h_old).norm(dim=-1).mean()),
                "delta_over_std": float((delta.abs() / act_std).mean()),
                "gate": float(gate.mean()),
            })

    def summary(self) -> dict[str, Any]:
        out = {}
        for u, rows in self.rows.items():
            if rows:
                out[str(u)] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]} | {"n": len(rows)}
        return out


@torch.no_grad()
def offline_eval(head: ResidualGRUHead | None, val_eps: list[dict], device, drift: DriftLogger | None = None) -> dict:
    """Exact 5-tick contiguous pass on held-out demos. Returns pose MSE (normalised) vs the demo chunk."""
    if head is not None:
        head.eval()
    std = head.act_std if head is not None else None
    tot, n = 0.0, 0
    for ep in val_eps:
        idx = torch.arange(0, ep["L"], 5)
        x, ab, tg = ep["x"][idx].to(device), ep["a_base"][idx].to(device), ep["tgt"][idx].to(device)
        h = head.init_hidden(1, device) if head is not None else None
        for u in range(len(idx)):
            if head is not None:
                h_old = h
                d, h, g = head.step(x[u:u + 1], h)
                a = ResidualGRUHead.compose(ab[u:u + 1], d)
                if drift is not None:
                    drift.log(u + 1, h, h_old, d, std, g)
            else:
                a = ab[u:u + 1]
            sd = (std if std is not None else ep_std(val_eps)).to(device)
            tot += float((((a[..., :6] - tg[u:u + 1, :, :6]) / sd) ** 2).mean()); n += 1
    return {"pose_nmse": tot / max(1, n), "n_updates": n}


_STD_CACHE: dict[int, torch.Tensor] = {}


def ep_std(val_eps):  # only used for BASE reference when no head; mirror of head.act_std
    k = id(val_eps)
    if k not in _STD_CACHE:
        _STD_CACHE[k] = torch.cat([e["tgt"][:, :, :6].reshape(-1, 6) for e in val_eps]).std(0).clamp_min(1e-3).view(1, 1, 6)
    return _STD_CACHE[k]


# ------------------------------------------------------------------------------------------------
# Closed-loop paired evaluation (BASE vs C vs A on identical inits)
# ------------------------------------------------------------------------------------------------


def run_episode(env, st0, model, head, e_t, pm, ps, max_steps, device, reset_env_done, extract_proprio, drift=None):
    obs = env_init_and_settle(env, st0, reset_env_done)
    h = head.init_hidden(1, device) if head is not None else None
    exec_buf: list[np.ndarray] = []
    plan = np.zeros((5, 7), dtype=np.float32)
    upd = 0
    for step in range(max_steps):
        if step % 5 == 0:
            av = torch.from_numpy(np.transpose(obs["agentview_image"], (2, 0, 1))[None].copy()).to(device)
            wr = torch.from_numpy(np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None].copy()).to(device)
            pr = torch.from_numpy(((extract_proprio(obs) - pm) / ps)[None].astype(np.float32)).to(device)
            prev = torch.from_numpy(closed_loop_prev(exec_buf)).to(device)
            a, z, m = base_forward(model, av, wr, pr, prev, e_t[None])
            if head is not None:
                with torch.no_grad():
                    h_old = h
                    d, h, g = head.step(make_x(z, m, a), h)
                    a = ResidualGRUHead.compose(a, d)
                    upd += 1
                    if drift is not None:
                        drift.log(upd, h, h_old, d, head.act_std, g)
            plan = a[0].cpu().numpy()
        act = plan[step % 5].astype(np.float64)
        exec_buf.append(act.astype(np.float32))
        reset_env_done(env)
        obs, _, _, _ = env.step(act)
        if env.check_success():
            return True
    return False


def closed_loop_eval(model, payload, heads: dict[str, ResidualGRUHead], task_ids, n_eps, repo_root, siglip_dir, device):
    import glob
    import os

    import h5py
    from dataset import extract_proprio_from_env_obs  # type: ignore
    from eval_mujoco import make_task_env, match_hdf5_for_task, reset_env_done  # type: ignore
    from libero.libero import benchmark  # type: ignore
    from osj_libero_v2 import SafeSigLIPEmbedder  # type: ignore

    pm, ps = _to_np(payload["proprio_mean"]).astype(np.float32), _to_np(payload["proprio_std"]).astype(np.float32)
    bench = benchmark.get_benchmark_dict()["libero_10"]()
    files = sorted(glob.glob(os.path.join(repo_root, "data", "libero", "libero_10", "*.hdf5")))
    sig = SafeSigLIPEmbedder(siglip_dir, device=str(device))
    variants = ["BASE"] + list(heads.keys())
    drift = {k: DriftLogger() for k in heads}
    per_task: list[dict[str, Any]] = []
    for tid in task_ids:
        task = bench.get_task(tid)
        hdf = match_hdf5_for_task(task, files)
        env = make_task_env(task, resolution=128)
        e_t = sig.encode_texts([task.language.strip()])[0].to(device)
        with h5py.File(hdf, "r") as hf:
            dk = sorted(hf["data"].keys(), key=lambda k: int(k.split("_")[-1]))
            inits = [hf["data"][k]["states"][0] for k in dk[20:20 + n_eps]]
        res = {v: [] for v in variants}
        for st0 in inits:  # paired: identical init for every variant
            for v in variants:
                ok = run_episode(env, st0, model, heads.get(v), e_t, pm, ps, 320, device, reset_env_done,
                                 extract_proprio_from_env_obs, drift.get(v))
                res[v].append(bool(ok))
        env.close()
        per_task.append({"task_id": tid, "language": task.language, **{v: res[v] for v in variants}})
        print(f"[wall1 task {tid}] " + " ".join(f"{v}={sum(res[v])}/{len(res[v])}" for v in variants), flush=True)
    return per_task, {k: d.summary() for k, d in drift.items()}


def aggregate(per_task: list[dict[str, Any]], variants: list[str]) -> dict[str, Any]:
    out = {}
    for v in variants:
        succ = sum(sum(t[v]) for t in per_task); n = sum(len(t[v]) for t in per_task)
        out[v] = {"successes": succ, "episodes": n, "sr": succ / max(1, n)}
    return out


def merge(dirs: list[str], out_dir: Path) -> dict[str, Any]:
    parts = [json.loads((Path(d) / "wall1_results.json").read_text()) for d in dirs]
    per_task = sorted([t for p in parts for t in p["closed_loop"]["per_task"]], key=lambda t: t["task_id"])
    variants = [k for k in per_task[0] if k not in ("task_id", "language")]
    agg = aggregate(per_task, variants)
    res = {"merged_from": dirs, "tasks_covered": [t["task_id"] for t in per_task], "aggregate": agg,
           "thresholds": THRESH, "verdict": {v: {"libero10_ge_16_of_30": agg[v]["successes"] >= THRESH["libero10_min"] and agg[v]["episodes"] == 30}
                                              for v in variants}, "per_task": per_task}
    write_json(out_dir / "wall1_merged.json", res)
    return res


# ------------------------------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-ckpt", default="gs://kraj-gpu-credits-phase0/open-solved-jepa-sprint/baseline_platonic/platonic_intact.pt")
    ap.add_argument("--repo-root", default=None)
    ap.add_argument("--siglip-dir", default="google/siglip-base-patch16-224")
    ap.add_argument("--task-ids", default="0,1,2,3,4,5,6,7,8,9", help="benchmark libero_10 task ids to EVALUATE (shard)")
    ap.add_argument("--eval-episodes", type=int, default=3)
    ap.add_argument("--train-steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out-dir", default="out/wall1")
    ap.add_argument("--gcs-sync", default=None)
    ap.add_argument("--skip-closed-loop", action="store_true")
    ap.add_argument("--load-heads", default=None, help="reuse heads from a previous wall1_heads.pt (skip training)")
    ap.add_argument("--merge", nargs="*", default=None, help="merge shard result dirs and exit")
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    if args.merge:
        r = merge(args.merge, out)
        print(json.dumps(r["aggregate"], indent=2)); sync_to_gcs(out, args.gcs_sync); return

    repo = setup_repo_imports(args.repo_root)
    device = pick_device(args.device)
    seed_everything(args.seed)
    model, payload = load_frozen_base(args.base_ckpt, device)
    assert not any(p.requires_grad for p in model.parameters()) and not model.training
    t0 = time.perf_counter()
    cache = build_feature_cache(model, payload, repo, args.siglip_dir, device)
    t_cache = time.perf_counter() - t0
    train_eps = [e for e in cache["eps"] if e["split"] == "train"]
    val_eps = [e for e in cache["eps"] if e["split"] == "val"]

    heads = {k: ResidualGRUHead(cache["act_std"]).to(device) for k in ("C", "A")}
    probe = train_eps[0]
    equiv = {k: verify_zero_equivalence(h, probe["a_base"][:16].to(device), probe["x"][:16].to(device)) for k, h in heads.items()}
    print(f"[wall1] residual-zero equivalence max_diff={equiv}", flush=True)

    train_log: dict[str, Any] = {}
    if args.load_heads:
        sd = torch.load(args.load_heads, map_location=device)
        for k, h in heads.items():
            h.load_state_dict(sd[k])
    else:
        for k in ("C", "A"):
            seed_everything(args.seed)  # identical init draw / sampler seed for matched comparison
            train_log[k] = train_arm(k, heads[k], train_eps, args.train_steps, args.batch_size, args.lr, device, args.seed)
            print(f"[wall1] arm {k}: {train_log[k]['seconds']:.1f}s final_loss={train_log[k]['final_loss']:.4f}", flush=True)
        torch.save({k: h.state_dict() for k, h in heads.items()}, out / "wall1_heads.pt")

    offline = {"BASE": offline_eval(None, val_eps, device)}
    off_drift = {}
    for k, h in heads.items():
        dl = DriftLogger()
        offline[k] = offline_eval(h, val_eps, device, dl)
        off_drift[k] = dl.summary()

    result: dict[str, Any] = {
        "args": vars(args), "cache_seconds": t_cache, "equivalence_max_diff": equiv, "train": train_log,
        "offline_val_exact5tick": offline, "offline_drift": off_drift, "thresholds": THRESH,
    }
    if not args.skip_closed_loop:
        tids = parse_int_list(args.task_ids) or list(range(10))
        per_task, drift = closed_loop_eval(model, payload, heads, tids, args.eval_episodes, repo, args.siglip_dir, device)
        result["closed_loop"] = {"per_task": per_task, "aggregate": aggregate(per_task, ["BASE", "C", "A"]), "drift": drift}
    write_json(out / "wall1_results.json", result)
    sync_to_gcs(out, args.gcs_sync)
    print(json.dumps({k: result[k] for k in ("equivalence_max_diff", "offline_val_exact5tick")}, indent=2))


if __name__ == "__main__":
    main()
