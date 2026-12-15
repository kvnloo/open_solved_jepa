#!/usr/bin/env python3
"""Astra R1 LIBERO-40 Breakthrough Harness (`osj_libero_v2.py`).

Controlled factorial suite targeting Wall 1 (LIBERO-10 16.7% Markov ceiling) and
Wall 2 (Open/Close 0.0% lexical drift + 16.3% unseen-adverb scaling + rank collapse)
on top of `vanwayplus/open_solved_jepa` + official `zju3dv/SADL`.

Arms:
  BASE : Exact `platonic_intact` control
  A    : Initial-state anchor z_0 + d_t = LN(z_t - z_0)
  M    : Anchor + causal visual GRU memory r_t (with episode-start burn-in + 50% prev_action dropout)
  MP   : M + polarity-neutralized pooled clauses (matched control for MC)
  MC   : M + 4-head polarity-independent clause cross-attention routing
  F    : 9-frame multi-horizon teacher-forced control
  R    : 9-frame autoregressive Rollout-SADL + cumulative tangent H={5,15,30} + event head
  DS   : Contrastive verb residualization W_D + smooth odd sparsifier (zero LIBERO nouns / unseen adverbs)
  VS   : Verb-span contrastive prototypes + smooth odd sparsifier
  DSO  : DS + explicitly odd/homogeneous 6-DoF motor residual head O + 50% prev_action dropout
  FULL : MC + R + DS + O + Q (event-balanced sampling)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Safe headless EGL setup before importing robosuite / libero
os.makedirs("./.tmp_mujoco", exist_ok=True)
os.environ.setdefault("TMPDIR", "./.tmp_mujoco")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")
tempfile.tempdir = "./.tmp_mujoco"

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


def _setup_repo_imports(repo_root: str) -> None:
    src_dir = str(Path(repo_root) / "src")
    sadl_dir = str(Path(repo_root) / "third_party" / "SADL" / "src" / "model")
    for p in (src_dir, sadl_dir):
        if p not in sys.path:
            sys.path.insert(0, p)


# --------------------------------------------------------------------------------------
# Arm Specifications (Factorial Registry)
# --------------------------------------------------------------------------------------

ARM_SPECS: dict[str, dict[str, Any]] = {
    "BASE": dict(anchor=False, gru=False, clause="none", rollout="none", lex="orig", odd_actor=False, balanced=False, prev_drop=0.0),
    "A":    dict(anchor=True,  gru=False, clause="none", rollout="none", lex="orig", odd_actor=False, balanced=False, prev_drop=0.0),
    "M":    dict(anchor=True,  gru=True,  clause="none", rollout="none", lex="orig", odd_actor=False, balanced=False, prev_drop=0.5),
    "MP":   dict(anchor=True,  gru=True,  clause="pool", rollout="none", lex="orig", odd_actor=False, balanced=False, prev_drop=0.5),
    "MC":   dict(anchor=True,  gru=True,  clause="attn", rollout="none", lex="orig", odd_actor=False, balanced=False, prev_drop=0.5),
    "F":    dict(anchor=False, gru=False, clause="none", rollout="tf",   lex="orig", odd_actor=False, balanced=False, prev_drop=0.0),
    "R":    dict(anchor=False, gru=False, clause="none", rollout="ar",   lex="orig", odd_actor=False, balanced=False, prev_drop=0.0),
    "DS":   dict(anchor=False, gru=False, clause="none", rollout="none", lex="ds",   odd_actor=False, balanced=False, prev_drop=0.0),
    "VS":   dict(anchor=False, gru=False, clause="none", rollout="none", lex="vs",   odd_actor=False, balanced=False, prev_drop=0.0),
    "DSO":  dict(anchor=False, gru=False, clause="none", rollout="none", lex="ds",   odd_actor=True,  balanced=False, prev_drop=0.5),
    "FULL": dict(anchor=True,  gru=True,  clause="attn", rollout="ar",   lex="ds",   odd_actor=True,  balanced=True,  prev_drop=0.5),
    "FULL_NOQ": dict(anchor=True, gru=True, clause="attn", rollout="ar", lex="ds",   odd_actor=True,  balanced=False, prev_drop=0.5),
}


# --------------------------------------------------------------------------------------
# Generic Syntactic Clause Splitter & Action Neutralizer (ZERO LIBERO Nouns / Unseen Adverbs)
# --------------------------------------------------------------------------------------

# Purely generic English manipulation verb/direction patterns.
# Strictly excludes all unseen test adverbs (rapidly/hurry/swiftly/hastily/gently/carefully/cautiously/delicately/steadily)
# and excludes all LIBERO-specific object names.
_GENERIC_ACTION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(pull\s+open|push\s+shut|push\s+closed|switch\s+on|switch\s+off|turn\s+on|turn\s+off|pick\s+up|lift\s+up|put\s+down|set\s+down|take\s+out\s+of|take\s+out|pull\s+out\s+of|pull\s+out|remove\s+from|insert\s+into|put\s+into|put\s+in|place\s+in|place\s+into|place\s+on|put\s+on|push\s+away|pull\s+back|slide\s+open|slide\s+shut|slide\s+closed)\b", re.I), "manipulate"),
    (re.compile(r"\b(open|close|shut|push|pull|pick|lift|put|place|insert|take|remove|move|slide|stack|grab|grasp|drop|flip|rotate|press|shift|bring|carry)\b", re.I), "manipulate"),
    (re.compile(r"\b(to\s+the\s+front\s+of|to\s+the\s+back\s+of|back\s+from|away\s+from|to\s+the\s+front|to\s+the\s+back|to\s+the\s+left|to\s+the\s+right|leftward|rightward|forward|backward|inside|outside|out\s+of|into|in)\b", re.I), "at"),
]

_GENERIC_TEMPO_SEEN = re.compile(r"^\s*(slowly|slow\s+down\s+and|slow\s+down,?|quickly|fast,?)\s+", re.I)

_GENERIC_OBJECT_NOUNS = [
    "box", "cup", "door", "machine", "book", "tool", "container", "device",
    "handle", "panel", "object", "item", "block", "tray", "lid", "knob",
]

_GENERIC_VERB_SPECS = [
    ("open",    ["open the {o}", "pull open the {o}", "open up the {o}"],
                ["close the {o}", "shut the {o}", "push shut the {o}"]),
    ("power",   ["switch on the {o}", "turn on the {o}", "power on the {o}"],
                ["switch off the {o}", "turn off the {o}", "power off the {o}"]),
    ("vert",    ["pick up the {o}", "lift up the {o}", "raise the {o}"],
                ["put down the {o}", "set down the {o}", "lower the {o}"]),
    ("depth",   ["push the {o} forward", "push the {o} to the front", "push the {o} away"],
                ["pull the {o} backward", "pull the {o} back", "pull the {o} back from the surface"]),
    ("contain", ["put the {o} in the holder", "insert the {o} inside", "put the {o} in the container"],
                ["take the {o} out of the holder", "remove the {o} outside", "take the {o} out of the container"]),
    ("lat",     ["move the {o} to the left", "slide the {o} leftward", "shift the {o} to the left"],
                ["move the {o} to the right", "slide the {o} rightward", "shift the {o} to the right"]),
]

# Seen-only tempo templates (NEVER any unseen test adverbs!)
_GENERIC_TEMPO_CARRIERS = [
    "open the {o}", "close the {o}", "pick up the {o}", "put the {o} in the holder",
    "push the {o} forward", "turn on the {o}", "move the {o} to the left", "manipulate the {o}",
]
_SEEN_FAST_TEMPLATES = ["quickly {s}", "fast, {s}"]
_SEEN_SLOW_TEMPLATES = ["slowly {s}", "slow down and {s}"]

_FORBIDDEN_TEST_WORDS = {
    "rapidly", "hurry", "swiftly", "hastily", "gently", "carefully", "cautiously", "delicately", "steadily",
}


def neutralize_action(text: str) -> str:
    """Replace generic English action verbs & directional particles with a neutral placeholder,
    preserving objects, spatial nouns, and any unknown adverb prefixes identically for pos/neg pairs."""
    s = text.strip()
    for pat, repl in _GENERIC_ACTION_PATTERNS:
        s = pat.sub(repl, s)
    s = re.sub(r"\b(manipulate)(\s+manipulate)+\b", "manipulate", s, flags=re.I)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_seen_tempo(text: str) -> str:
    return _GENERIC_TEMPO_SEEN.sub("", text.strip()).strip()


def split_clauses(instruction: str, max_clauses: int = 4) -> list[str]:
    """Generic English clause splitter (conjunctions & punctuation only; no task tables)."""
    s = instruction.strip()
    # Keep seen tempo prefix if present to propagate to clauses
    m_pref = _GENERIC_TEMPO_SEEN.match(s)
    pref = m_pref.group(0) if m_pref else ""
    body = s[len(pref):].strip() if pref else s

    # Split on "and then", "then", ";", or "and <verb>"
    parts = re.split(
        r"\s*(?:;\s*|\band\s+then\b|\bthen\b|\band\s+(?=(?:open|close|shut|turn|switch|pick|lift|put|place|push|pull|take|remove|move|slide|stack|insert|grab|drop)\b))\s*",
        body,
        flags=re.I,
    )
    parts = [p.strip(" ,.") for p in parts if p and p.strip(" ,.")]
    if not parts:
        parts = [body]
    parts = [pref + p for p in parts[:max_clauses]]
    return parts


def extract_verb_span(text: str) -> str:
    """Extract generic English action verb + directional particle span (for VS arm)."""
    s = strip_seen_tempo(text.lower())
    hits = []
    for pat, _ in _GENERIC_ACTION_PATTERNS:
        for m in pat.finditer(s):
            hits.append((m.start(), m.group(0)))
    if not hits:
        return "manipulate"
    hits.sort(key=lambda x: x[0])
    seen = []
    for _, w in hits:
        if w not in seen:
            seen.append(w)
    return " ".join(seen[:3])


# --------------------------------------------------------------------------------------
# Transformers-v5 Safe SigLIP Wrapper + Contrastive Residualized Lexical Subspaces
# --------------------------------------------------------------------------------------

class SafeSigLIPEmbedder:
    """Transformers 4.x & 5.x safe SigLIP text encoder + original & Astra H2a/H2b subspaces."""

    def __init__(self, model_dir: str = "google/siglip-base-patch16-224", device: str = "cuda") -> None:
        from transformers import AutoModel, AutoProcessor
        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.model = AutoModel.from_pretrained(model_dir).to(device).eval()
        self._cache: dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def encode_texts(self, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        missing = [t for t in texts if t not in self._cache]
        if missing:
            unique_missing = sorted(set(missing))
            for i in range(0, len(unique_missing), batch_size):
                chunk = unique_missing[i : i + batch_size]
                inp = self.processor(
                    text=chunk, padding="max_length", truncation=True, return_tensors="pt"
                ).to(self.device)
                out = self.model.get_text_features(**inp)
                if hasattr(out, "pooler_output"):
                    out = out.pooler_output
                elif hasattr(out, "text_embeds"):
                    out = out.text_embeds
                feats = F.normalize(out.float(), dim=-1).cpu()
                for t, f in zip(chunk, feats):
                    self._cache[t] = f
        return torch.stack([self._cache[t] for t in texts], dim=0)

    def build_orig_lexical_subspace(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact original `open_solved_jepa` W_lex, U_act for baseline/Wall-1 arms."""
        templates = [
            "box", "cup", "door", "machine", "book", "tool",
            "container", "device", "middle compartment", "top compartment",
        ]
        verb_specs = [
            ("open", ["open the {o}", "pull open the {o}"], ["close the {o}", "shut the {o}"]),
            ("power", ["switch on the {o}", "turn on the {o}"], ["switch off the {o}", "turn off the {o}"]),
            ("vert", ["pick up the {o}", "lift up the {o}"], ["put down the {o}", "set down the {o}"]),
            ("depth", ["push the {o} forward", "push the {o} to the front"], ["pull the {o} backward", "pull the {o} back"]),
            ("contain", ["put the {o} in the holder", "insert the {o} inside"], ["take the {o} out of the holder", "remove the {o} outside"]),
            ("lat", ["move the {o} to the left", "slide the {o} leftward"], ["move the {o} to the right", "slide the {o} rightward"]),
            ("tempo", ["quickly manipulate the {o}", "fast, open the {o}"], ["slowly manipulate the {o}", "slow down, open the {o}"]),
        ]
        x_list, y_list = [], []
        k_axes = len(verb_specs)
        for idx, (_, pos_tmpls, neg_tmpls) in enumerate(verb_specs):
            for o in templates:
                for pt, nt in zip(pos_tmpls, neg_tmpls):
                    ep, en = self.encode_texts([pt.format(o=o), nt.format(o=o)])
                    yp = torch.zeros(k_axes); yp[idx] = 1.0
                    yn = torch.zeros(k_axes); yn[idx] = -1.0
                    y0 = torch.zeros(k_axes)
                    x_list.extend([ep, en, 0.5 * (ep + en), 0.5 * (ep + en)])
                    y_list.extend([yp, yn, y0, y0])
        static_scenes = [
            "a wooden cabinet", "the middle drawer of the cabinet", "a stove", "a black bowl",
            "a plate on the table", "cream cheese and bowl", "a basket", "a robot gripper",
            "a wine bottle and rack", "a cookie box and ramekin", "a microwave and mug",
        ]
        for es in self.encode_texts(static_scenes):
            x_list.extend([es, es])
            y_list.extend([torch.zeros(k_axes), torch.zeros(k_axes)])
        x = torch.stack(x_list, dim=0).float()
        y = torch.stack(y_list, dim=0).float()
        w_lex = torch.linalg.solve(x.T @ x + 0.03 * torch.eye(x.shape[1]), x.T @ y)
        u_act, _, _ = torch.linalg.svd(w_lex, full_matrices=False)
        return w_lex, u_act

    def build_contrastive_lexical_subspace(self) -> dict[str, torch.Tensor]:
        """Astra H2a/H2b contrastive verb residualization W_D + pure paired-difference w_tempo + verb prototypes.

        Strictly uses ONLY generic English nouns and seen-only speed words:
        ZERO LIBERO nouns, ZERO test reversal instructions, ZERO unseen adverbs.
        """
        # Guard: assert zero forbidden unseen test words in templates
        all_tmpl_str = " ".join(
            _GENERIC_OBJECT_NOUNS + _SEEN_FAST_TEMPLATES + _SEEN_SLOW_TEMPLATES
            + [t for _, ps, ns in _GENERIC_VERB_SPECS for t in ps + ns]
        ).lower()
        for fw in _FORBIDDEN_TEST_WORDS:
            assert fw not in all_tmpl_str, f"Leakage guard failed: {fw}"

        # 1. Six-axis paired-difference & residualized verb ridge W_D [768, 6]
        d_rows, y_rows = [], []
        proto_pos = torch.zeros(6, 768)
        proto_neg = torch.zeros(6, 768)
        for idx, (_, pos_tmpls, neg_tmpls) in enumerate(_GENERIC_VERB_SPECS):
            p_vecs, n_vecs = [], []
            for o in _GENERIC_OBJECT_NOUNS:
                for pt, nt in zip(pos_tmpls, neg_tmpls):
                    sp, sn = pt.format(o=o), nt.format(o=o)
                    s0p, s0n = neutralize_action(sp), neutralize_action(sn)
                    ep, en, e0p, e0n = self.encode_texts([sp, sn, s0p, s0n])
                    rp = ep - e0p
                    rn = en - e0n
                    d_pair = 0.5 * (ep - en)
                    yp = torch.zeros(6); yp[idx] = 1.0
                    yn = torch.zeros(6); yn[idx] = -1.0
                    y0 = torch.zeros(6)
                    # Paired difference + residualized pos/neg + pair-sum cancellation anchor
                    d_rows.extend([d_pair, -d_pair, rp, rn, rp + rn])
                    y_rows.extend([yp, yn, yp, yn, y0])
                    # Verb-span prototypes for VS arm
                    vp_e, vn_e = self.encode_texts([extract_verb_span(sp), extract_verb_span(sn)])
                    p_vecs.append(vp_e)
                    n_vecs.append(vn_e)
            proto_pos[idx] = F.normalize(torch.stack(p_vecs).mean(0), dim=-1)
            proto_neg[idx] = F.normalize(torch.stack(n_vecs).mean(0), dim=-1)

        # Generic neutral residuals -> 0 (NO LIBERO nouns!)
        for o in _GENERIC_OBJECT_NOUNS:
            e_n = self.encode_texts([f"manipulate the {o}"])[0]
            d_rows.append(torch.zeros_like(e_n))
            y_rows.append(torch.zeros(6))

        D = torch.stack(d_rows, dim=0).float()
        Y = torch.stack(y_rows, dim=0).float()
        w_d = torch.linalg.solve(D.T @ D + 0.05 * torch.eye(D.shape[1]), D.T @ Y)  # [768, 6]

        # 2. Pure paired-difference tempo vector w_tempo [768, 1] evaluated directly on e(u)
        # (so unseen adverbs like "rapidly"/"gently" are NEVER stripped before tempo projection!)
        t_rows, ty_rows = [], []
        for o in _GENERIC_OBJECT_NOUNS[:10]:
            for carrier in _GENERIC_TEMPO_CARRIERS:
                base = carrier.format(o=o)
                eb = self.encode_texts([base])[0]
                t_rows.extend([eb, eb])
                ty_rows.extend([0.0, 0.0])
                for ft, st in zip(_SEEN_FAST_TEMPLATES, _SEEN_SLOW_TEMPLATES):
                    ef, es = self.encode_texts([ft.format(s=base), st.format(s=base)])
                    dt = 0.5 * (ef - es)
                    t_rows.extend([dt, -dt, ef - eb, es - eb, 0.5 * (ef + es) - eb])
                    ty_rows.extend([1.0, -1.0, 1.0, -1.0, 0.0])
        T_mat = torch.stack(t_rows, dim=0).float()
        T_y = torch.tensor(ty_rows, dtype=torch.float32).unsqueeze(-1)
        w_tempo = torch.linalg.solve(T_mat.T @ T_mat + 0.05 * torch.eye(T_mat.shape[1]), T_mat.T @ T_y)  # [768, 1]
        # Calibrate w_tempo scale so seen fast/slow difference has unit magnitude (~1.0)
        with torch.no_grad():
            f_cal = self.encode_texts([f"quickly open the {o}" for o in _GENERIC_OBJECT_NOUNS[:8]])
            s_cal = self.encode_texts([f"slowly open the {o}" for o in _GENERIC_OBJECT_NOUNS[:8]])
            cal_gap = ((f_cal - s_cal) @ w_tempo).mean().abs().clamp_min(1e-3).item()
            w_tempo = w_tempo * (2.0 / cal_gap)

        w_full = torch.cat([w_d, w_tempo], dim=-1)  # [768, 7]
        u_act, _, _ = torch.linalg.svd(w_full, full_matrices=False)  # [768, 7]

        return {
            "w_d": w_d,
            "w_tempo": w_tempo,
            "u_act": u_act,
            "proto_pos": proto_pos,  # [6, 768]
            "proto_neg": proto_neg,  # [6, 768]
        }


# --------------------------------------------------------------------------------------
# Instruction Precomputation (Full + Neutralized + Clauses + Verb Spans)
# --------------------------------------------------------------------------------------

MAX_CLAUSES = 4


def encode_instruction_bundle(
    instructions: list[str],
    siglip: SafeSigLIPEmbedder,
) -> dict[str, dict[str, torch.Tensor]]:
    """Precompute SigLIP tensors for each instruction string (both full & clause-split)."""
    uniq = sorted(set(instructions))
    all_texts: set[str] = set()
    parsed: dict[str, list[tuple[str, str, str]]] = {}

    for ins in uniq:
        all_texts.add(ins)
        all_texts.add(neutralize_action(ins))
        all_texts.add(extract_verb_span(ins))
        clauses = split_clauses(ins, max_clauses=MAX_CLAUSES)
        cl_triples = []
        for cl in clauses:
            cl_n = neutralize_action(cl)
            cl_v = extract_verb_span(cl)
            all_texts.update([cl, cl_n, cl_v])
            cl_triples.append((cl, cl_n, cl_v))
        parsed[ins] = cl_triples

    text_list = sorted(all_texts)
    embs = siglip.encode_texts(text_list)
    emap = {t: e for t, e in zip(text_list, embs)}

    bundle: dict[str, dict[str, torch.Tensor]] = {}
    for ins in uniq:
        cl_triples = parsed[ins]
        c_e = torch.zeros(MAX_CLAUSES, 768)
        c_en = torch.zeros(MAX_CLAUSES, 768)
        c_ev = torch.zeros(MAX_CLAUSES, 768)
        c_mask = torch.zeros(MAX_CLAUSES)
        for j, (cl, cl_n, cl_v) in enumerate(cl_triples):
            c_e[j] = emap[cl]
            c_en[j] = emap[cl_n]
            c_ev[j] = emap[cl_v]
            c_mask[j] = 1.0
        bundle[ins] = {
            "e": emap[ins],
            "e_neut": emap[neutralize_action(ins)],
            "e_verb": emap[extract_verb_span(ins)],
            "c_e": c_e,
            "c_en": c_en,
            "c_ev": c_ev,
            "c_mask": c_mask,
        }
    return bundle


# --------------------------------------------------------------------------------------
# Dataset (Episode-Start Anchor, Causal Burn-In Prefix, 9-Frame Rollout, Event-Balanced Q)
# --------------------------------------------------------------------------------------

@dataclass
class EpisodeRec:
    suite: str
    task_id: int
    global_task_id: int
    hdf5_path: str
    demo_key: str
    instruction: str
    agentview: np.ndarray  # [L, 3, 128, 128] uint8
    wrist: np.ndarray      # [L, 3, 128, 128] uint8
    proprio: np.ndarray    # [L, 12] float32 (normalized)
    actions: np.ndarray    # [L, 7] float32
    events: np.ndarray     # int64 timestamps of gripper transitions


def _detect_gripper_events(actions: np.ndarray) -> np.ndarray:
    grip = actions[:, 6]
    chg = np.where(np.abs(np.diff(grip)) > 0.5)[0] + 1
    return chg.astype(np.int64)


def load_corpus_v2(
    siglip: SafeSigLIPEmbedder,
    repo_root: str,
    train_demos: int = 20,
    val_demos: int = 4,
) -> dict[str, Any]:
    from dataset import SUITES, SEEN_SLOW_PREFIXES, SEEN_FAST_PREFIXES, discover_libero_hdf5s, extract_proprio_from_hdf5_obs
    by_suite = discover_libero_hdf5s(extra_data_root=os.path.join(repo_root, "data"))
    # Fallback search explicitly in repo_root/data/libero
    if sum(len(v) for v in by_suite.values()) < 40:
        import glob
        by_suite = {s: sorted(glob.glob(os.path.join(repo_root, "data", "libero", s, "*.hdf5"))) for s in SUITES}

    raw_train: list[EpisodeRec] = []
    raw_val: list[EpisodeRec] = []
    all_instructions: list[str] = []
    task_catalog: list[dict[str, Any]] = []
    all_proprio_rows = []
    global_tid = 0

    for suite in SUITES:
        files = by_suite[suite]
        if len(files) != 10:
            raise RuntimeError(f"Expected 10 HDF5s for {suite}, found {len(files)} under {repo_root}/data/libero")
        for local_tid, fpath in enumerate(files):
            with h5py.File(fpath, "r") as hf:
                pinfo = json.loads(hf["data"].attrs["problem_info"])
                instruction = str(pinfo["language_instruction"]).strip()
                demo_keys = sorted(list(hf["data"].keys()), key=lambda k: int(k.split("_")[-1]))
                for di, dk in enumerate(demo_keys[: train_demos + val_demos]):
                    grp = hf["data"][dk]
                    av = np.transpose(grp["obs/agentview_rgb"][:], (0, 3, 1, 2)).copy()
                    wr = np.transpose(grp["obs/eye_in_hand_rgb"][:], (0, 3, 1, 2)).copy()
                    pr = extract_proprio_from_hdf5_obs(grp["obs"])
                    ac = grp["actions"][:].astype(np.float32)
                    rec = EpisodeRec(
                        suite=suite, task_id=local_tid, global_task_id=global_tid,
                        hdf5_path=fpath, demo_key=dk, instruction=instruction,
                        agentview=av, wrist=wr, proprio=pr, actions=ac,
                        events=_detect_gripper_events(ac),
                    )
                    if di < train_demos:
                        raw_train.append(rec)
                        all_proprio_rows.append(pr)
                    else:
                        raw_val.append(rec)
            all_instructions.append(instruction)
            task_catalog.append({
                "global_task_id": global_tid, "suite": suite, "local_task_id": local_tid,
                "hdf5_path": fpath, "instruction": instruction,
            })
            global_tid += 1

    cat_pr = np.concatenate(all_proprio_rows, axis=0)
    p_mean = cat_pr.mean(axis=0).astype(np.float32)
    p_std = np.clip(cat_pr.std(axis=0), 1e-4, None).astype(np.float32)
    for rec in raw_train + raw_val:
        rec.proprio = ((rec.proprio - p_mean) / p_std).astype(np.float32)

    texts = []
    for ins in all_instructions:
        texts.append(ins)
        for p in SEEN_SLOW_PREFIXES + SEEN_FAST_PREFIXES:
            texts.append(p + ins)

    instr_bundle = encode_instruction_bundle(texts, siglip)
    w_lex_orig, u_act_orig = siglip.build_orig_lexical_subspace()
    lex_contrast = siglip.build_contrastive_lexical_subspace()

    return {
        "train_episodes": raw_train,
        "val_episodes": raw_val,
        "task_catalog": task_catalog,
        "instr_bundle": instr_bundle,
        "proprio_mean": p_mean,
        "proprio_std": p_std,
        "w_lex_orig": w_lex_orig,
        "u_act_orig": u_act_orig,
        "lex_contrast": lex_contrast,
    }


class LiberoV2Dataset(Dataset):
    """Extended dataset supporting real episode-start anchor, causal burn-in prefix,
    9-frame rollout windows, event labels, and Q event-balanced sampling."""

    def __init__(
        self,
        episodes: list[EpisodeRec],
        instr_bundle: dict[str, dict[str, torch.Tensor]],
        window_frames: int = 6,
        burnin_max: int = 8,
        need_burnin: bool = False,
        balanced_q: bool = False,
        samples_per_epoch: int = 48000,
        is_val: bool = False,
    ) -> None:
        self.episodes = episodes
        self.instr_bundle = instr_bundle
        self.window_frames = window_frames
        self.burnin_max = burnin_max
        self.need_burnin = need_burnin
        self.balanced_q = balanced_q and (not is_val)
        self.samples_per_epoch = samples_per_epoch
        self.is_val = is_val
        self.chunk_steps = 5

        # Group by global_task_id for Q task-uniform event-balanced sampling
        self.by_task: dict[int, list[EpisodeRec]] = {}
        for ep in episodes:
            self.by_task.setdefault(ep.global_task_id, []).append(ep)
        self.task_ids = sorted(self.by_task.keys())

    def __len__(self) -> int:
        return len(self.episodes) * 6 if self.is_val else self.samples_per_epoch

    @staticmethod
    def _resample_action_chunk(actions: np.ndarray, start: int, stride: int, chunk_steps: int = 5) -> np.ndarray:
        length = len(actions)
        if stride == chunk_steps:
            idxs = np.clip(np.arange(start, start + chunk_steps), 0, length - 1)
            return actions[idxs].astype(np.float32)
        t_src = np.linspace(start, min(start + stride, length - 1), num=chunk_steps + 1)
        out = np.zeros((chunk_steps, actions.shape[1]), dtype=np.float32)
        scale = float(stride) / float(chunk_steps)
        for k in range(chunk_steps):
            idx = int(np.clip(round(0.5 * (t_src[k] + t_src[k + 1])), 0, length - 1))
            out[k, :6] = np.clip(actions[idx, :6] * scale, -1.0, 1.0)
            out[k, 6] = actions[idx, 6]
        return out

    def _pick_start(self, ep: EpisodeRec, stride: int, rng: Any) -> int:
        L = len(ep.actions)
        T = self.window_frames
        max_start = max(1, L - (T - 1) * stride - 1)
        if (not self.balanced_q) or (rng.rand() < 0.50) or (len(ep.events) == 0):
            return int(rng.randint(0, max_start))
        # Event-balanced half: equal draw across {pre-event, transition, post-event}
        ev = int(ep.events[rng.randint(0, len(ep.events))])
        bucket = int(rng.randint(0, 3))
        if bucket == 0:  # pre-contact
            hi = max(1, min(ev, max_start))
            return int(rng.randint(0, hi))
        elif bucket == 1:  # around transition
            lo = max(0, ev - 20)
            hi = max(lo + 1, min(ev + 10, max_start))
            return int(rng.randint(lo, hi))
        else:  # post-transition
            lo = min(ev, max_start - 1)
            return int(rng.randint(lo, max_start))

    def __getitem__(self, index: int) -> dict[str, Any]:
        from dataset import SEEN_SLOW_PREFIXES, SEEN_FAST_PREFIXES
        if self.is_val:
            ep = self.episodes[index % len(self.episodes)]
            rng = np.random.RandomState(index * 9973 + 17)
            stride = 5
            text_key = ep.instruction
        else:
            rng = np.random
            if self.balanced_q and rng.rand() < 0.50:
                tid = self.task_ids[rng.randint(0, len(self.task_ids))]
                eps_t = self.by_task[tid]
                ep = eps_t[rng.randint(0, len(eps_t))]
            else:
                ep = self.episodes[rng.randint(0, len(self.episodes))]
            u = rng.rand()
            if u < 0.70:
                stride = 5
                text_key = ep.instruction
            elif u < 0.85:
                stride = 2
                text_key = SEEN_SLOW_PREFIXES[rng.randint(0, len(SEEN_SLOW_PREFIXES))] + ep.instruction
            else:
                stride = 8
                text_key = SEEN_FAST_PREFIXES[rng.randint(0, len(SEEN_FAST_PREFIXES))] + ep.instruction

        L = len(ep.actions)
        T = self.window_frames
        t0 = self._pick_start(ep, stride, rng)
        frame_idxs = [min(t0 + k * stride, L - 1) for k in range(T)]
        goal_idx = min(frame_idxs[0] + 5 * stride + int(rng.randint(0, 15)), L - 1)

        av_seq = ep.agentview[frame_idxs]
        wr_seq = ep.wrist[frame_idxs]
        pr_seq = ep.proprio[frame_idxs]

        # Real episode-start frame t=0 (strictly causal!)
        av0 = ep.agentview[0]
        wr0 = ep.wrist[0]
        pr0 = ep.proprio[0]

        # Causal burn-in prefix strictly BEFORE t0 (t in [0, t0), always starting at t=0 if t0 > 0)
        K = self.burnin_max
        if self.need_burnin and t0 > 0:
            step_b = max(stride, int(math.ceil(t0 / float(K))))
            b_idxs = list(range(0, t0, step_b))[:K]
            if b_idxs[0] != 0:
                b_idxs[0] = 0
            b_len = len(b_idxs)
            pad = K - b_len
            b_idxs_pad = b_idxs + [b_idxs[-1]] * pad
        else:
            b_len = 0
            b_idxs_pad = [0] * K

        act_chunks, prev_chunks, rev_chunks, ev_labels = [], [], [], []
        for fi in frame_idxs:
            chunk = self._resample_action_chunk(ep.actions, fi, stride, 5)
            act_chunks.append(chunk.reshape(-1))
            if fi - stride >= 0:
                p_chunk = self._resample_action_chunk(ep.actions, fi - stride, stride, 5)
            else:
                p_chunk = np.zeros((5, 7), dtype=np.float32)
                avail = min(fi, 5)
                if avail > 0:
                    p_chunk[-avail:] = ep.actions[fi - avail : fi]
                    p_chunk[-avail:, :6] = np.clip(p_chunk[-avail:, :6] * (float(stride) / 5.0), -1.0, 1.0)
            prev_chunks.append(p_chunk.reshape(-1))
            r_chunk = chunk[::-1].copy()
            r_chunk[:, :6] = -r_chunk[:, :6]
            r_chunk[:, 6] = -r_chunk[:, 6]
            rev_chunks.append(r_chunk.reshape(-1))
            # Upcoming gripper event within next 15 ticks (observable demo signal, training-only!)
            has_ev = 1.0 if np.any((ep.events > fi) & (ep.events <= fi + 15)) else 0.0
            ev_labels.append(has_ev)

        tb = self.instr_bundle[text_key]
        out: dict[str, Any] = {
            "agentview": torch.from_numpy(av_seq),
            "wrist": torch.from_numpy(wr_seq),
            "proprio": torch.from_numpy(pr_seq),
            "ep0_agentview": torch.from_numpy(av0),
            "ep0_wrist": torch.from_numpy(wr0),
            "ep0_proprio": torch.from_numpy(pr0),
            "goal_agentview": torch.from_numpy(ep.agentview[goal_idx]),
            "goal_wrist": torch.from_numpy(ep.wrist[goal_idx]),
            "goal_proprio": torch.from_numpy(ep.proprio[goal_idx]),
            "action": torch.from_numpy(np.stack(act_chunks, axis=0)),
            "prev_action": torch.from_numpy(np.stack(prev_chunks, axis=0)),
            "rev_action": torch.from_numpy(np.stack(rev_chunks, axis=0)),
            "event_label": torch.tensor(ev_labels, dtype=torch.float32),
            "t0_is_zero": torch.tensor(1.0 if t0 == 0 else 0.0, dtype=torch.float32),
            "e": tb["e"],
            "e_neut": tb["e_neut"],
            "e_verb": tb["e_verb"],
            "c_e": tb["c_e"],
            "c_en": tb["c_en"],
            "c_ev": tb["c_ev"],
            "c_mask": tb["c_mask"],
        }
        if self.need_burnin:
            out["burn_av"] = torch.from_numpy(ep.agentview[b_idxs_pad])
            out["burn_wr"] = torch.from_numpy(ep.wrist[b_idxs_pad])
            out["burn_pr"] = torch.from_numpy(ep.proprio[b_idxs_pad])
            out["burn_len"] = torch.tensor(b_len, dtype=torch.long)
        return out


# --------------------------------------------------------------------------------------
# Architecture Modules: Memory (A/M), Lexical + Clause Tangent Head (DS/VS/MC/MP), Odd Actor (O)
# --------------------------------------------------------------------------------------

class CausalVisualMemory(nn.Module):
    """H1a: Initial-state anchor (A) + Causal Visual GRU Memory (M)."""

    def __init__(self, embed_dim: int = 256, gru_dim: int = 128, use_gru: bool = True) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.gru_dim = gru_dim
        self.use_gru = use_gru
        self.ln_z = nn.LayerNorm(embed_dim)
        self.ln_dz = nn.LayerNorm(embed_dim)
        self.ln_d0 = nn.LayerNorm(embed_dim)

        if use_gru:
            self.gru = nn.GRUCell(embed_dim * 3, gru_dim)
            in_dim = embed_dim * 3 + gru_dim
        else:
            self.gru = None
            in_dim = embed_dim * 3

        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Linear(384, embed_dim),
        )
        # Zero-init final residual projection so policy starts at exact baseline identity
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def step(
        self,
        z_t: torch.Tensor,
        z_0: torch.Tensor,
        z_prev: torch.Tensor,
        r_prev: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        d0 = self.ln_d0(z_t.float() - z_0.float())
        if self.use_gru:
            assert self.gru is not None
            if r_prev is None:
                r_prev = torch.zeros(z_t.shape[0], self.gru_dim, device=z_t.device, dtype=torch.float32)
            dz = self.ln_dz(z_t.float() - z_prev.float())
            x_gru = torch.cat([self.ln_z(z_t.float()), dz, d0], dim=-1)
            r_new = self.gru(x_gru, r_prev.float())
            q_in = torch.cat([z_t.float(), z_0.float(), d0, r_new], dim=-1)
            q_t = z_t.float() + self.mlp(q_in)
            return q_t, r_new
        else:
            q_in = torch.cat([z_t.float(), z_0.float(), d0], dim=-1)
            q_t = z_t.float() + self.mlp(q_in)
            return q_t, None


class TangentBundleV2(nn.Module):
    """Supports original W_lex, Astra H2a Contrastive Residualization (DS), H2b Verb-Span (VS),
    and H1b Polarity-Independent Clause Attention (MC) vs Matched Pooled Control (MP)."""

    def __init__(
        self,
        siglip_dim: int = 768,
        latent_dim: int = 256,
        fiber_rank: int = 16,
        lex_mode: str = "orig",
        clause_mode: str = "none",
        w_lex_orig: torch.Tensor | None = None,
        u_act_orig: torch.Tensor | None = None,
        lex_contrast: dict[str, torch.Tensor] | None = None,
        smooth_temp: float = 0.35,
    ) -> None:
        super().__init__()
        self.siglip_dim = siglip_dim
        self.latent_dim = latent_dim
        self.fiber_rank = fiber_rank
        self.lex_mode = lex_mode
        self.clause_mode = clause_mode
        self.smooth_temp = smooth_temp

        w_o = torch.zeros(siglip_dim, 7) if w_lex_orig is None else w_lex_orig.float()
        u_o = torch.zeros(siglip_dim, 7) if u_act_orig is None else u_act_orig.float()
        self.register_buffer("w_lex_orig", w_o)
        self.register_buffer("u_act_orig", u_o)

        lc = lex_contrast or {}
        self.register_buffer("w_d", lc.get("w_d", torch.zeros(siglip_dim, 6)).float())
        self.register_buffer("w_tempo", lc.get("w_tempo", torch.zeros(siglip_dim, 1)).float())
        self.register_buffer("u_act_c", lc.get("u_act", torch.zeros(siglip_dim, 7)).float())
        self.register_buffer("proto_pos", lc.get("proto_pos", torch.zeros(6, siglip_dim)).float())
        self.register_buffer("proto_neg", lc.get("proto_neg", torch.zeros(6, siglip_dim)).float())

        self.fiber_linear = nn.Linear(6, fiber_rank, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.fiber_linear.weight)

        self.tempo_beta = nn.Parameter(torch.tensor(0.5))

        self.locus_proj = nn.Sequential(
            nn.Linear(siglip_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.jacobian_net = nn.Sequential(
            nn.Linear(latent_dim + 256, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, latent_dim * fiber_rank),
        )

        # Polarity-independent 4-head clause routing (MC) / matched capacity projection (MP)
        if clause_mode in ("attn", "pool"):
            self.route_dim = 128
            self.route_heads = 4
            self.q_proj = nn.Linear(latent_dim, self.route_dim)
            self.k_proj = nn.Linear(256, self.route_dim)

    def _decompose_single(
        self,
        e: torch.Tensor,
        e_neut: torch.Tensor | None = None,
        e_verb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (e_locus [...,768], v_dir [...,R], gamma [...,1], c_dir [...,6])."""
        ef = F.normalize(e.float(), dim=-1)
        if self.lex_mode == "orig":
            c_lex = ef @ self.w_lex_orig
            c_dir = c_lex[..., :6]
            c_tempo = c_lex[..., 6]
            proj_a = ef @ self.u_act_orig
            e_locus = F.normalize(ef - proj_a @ self.u_act_orig.T, dim=-1)
            sparse_dir = c_dir * c_dir.abs().square()
            sparse_dir = F.normalize(sparse_dir, dim=-1, eps=1e-6)
        else:
            en = ef if e_neut is None else F.normalize(e_neut.float(), dim=-1)
            if self.lex_mode == "ds":
                r_verb = ef - en
                c_dir = r_verb @ self.w_d  # [..., 6]
            elif self.lex_mode == "vs":
                ev = ef if e_verb is None else F.normalize(e_verb.float(), dim=-1)
                c_dir = (ev @ self.proto_pos.T) - (ev @ self.proto_neg.T)  # [..., 6]
            else:
                raise ValueError(self.lex_mode)

            # Pure paired-difference tempo coordinate directly on ef (preserves unseen adverbs!)
            c_tempo = (ef @ self.w_tempo).squeeze(-1)

            # Polarity-neutralized locus: neutralized text projected orthogonal to U_act_c
            proj_a = en @ self.u_act_c
            e_locus = F.normalize(en - proj_a @ self.u_act_c.T, dim=-1)

            # Smooth odd sparsification s(c) = norm(c * softmax(|c|/T)), strictly s(-c) = -s(c)
            # Safe zero-guard for genuinely neutral instructions
            c_abs = c_dir.abs()
            c_scale = c_abs.max(dim=-1, keepdim=True).values.clamp_min(1e-6)
            w_s = F.softmax((c_abs / c_scale) / self.smooth_temp, dim=-1)
            s_raw = c_dir * w_s
            s_norm = s_raw.norm(dim=-1, keepdim=True)
            sparse_dir = torch.where(s_norm > 1e-5, s_raw / s_norm.clamp_min(1e-6), torch.zeros_like(s_raw))

        v_dir = self.fiber_linear(sparse_dir)  # strictly bias-free!
        v_norm = v_dir.norm(dim=-1, keepdim=True)
        v_dir = torch.where(v_norm > 1e-5, v_dir / v_norm.clamp_min(1e-6), torch.zeros_like(v_dir))

        beta = self.tempo_beta.clamp(0.05, 2.0)
        gamma = torch.exp(beta * torch.tanh(2.5 * c_tempo)).unsqueeze(-1)
        return e_locus, v_dir, gamma, c_dir

    def forward(
        self,
        q_t: torch.Tensor,
        e: torch.Tensor,
        e_neut: torch.Tensor | None = None,
        e_verb: torch.Tensor | None = None,
        c_e: torch.Tensor | None = None,
        c_en: torch.Tensor | None = None,
        c_ev: torch.Tensor | None = None,
        c_mask: torch.Tensor | None = None,
        detach_state: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        q_in = q_t.detach().float() if detach_state else q_t.float()

        if self.clause_mode == "none" or c_e is None or c_mask is None:
            e_locus, v_dir, gamma, c_dir = self._decompose_single(e, e_neut, e_verb)
            v_scaled = gamma * v_dir
            base_cond = torch.cat([q_in, self.locus_proj(e_locus)], dim=-1)
            jac = self.jacobian_net(base_cond).view(-1, self.latent_dim, self.fiber_rank)
            m_hat = torch.bmm(jac, v_scaled.unsqueeze(-1)).squeeze(-1)
            return m_hat, v_scaled, {"c_dir": c_dir, "e_locus": e_locus, "gamma": gamma, "v_dir": v_dir}

        # Clause-level decomposition [B, C, ...]
        B, C, _ = c_e.shape
        e_loc_c, v_dir_c, gam_c, c_dir_c = self._decompose_single(c_e, c_en, c_ev)
        # Neutralized clause locus projection (ZERO signed verb polarity!)
        loc_feat = self.locus_proj(e_loc_c)  # [B, C, 256]

        if self.clause_mode == "attn":
            # 4-head cross-attention over polarity-neutralized clause loci
            H = self.route_heads
            Dh = self.route_dim // H
            Q = self.q_proj(q_in).view(B, H, 1, Dh)          # [B, H, 1, Dh]
            K = self.k_proj(loc_feat).view(B, C, H, Dh).transpose(1, 2)  # [B, H, C, Dh]
            logits = (Q @ K.transpose(-2, -1)).squeeze(2) / math.sqrt(Dh)  # [B, H, C]
            logits = logits.mean(dim=1)  # [B, C]
            logits = logits.masked_fill(c_mask < 0.5, -1e9)
            alpha = F.softmax(logits, dim=-1)  # [B, C]
        else:
            # MP matched control: uniform average over valid clauses
            alpha = c_mask / c_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)

        # Compute per-clause Jacobian tangent vector and route with polarity-independent alpha!
        v_scaled_c = gam_c * v_dir_c  # [B, C, R]
        q_exp = q_in[:, None, :].expand(B, C, -1)
        base_c = torch.cat([q_exp, loc_feat], dim=-1).reshape(B * C, -1)
        jac_c = self.jacobian_net(base_c).view(B, C, self.latent_dim, self.fiber_rank)
        m_c = torch.matmul(jac_c, v_scaled_c.unsqueeze(-1)).squeeze(-1)  # [B, C, D]
        m_hat = (alpha.unsqueeze(-1) * m_c).sum(dim=1)  # [B, D]
        v_scaled = (alpha.unsqueeze(-1) * v_scaled_c).sum(dim=1)  # [B, R]
        # Diagnostics from primary/routed clause
        e_locus_out = (alpha.unsqueeze(-1) * e_loc_c).sum(dim=1)
        c_dir_out = (alpha.unsqueeze(-1) * c_dir_c).sum(dim=1)
        return m_hat, v_scaled, {"c_dir": c_dir_out, "e_locus": e_locus_out, "alpha": alpha, "v_dir": v_dir_c[:, 0]}


class OddResidualActor(nn.Module):
    """Astra H2c (Arm O): Explicitly odd & scale-covariant 6-DoF pose residual + common gripper branch.

      a_pose = B_pose(x) + W_pose(x) @ (g(x) * (P_m @ m))
      a_grip = B_grip(x, |m|)

    Exact mathematical properties at fixed x:
      1. a_signed(x, -m) == -a_signed(x, m)         (exact counterfactual motor reversal!)
      2. a_signed(x, gamma * m) == gamma * a_signed(x, m)  (exact speed scaling + direction preservation!)
      3. Gripper stays in B_grip (never spuriously flipped by sign of m).
    """

    def __init__(self, embed_dim: int = 256, chunk_steps: int = 5, rank: int = 64) -> None:
        super().__init__()
        self.chunk_steps = chunk_steps
        self.pose_dim = chunk_steps * 6  # 30
        self.grip_dim = chunk_steps      # 5
        self.rank = rank
        in_x = embed_dim * 2  # [q_t, prev_emb]

        self.x_trunk = nn.Sequential(
            nn.Linear(in_x, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
        )
        # Strictly linear (bias=False) projection of m into intent basis
        self.m_proj = nn.Linear(embed_dim, rank, bias=False)
        self.x_gate = nn.Sequential(nn.Linear(512, rank), nn.Tanh())
        # State-conditioned linear map [B, 30, rank]
        self.w_pose = nn.Linear(512, self.pose_dim * rank)
        # Small common pose bias (lightly L2-regularized in training so directional motion flows through m!)
        self.b_pose = nn.Linear(512, self.pose_dim)
        nn.init.zeros_(self.b_pose.weight)
        nn.init.zeros_(self.b_pose.bias)

        # Gripper & log_std depend on (x, |m|) — even in m!
        self.grip_head = nn.Sequential(
            nn.Linear(512 + embed_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, self.grip_dim),
        )
        self.log_std_head = nn.Linear(512, chunk_steps * 7)

    def forward(
        self, q_t: torch.Tensor, m_t: torch.Tensor, prev_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.cat([q_t.float(), prev_emb.float()], dim=-1)
        hx = self.x_trunk(x)  # [B, 512]
        m_f = m_t.float()

        # Exactly odd & homogeneous in m_f:
        h_odd = self.x_gate(hx) * self.m_proj(m_f)  # [B, rank]
        W = self.w_pose(hx).view(-1, self.pose_dim, self.rank)  # [B, 30, rank]
        a_signed = torch.bmm(W, h_odd.unsqueeze(-1)).squeeze(-1)  # [B, 30]
        b_pose = self.b_pose(hx)  # [B, 30]
        a_pose = (b_pose + a_signed).view(-1, self.chunk_steps, 6)

        # Gripper in common even branch (uses |m|)
        a_grip = self.grip_head(torch.cat([hx, m_f.abs()], dim=-1)).view(-1, self.chunk_steps, 1)
        mean = torch.cat([a_pose, a_grip], dim=-1).reshape(-1, self.chunk_steps * 7)
        log_std = self.log_std_head(hx).clamp(-5.0, 1.0)
        return mean, log_std, b_pose

    def action_mean(self, q_t: torch.Tensor, m_t: torch.Tensor, prev_emb: torch.Tensor) -> torch.Tensor:
        mean, _, _ = self.forward(q_t, m_t, prev_emb)
        return mean


# --------------------------------------------------------------------------------------
# Unified LIBERO v2 Model
# --------------------------------------------------------------------------------------

class LiberoV2Model(nn.Module):
    def __init__(
        self,
        arm: str,
        w_lex_orig: torch.Tensor | None = None,
        u_act_orig: torch.Tensor | None = None,
        lex_contrast: dict[str, torch.Tensor] | None = None,
        pretrained_backbone: bool = True,
    ) -> None:
        super().__init__()
        from models import DualViewSpatialEncoder
        from module import ARPredictor, Embedder, IntentActionActor, MLP  # type: ignore

        self.arm = arm
        self.spec = ARM_SPECS[arm]
        self.embed_dim = 256
        self.chunk_steps = 5
        self.single_act_dim = 7
        self.action_dim = 35
        self.history_size = 3

        self.encoder = DualViewSpatialEncoder(proprio_dim=12, embed_dim=256, pretrained=pretrained_backbone)
        self.projector = MLP(input_dim=256, hidden_dim=1024, output_dim=256, norm_fn=nn.BatchNorm1d)
        self.action_encoder = Embedder(input_dim=35, emb_dim=256)
        self.predictor = ARPredictor(
            num_frames=3, depth=4, heads=8, mlp_dim=1024,
            input_dim=256, hidden_dim=256, output_dim=256, dim_head=32, dropout=0.05,
        )
        self.pred_proj = MLP(input_dim=256, hidden_dim=1024, output_dim=256, norm_fn=nn.BatchNorm1d)

        if self.spec["anchor"] or self.spec["gru"]:
            self.memory = CausalVisualMemory(embed_dim=256, gru_dim=128, use_gru=self.spec["gru"])
        else:
            self.memory = None

        self.tangent_head = TangentBundleV2(
            siglip_dim=768, latent_dim=256, fiber_rank=16,
            lex_mode=self.spec["lex"],
            clause_mode=self.spec["clause"],
            w_lex_orig=w_lex_orig, u_act_orig=u_act_orig, lex_contrast=lex_contrast,
        )

        if self.spec["odd_actor"]:
            self.odd_actor = OddResidualActor(embed_dim=256, chunk_steps=5, rank=64)
            self.intent_actor = None
        else:
            self.odd_actor = None
            self.intent_actor = IntentActionActor(
                embed_dim=256, action_emb_dim=256, action_dim=35,
                hidden_dim=1024, depth=3, dropout=0.0, feature_layout="four_slot",
            )

        # Training-only auxiliary event progress head (H1c)
        if self.spec["rollout"] != "none":
            self.event_head = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))
        else:
            self.event_head = None

        # Online inference recurrent state
        self._z0: torch.Tensor | None = None
        self._z_prev: torch.Tensor | None = None
        self._r_prev: torch.Tensor | None = None

    def reset_memory(self) -> None:
        self._z0 = None
        self._z_prev = None
        self._r_prev = None

    def encode_sequence(self, av: torch.Tensor, wr: torch.Tensor, pr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(av, wr, pr)
        b, t, d = h.shape
        z = self.projector(h.reshape(b * t, d)).reshape(b, t, d)
        return h, z

    def encode_single(self, av: torch.Tensor, wr: torch.Tensor, pr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(av, wr, pr)
        z = self.projector(h)
        return h, z

    def compute_memory_sequence(
        self,
        z_seq: torch.Tensor,
        z_ep0: torch.Tensor,
        t0_is_zero: torch.Tensor,
        burn_av: torch.Tensor | None = None,
        burn_wr: torch.Tensor | None = None,
        burn_pr: torch.Tensor | None = None,
        burn_len: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Causal episode-start memory sequence q_seq [B, T, D]."""
        if self.memory is None:
            return z_seq.float()
        B, T, D = z_seq.shape
        device = z_seq.device

        # Episode-start anchor z_0: use z_seq[:, 0] when t0==0, else freshly encoded z_ep0
        z0 = torch.where(t0_is_zero.view(B, 1) > 0.5, z_seq[:, 0].float(), z_ep0.float())
        r_state = torch.zeros(B, self.memory.gru_dim, device=device, dtype=torch.float32) if self.memory.use_gru else None
        z_prev = z0.detach()

        # No-gradient causal prefix burn-in strictly before window start
        if self.memory.use_gru and burn_av is not None and burn_len is not None and int(burn_len.max().item()) > 0:
            K = burn_av.shape[1]
            with torch.no_grad():
                _, z_burn = self.encode_sequence(burn_av, burn_wr, burn_pr)  # [B, K, D]
                z_burn = z_burn.float()
                for k in range(K):
                    active = (k < burn_len).view(B, 1)
                    if not active.any():
                        break
                    zk = z_burn[:, k]
                    _, r_cand = self.memory.step(zk, z0.detach(), z_prev, r_state)
                    assert r_cand is not None
                    r_state = torch.where(active, r_cand, r_state)
                    z_prev = torch.where(active, zk, z_prev)

        # Truncated BPTT across the supervised window
        qs = []
        for t in range(T):
            zt = z_seq[:, t].float()
            zp = zt if (t == 0 and (burn_len is None or not self.memory.use_gru)) else z_prev
            if t == 0 and burn_len is not None:
                zp = torch.where((burn_len == 0).view(B, 1), zt, z_prev)
            qt, r_state = self.memory.step(zt, z0, zp, r_state)
            qs.append(qt)
            z_prev = zt
        return torch.stack(qs, dim=1)  # [B, T, D]

    def forward_predict_tf(self, z_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        """Teacher-forced sliding window prediction z_{1..T-1}."""
        b, t, d = z_seq.shape
        act_emb = self.action_encoder(act_seq)
        prefix = min(self.history_size, t - 1)
        starts = list(range(t - prefix))
        contexts = torch.cat([z_seq[:, i : i + prefix] for i in starts], dim=0)
        actions = torch.cat([act_emb[:, i : i + prefix] for i in starts], dim=0)
        raw = self.predictor(contexts, actions)
        proj = self.pred_proj(raw.reshape(-1, d)).reshape_as(raw)
        windows = proj.split(b, dim=0)
        return torch.cat([windows[0]] + [w[:, -1:] for w in windows[1:]], dim=1)

    def forward_rollout_ar(self, z_seq: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        """Autoregressive 6-step latent rollout feeding predicted latents back into ARPredictor."""
        b, t, d = z_seq.shape
        assert t >= self.history_size + 1
        act_emb = self.action_encoder(act_seq)  # [B, T, D]
        H = self.history_size
        # Seed history with ground-truth [0, 1, 2]
        z_hist = [z_seq[:, i] for i in range(H)]
        preds = []
        for k in range(t - H):
            ctx = torch.stack(z_hist[-H:], dim=1)            # [B, 3, D]
            act_w = act_emb[:, k : k + H]                    # [B, 3, D]
            raw = self.predictor(ctx, act_w)[:, -1]          # [B, D]
            z_next = self.pred_proj(raw)                     # [B, D]
            preds.append(z_next)
            z_hist.append(z_next)
        return torch.stack(preds, dim=1)  # [B, T-3, D]

    def action_nll(
        self,
        q_t: torch.Tensor,
        intent: torch.Tensor,
        prev_action: torch.Tensor,
        target_action: torch.Tensor,
        prev_drop_prob: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pa = prev_action.float()
        if prev_drop_prob > 0.0 and self.training:
            keep = (torch.rand(pa.shape[0], 1, device=pa.device) >= prev_drop_prob).float()
            pa = pa * keep
        prev_emb = self.action_encoder(pa[:, None, :])[:, 0]
        b_reg = torch.zeros((), device=q_t.device)
        if self.odd_actor is not None:
            mean, log_std, b_pose = self.odd_actor(q_t.float(), intent.float(), prev_emb.float())
            b_reg = b_pose.square().mean()
        else:
            assert self.intent_actor is not None
            mean, log_std = self.intent_actor(q_t.float(), intent.float(), prev_emb.float())
        mean, log_std = mean.float(), log_std.float()
        tgt = target_action.float()
        gauss_nll = 0.5 * ((tgt - mean).square() * torch.exp(-2.0 * log_std) + 2.0 * log_std).mean()
        l1_term = F.smooth_l1_loss(mean, tgt, beta=0.02)
        nll = 0.25 * gauss_nll + 2.5 * l1_term + 0.02 * b_reg
        mae = (mean - tgt).abs().mean().detach()
        return nll, mae, mean

    @torch.inference_mode()
    def act_direct(
        self,
        av: torch.Tensor,
        wr: torch.Tensor,
        pr: torch.Tensor,
        prev_action: torch.Tensor,
        instr_dict: dict[str, torch.Tensor],
        update_memory: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        _, z_t = self.encode_single(av, wr, pr)
        if self.memory is not None:
            if self._z0 is None or (not update_memory):
                z0 = z_t.float() if (self._z0 is None or not update_memory) else self._z0
                z_prev = z_t.float() if (self._z_prev is None or not update_memory) else self._z_prev
                r_prev = None if (not update_memory) else self._r_prev
                q_t, r_new = self.memory.step(z_t.float(), z0, z_prev, r_prev)
                if update_memory:
                    self._z0 = z_t.float()
                    self._z_prev = z_t.float()
                    self._r_prev = r_new
            else:
                q_t, r_new = self.memory.step(z_t.float(), self._z0, self._z_prev, self._r_prev)
                self._z_prev = z_t.float()
                self._r_prev = r_new
        else:
            q_t = z_t.float()

        B = z_t.shape[0]
        e = instr_dict["e"].unsqueeze(0).expand(B, -1) if instr_dict["e"].ndim == 1 else instr_dict["e"]
        en = instr_dict["e_neut"].unsqueeze(0).expand(B, -1) if instr_dict["e_neut"].ndim == 1 else instr_dict["e_neut"]
        ev = instr_dict["e_verb"].unsqueeze(0).expand(B, -1) if instr_dict["e_verb"].ndim == 1 else instr_dict["e_verb"]
        ce = instr_dict["c_e"].unsqueeze(0).expand(B, -1, -1) if instr_dict["c_e"].ndim == 2 else instr_dict["c_e"]
        cen = instr_dict["c_en"].unsqueeze(0).expand(B, -1, -1) if instr_dict["c_en"].ndim == 2 else instr_dict["c_en"]
        cev = instr_dict["c_ev"].unsqueeze(0).expand(B, -1, -1) if instr_dict["c_ev"].ndim == 2 else instr_dict["c_ev"]
        cm = instr_dict["c_mask"].unsqueeze(0).expand(B, -1) if instr_dict["c_mask"].ndim == 1 else instr_dict["c_mask"]

        m_t, _, diag = self.tangent_head(q_t, e, en, ev, ce, cen, cev, cm, detach_state=True)
        prev_emb = self.action_encoder(prev_action[:, None, :].float())[:, 0]
        if self.odd_actor is not None:
            act_flat = self.odd_actor.action_mean(q_t, m_t, prev_emb)
        else:
            assert self.intent_actor is not None
            act_flat = self.intent_actor.action_mean(q_t, m_t, prev_emb)
        act_chunk = act_flat.view(-1, 5, 7).clamp(-1.0, 1.0)
        return act_chunk, z_t, m_t, diag


# --------------------------------------------------------------------------------------
# Training Loop
# --------------------------------------------------------------------------------------

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_lr(step: int, total_steps: int, base_lr: float) -> float:
    warmup = max(40, int(0.03 * total_steps))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    prog = float(step - warmup) / float(max(1, total_steps - warmup))
    return base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))


def train_arm(
    arm: str,
    corpus: dict[str, Any],
    out_dir: Path,
    steps: int = 2200,
    batch_size: int = 128,
    lr: float = 6e-4,
    seed: int = 11,
    device_str: str = "cuda",
) -> tuple[LiberoV2Model, dict[str, Any]]:
    from cka_losses import OfficialSADLRegularizer, tangent_hybrid_loss
    seed_everything(seed)
    device = torch.device(device_str)
    spec = ARM_SPECS[arm]

    win_frames = 9 if spec["rollout"] != "none" else 6
    need_burn = bool(spec["gru"])
    # Slightly reduce batch size if 9-frame + burnin to stay comfortably fast & VRAM-safe
    eff_bs = batch_size if not (win_frames == 9 and need_burn) else min(batch_size, 96)

    train_ds = LiberoV2Dataset(
        episodes=corpus["train_episodes"],
        instr_bundle=corpus["instr_bundle"],
        window_frames=win_frames,
        burnin_max=8,
        need_burnin=need_burn,
        balanced_q=bool(spec["balanced"]),
        samples_per_epoch=steps * eff_bs,
        is_val=False,
    )
    train_loader = DataLoader(train_ds, batch_size=eff_bs, shuffle=False, num_workers=4, pin_memory=True, drop_last=True)

    model = LiberoV2Model(
        arm=arm,
        w_lex_orig=corpus["w_lex_orig"],
        u_act_orig=corpus["u_act_orig"],
        lex_contrast=corpus["lex_contrast"],
        pretrained_backbone=True,
    ).to(device)

    sadl_reg = OfficialSADLRegularizer(sigreg_weight=0.08, sadl_weight=0.08).to(device)
    rollout_sadl_reg = OfficialSADLRegularizer(sigreg_weight=0.08, sadl_weight=0.08).to(device) if spec["rollout"] != "none" else None

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    history = []
    t0 = time.time()
    model.train()
    it = iter(train_loader)

    for step in range(steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)

        cur_lr = cosine_lr(step, steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        av = batch["agentview"].to(device, non_blocking=True)
        wr = batch["wrist"].to(device, non_blocking=True)
        pr = batch["proprio"].to(device, non_blocking=True)
        av0 = batch["ep0_agentview"].to(device, non_blocking=True)
        wr0 = batch["ep0_wrist"].to(device, non_blocking=True)
        pr0 = batch["ep0_proprio"].to(device, non_blocking=True)
        gav = batch["goal_agentview"].to(device, non_blocking=True)
        gwr = batch["goal_wrist"].to(device, non_blocking=True)
        gpr = batch["goal_proprio"].to(device, non_blocking=True)
        act = batch["action"].to(device, non_blocking=True)
        prev_act = batch["prev_action"].to(device, non_blocking=True)
        rev_act = batch["rev_action"].to(device, non_blocking=True)
        ev_lbl = batch["event_label"].to(device, non_blocking=True)
        t0_zero = batch["t0_is_zero"].to(device, non_blocking=True)

        e = batch["e"].to(device, non_blocking=True)
        en = batch["e_neut"].to(device, non_blocking=True)
        ev = batch["e_verb"].to(device, non_blocking=True)
        ce = batch["c_e"].to(device, non_blocking=True)
        cen = batch["c_en"].to(device, non_blocking=True)
        cev = batch["c_ev"].to(device, non_blocking=True)
        cm = batch["c_mask"].to(device, non_blocking=True)

        burn_av = batch["burn_av"].to(device, non_blocking=True) if need_burn else None
        burn_wr = batch["burn_wr"].to(device, non_blocking=True) if need_burn else None
        burn_pr = batch["burn_pr"].to(device, non_blocking=True) if need_burn else None
        burn_len = batch["burn_len"].to(device, non_blocking=True) if need_burn else None

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            h_seq, z_seq = model.encode_sequence(av, wr, pr)
            _, z_goal = model.encode_single(gav, gwr, gpr)
            if spec["anchor"] or spec["gru"]:
                with torch.no_grad():
                    _, z_ep0 = model.encode_single(av0, wr0, pr0)
            else:
                z_ep0 = z_seq[:, 0].detach()

            q_seq = model.compute_memory_sequence(z_seq, z_ep0, t0_zero, burn_av, burn_wr, burn_pr, burn_len)

            z_pred_tf = model.forward_predict_tf(z_seq, act)
            loss_fwd = (z_pred_tf.float() - z_seq[:, 1:].float()).square().mean()

            reg_dict = sadl_reg(h_seq, z_seq)
            loss_reg = reg_dict["loss"]

            B, T, D = z_seq.shape
            tm1 = T - 1
            z_curr = z_seq[:, :-1].reshape(B * tm1, D)
            z_next = z_seq[:, 1:].reshape(B * tm1, D)
            q_curr = q_seq[:, :-1].reshape(B * tm1, D)
            q_next = q_seq[:, 1:].reshape(B * tm1, D)
            a_curr = act[:, :-1].reshape(B * tm1, -1)
            a_prev = prev_act[:, :-1].reshape(B * tm1, -1)
            a_rev = rev_act[:, :-1].reshape(B * tm1, -1)

            m_local = z_next - z_curr
            m_goal = (z_goal.detach()[:, None, :].expand(B, tm1, D).reshape(B * tm1, D) - z_curr) / 5.0
            m_rev = z_curr.detach() - z_next.detach()

            pdrop = float(spec["prev_drop"])
            nll_local, mae_local, _ = model.action_nll(q_curr, m_local, a_prev, a_curr, prev_drop_prob=pdrop)
            nll_goal, _, _ = model.action_nll(q_curr, m_goal, a_prev, a_curr, prev_drop_prob=pdrop)
            # Note: for odd_actor O, exact odd reversal is structural; still train bidirectional physics on pose
            nll_rev, _, _ = model.action_nll(q_next.detach(), m_rev, a_curr, a_rev, prev_drop_prob=pdrop)

            # Tangent-Bundle Morphism grounding
            e_r = e[:, None, :].expand(B, tm1, -1).reshape(B * tm1, -1)
            en_r = en[:, None, :].expand(B, tm1, -1).reshape(B * tm1, -1)
            ev_r = ev[:, None, :].expand(B, tm1, -1).reshape(B * tm1, -1)
            ce_r = ce[:, None, :, :].expand(B, tm1, -1, -1).reshape(B * tm1, MAX_CLAUSES, -1)
            cen_r = cen[:, None, :, :].expand(B, tm1, -1, -1).reshape(B * tm1, MAX_CLAUSES, -1)
            cev_r = cev[:, None, :, :].expand(B, tm1, -1, -1).reshape(B * tm1, MAX_CLAUSES, -1)
            cm_r = cm[:, None, :].expand(B, tm1, -1).reshape(B * tm1, MAX_CLAUSES)

            # Allow gradients into q_curr for memory/anchor/clause arms while keeping encoder z detached!
            detach_q = not (spec["anchor"] or spec["gru"] or spec["clause"] != "none")
            m_hat, v_sem, _ = model.tangent_head(q_curr, e_r, en_r, ev_r, ce_r, cen_r, cev_r, cm_r, detach_state=detach_q)

            t_dict = tangent_hybrid_loss(
                pred_m=m_hat, target_dz=m_local.detach(), sem_fiber=v_sem,
                w_cos=1.0, w_l1=2.0, w_norm=1.0, w_cka=0.6, w_pair=0.5,
            )
            nll_tan, mae_tan, _ = model.action_nll(q_curr.detach() if detach_q else q_curr, m_hat, a_prev, a_curr, prev_drop_prob=pdrop)

            loss = (
                loss_fwd + loss_reg
                + 1.0 * nll_local + 0.6 * nll_goal + 0.4 * nll_rev
                + 1.0 * t_dict["loss"] + 1.0 * nll_tan
            )

            # H1c: Rollout-SADL (R) or Teacher-Forced Multi-Horizon (F) + Cumulative Tangent + Event Head
            loss_mh_val = 0.0
            if spec["rollout"] != "none":
                assert rollout_sadl_reg is not None and model.event_head is not None
                if spec["rollout"] == "ar":
                    z_roll = model.forward_rollout_ar(z_seq, act)  # [B, 6, D] predicting t=3..8
                else:
                    z_roll = z_pred_tf[:, 2:]                      # [B, 6, D] teacher-forced t=3..8
                z_tgt_fut = z_seq[:, 3:].float()
                loss_roll_mse = (z_roll.float() - z_tgt_fut).square().mean()
                rs_out = rollout_sadl_reg(h_seq[:, 3:], z_roll)
                loss_mh = loss_roll_mse + rs_out["loss"]

                # Cumulative tangent consistency H={5, 15, 30} -> tau in {1, 3, 6} from anchor index 2
                m_seq = m_hat.view(B, tm1, D).float()
                loss_ctan = torch.zeros((), device=device)
                for tau, w_tau in ((1, 0.50), (3, 0.30), (6, 0.20)):
                    d_tgt = (z_seq[:, 2 + tau].float() - z_seq[:, 2].float()).detach()
                    d_hat = m_seq[:, 2 : 2 + tau].sum(dim=1)
                    valid = d_tgt.norm(dim=-1) > 1e-4
                    cos_t = (1.0 - F.cosine_similarity(d_hat[valid], d_tgt[valid], dim=-1)).mean() if valid.any() else 0.0
                    hub_t = F.smooth_l1_loss(d_hat, d_tgt, beta=0.05)
                    loss_ctan = loss_ctan + w_tau * (cos_t + 0.25 * hub_t)

                # Training-only auxiliary event head
                ev_logits = model.event_head(q_seq[:, :-1].float()).squeeze(-1)
                loss_ev = F.binary_cross_entropy_with_logits(ev_logits, ev_lbl[:, :-1])

                loss = loss + 0.25 * loss_mh + 0.10 * loss_ctan + 0.05 * loss_ev
                loss_mh_val = float(loss_mh.detach().item())

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 0 or (step + 1) % 200 == 0 or step == steps - 1:
            el = time.time() - t0
            rec = {
                "step": step + 1, "loss": float(loss.detach().item()),
                "fwd": float(loss_fwd.detach().item()), "mh": loss_mh_val,
                "mae_tan": float(mae_tan.item()), "cos": float(t_dict["cos"].item()),
                "cka": float(t_dict["cka"].item()), "elapsed_s": round(el, 1),
            }
            history.append(rec)
            print(
                f"[{arm} s={seed}] step {step+1:4d}/{steps} | loss={rec['loss']:.4f} "
                f"fwd={rec['fwd']:.4f} mh={rec['mh']:.4f} mae={rec['mae_tan']:.4f} "
                f"cos={rec['cos']:.3f} cka={rec['cka']:.3f} ({el:.1f}s)",
                flush=True,
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "ckpt.pt"
    torch.save({
        "arm": arm,
        "seed": seed,
        "spec": spec,
        "model_state": model.state_dict(),
        "proprio_mean": corpus["proprio_mean"],
        "proprio_std": corpus["proprio_std"],
        "w_lex_orig": corpus["w_lex_orig"],
        "u_act_orig": corpus["u_act_orig"],
        "lex_contrast": corpus["lex_contrast"],
        "history": history,
        "train_time_sec": round(time.time() - t0, 1),
    }, ckpt_path)
    return model, {"checkpoint": str(ckpt_path), "train_time_sec": round(time.time() - t0, 1), "history": history}


# --------------------------------------------------------------------------------------
# Offline Evaluation (Retrieval, Effective Rank, 6-Axis Reversal + Diagnostic Chain, Unseen Adverbs)
# --------------------------------------------------------------------------------------

@torch.no_grad()
def evaluate_offline_v2(
    model: LiberoV2Model,
    corpus: dict[str, Any],
    siglip: SafeSigLIPEmbedder,
    device: torch.device,
) -> dict[str, Any]:
    from cka_losses import effective_rank, linear_cka
    from dataset import SUITES
    from eval_offline import COUNTERFACTUAL_SPECS, UNSEEN_ADVERB_PAIRS

    model.eval()
    # Collect all eval instruction strings to bundle once
    extra_texts = []
    for sp in COUNTERFACTUAL_SPECS:
        extra_texts.extend([sp["pos_prompt"], sp["neg_prompt"]])
    for ep in corpus["val_episodes"]:
        extra_texts.append(ep.instruction)
        for fa, sa in UNSEEN_ADVERB_PAIRS:
            extra_texts.extend([fa + ep.instruction, sa + ep.instruction])
    for item in corpus["task_catalog"]:
        extra_texts.append(item["instruction"])
    ebundle = encode_instruction_bundle(extra_texts, siglip)

    def _to_dev(ins: str) -> dict[str, torch.Tensor]:
        return {k: v.to(device) for k, v in ebundle[ins].items()}

    # 1. Alignment, Rank & Retrieval
    suite_tasks: dict[str, list[dict[str, Any]]] = {s: [] for s in SUITES}
    for item in corpus["task_catalog"]:
        suite_tasks[item["suite"]].append(item)

    cos_list, r1_hits, r1_goal_hits = [], [], []
    m_all, dz_all, h_all, z_all = [], [], [], []

    for ep in corpus["val_episodes"]:
        L = len(ep.actions)
        t_idxs = np.linspace(5, max(6, L - 12), num=6, dtype=int)
        t_next = np.clip(t_idxs + 5, 0, L - 1)
        av0 = torch.from_numpy(ep.agentview[t_idxs]).to(device)
        wr0 = torch.from_numpy(ep.wrist[t_idxs]).to(device)
        pr0 = torch.from_numpy(ep.proprio[t_idxs]).to(device)
        av1 = torch.from_numpy(ep.agentview[t_next]).to(device)
        wr1 = torch.from_numpy(ep.wrist[t_next]).to(device)
        pr1 = torch.from_numpy(ep.proprio[t_next]).to(device)

        h0, z0 = model.encode_single(av0, wr0, pr0)
        _, z1 = model.encode_single(av1, wr1, pr1)
        dz = (z1 - z0).float()

        # Use episode-start anchor for q0
        if model.memory is not None:
            _, z_ep0 = model.encode_single(
                torch.from_numpy(ep.agentview[0:1]).to(device),
                torch.from_numpy(ep.wrist[0:1]).to(device),
                torch.from_numpy(ep.proprio[0:1]).to(device),
            )
            q0, _ = model.memory.step(z0.float(), z_ep0.float().expand_as(z0), z0.float(), None)
        else:
            q0 = z0.float()

        td = _to_dev(ep.instruction)
        N = len(t_idxs)
        m_pred, _, _ = model.tangent_head(
            q0, td["e"].unsqueeze(0).expand(N, -1), td["e_neut"].unsqueeze(0).expand(N, -1),
            td["e_verb"].unsqueeze(0).expand(N, -1), td["c_e"].unsqueeze(0).expand(N, -1, -1),
            td["c_en"].unsqueeze(0).expand(N, -1, -1), td["c_ev"].unsqueeze(0).expand(N, -1, -1),
            td["c_mask"].unsqueeze(0).expand(N, -1), detach_state=True,
        )
        valid = dz.norm(dim=-1) > 1e-4
        if valid.any():
            cos_list.extend(F.cosine_similarity(m_pred[valid].float(), dz[valid].float(), dim=-1).cpu().tolist())
        m_all.append(m_pred.float().cpu()); dz_all.append(dz.float().cpu())
        h_all.append(h0.float().cpu()); z_all.append(z0.float().cpu())

        scores = []
        for cand in suite_tasks[ep.suite]:
            cd = _to_dev(cand["instruction"])
            mk, _, _ = model.tangent_head(
                q0, cd["e"].unsqueeze(0).expand(N, -1), cd["e_neut"].unsqueeze(0).expand(N, -1),
                cd["e_verb"].unsqueeze(0).expand(N, -1), cd["c_e"].unsqueeze(0).expand(N, -1, -1),
                cd["c_en"].unsqueeze(0).expand(N, -1, -1), cd["c_ev"].unsqueeze(0).expand(N, -1, -1),
                cd["c_mask"].unsqueeze(0).expand(N, -1), detach_state=True,
            )
            scores.append(F.cosine_similarity(mk.float(), dz, dim=-1).mean().item())
        hit = float(int(np.argmax(scores)) == ep.task_id)
        r1_hits.append(hit)
        if ep.suite == "libero_goal":
            r1_goal_hits.append(hit)

    align_res = {
        "val_tangent_cos": float(np.mean(cos_list)),
        "val_tangent_cka": float(linear_cka(torch.cat(m_all), torch.cat(dz_all)).item()),
        "retrieval_r1_all_suites": float(np.mean(r1_hits)),
        "retrieval_r1_libero_goal": float(np.mean(r1_goal_hits)),
        "encoder_eff_rank": effective_rank(torch.cat(h_all)),
        "projector_eff_rank": effective_rank(torch.cat(z_all)),
    }

    # 2. Counterfactual T-0 Motor Reversal + Wall-2 Diagnostic Chain (all 6 axes)
    all_eps = corpus["val_episodes"] + corpus["train_episodes"][:120]
    cats = {}
    all_mrev, all_lrev = [], []
    for spec in COUNTERFACTUAL_SPECS:
        dp = _to_dev(spec["pos_prompt"])
        dn = _to_dev(spec["neg_prompt"])
        cands = []
        for ep in all_eps:
            if spec["key"] == "left_right":
                if ep.suite != "libero_goal":
                    continue
            else:
                if spec["task_substr"] not in ep.instruction:
                    continue
            L = len(ep.actions)
            for t in range(3, L - 6, 3):
                ac = ep.actions[t : t + 5]
                mv = ac[:, :3].mean(axis=0)
                if float(np.linalg.norm(mv)) < 0.12:
                    continue
                mf = spec["motion_filter"]
                if mf == "lift" and mv[2] < 0.12: continue
                if mf == "insert" and mv[2] > -0.08: continue
                if mf == "lateral" and abs(mv[1]) < 0.12: continue
                pc = ep.actions[t - 5 : t] if t >= 5 else np.zeros((5, 7), dtype=np.float32)
                cands.append((ep, t, ac.reshape(-1), pc.reshape(-1)))
        if len(cands) > 30:
            idxs = np.linspace(0, len(cands) - 1, num=30, dtype=int)
            cands = [cands[i] for i in idxs]

        mh, lh, acos, fcos, lcos_sim = [], [], [], [], []
        for ep, t, gt_act, prev_act in cands:
            av = torch.from_numpy(ep.agentview[t : t + 1]).to(device)
            wr = torch.from_numpy(ep.wrist[t : t + 1]).to(device)
            pr = torch.from_numpy(ep.proprio[t : t + 1]).to(device)
            pa = torch.from_numpy(prev_act[None, :]).to(device)
            ap, _, mp, diag_p = model.act_direct(av, wr, pr, pa, dp, update_memory=False)
            an, _, mn, diag_n = model.act_direct(av, wr, pr, pa, dn, update_memory=False)

            vp = ap[0, :, :6].reshape(-1).float()
            vn = an[0, :, :6].reshape(-1).float()
            vgt = torch.from_numpy(gt_act.reshape(5, 7)[:, :6].reshape(-1)).to(device).float()
            vref = vp if spec["key"] == "left_right" else vgt

            lat_c = F.cosine_similarity(mp.float(), mn.float(), dim=-1).item()
            act_c = F.cosine_similarity(vp[None], vn[None], dim=-1).item()
            fib_c = F.cosine_similarity(diag_p["v_dir"].reshape(1, -1), diag_n["v_dir"].reshape(1, -1), dim=-1).item()
            loc_c = F.cosine_similarity(diag_p["e_locus"].reshape(1, -1), diag_n["e_locus"].reshape(1, -1), dim=-1).item()

            mh.append(float((torch.dot(vn, vref).item() < 0.0) and (act_c < 0.0)))
            lh.append(float(lat_c < 0.0))
            acos.append(act_c); fcos.append(fib_c); lcos_sim.append(loc_c)

        cats[spec["key"]] = {
            "n": len(mh),
            "motor_reversal_rate": float(np.mean(mh)) if mh else 0.0,
            "latent_reversal_rate": float(np.mean(lh)) if lh else 0.0,
            "mean_pos_neg_action_cos": float(np.mean(acos)) if acos else 0.0,
            "mean_fiber_cos": float(np.mean(fcos)) if fcos else 0.0,
            "mean_locus_cos": float(np.mean(lcos_sim)) if lcos_sim else 0.0,
        }
        all_mrev.extend(mh); all_lrev.extend(lh)

    rev_res = {
        "overall_motor_reversal_rate": float(np.mean(all_mrev)) if all_mrev else 0.0,
        "overall_latent_reversal_rate": float(np.mean(all_lrev)) if all_lrev else 0.0,
        "categories": cats,
    }

    # 3. Unseen Adverb Scaling (160 trials across 40 tasks)
    by_task: dict[int, EpisodeRec] = {}
    for ep in corpus["val_episodes"]:
        by_task.setdefault(ep.global_task_id, ep)
    hits, spd_r, tan_r, dir_cos_list = [], [], [], []
    for tid in sorted(by_task.keys()):
        ep = by_task[tid]
        t = min(15, max(2, len(ep.actions) // 4))
        av = torch.from_numpy(ep.agentview[t : t + 1]).to(device)
        wr = torch.from_numpy(ep.wrist[t : t + 1]).to(device)
        pr = torch.from_numpy(ep.proprio[t : t + 1]).to(device)
        pa = torch.from_numpy(ep.actions[t - 5 : t].reshape(1, -1) if t >= 5 else np.zeros((1, 35), dtype=np.float32)).to(device)
        ab, _, _, _ = model.act_direct(av, wr, pr, pa, _to_dev(ep.instruction), update_memory=False)
        vb = ab[0, :, :6].reshape(-1).float()
        for fa, sa in UNSEEN_ADVERB_PAIRS:
            af, _, mf, _ = model.act_direct(av, wr, pr, pa, _to_dev(fa + ep.instruction), update_memory=False)
            as_, _, ms, _ = model.act_direct(av, wr, pr, pa, _to_dev(sa + ep.instruction), update_memory=False)
            vf, vs = af[0, :, :6].reshape(-1).float(), as_[0, :, :6].reshape(-1).float()
            cf = F.cosine_similarity(vf[None], vb[None]).item()
            cs = F.cosine_similarity(vs[None], vb[None]).item()
            dir_ok = (cf > 0.70) and (cs > 0.70)
            hits.append(float(dir_ok and (vf.norm().item() > 1.03 * vs.norm().item())))
            spd_r.append(vf.norm().item() / max(vs.norm().item(), 1e-5))
            tan_r.append(mf.float().norm().item() / max(ms.float().norm().item(), 1e-5))
            dir_cos_list.append(0.5 * (cf + cs))

    adv_res = {
        "unseen_adverb_scaling_accuracy": float(np.mean(hits)),
        "mean_fast_to_slow_motor_speed_ratio": float(np.mean(spd_r)),
        "mean_fast_to_slow_tangent_norm_ratio": float(np.mean(tan_r)),
        "mean_direction_preservation_cos": float(np.mean(dir_cos_list)),
        "num_trials": len(hits),
    }
    return {"alignment": align_res, "counterfactual_reversal": rev_res, "unseen_adverb_scaling": adv_res}


# --------------------------------------------------------------------------------------
# Live 3D LIBERO MuJoCo Closed-Loop Evaluation (40 Tasks) + Latency Gate
# --------------------------------------------------------------------------------------

@torch.no_grad()
def evaluate_mujoco_v2(
    model: LiberoV2Model,
    proprio_mean: np.ndarray,
    proprio_std: np.ndarray,
    siglip: SafeSigLIPEmbedder,
    repo_root: str,
    episodes_per_task: int,
    device: torch.device,
    suites: list[str] | None = None,
) -> dict[str, Any]:
    import glob
    from libero.libero import benchmark
    from eval_mujoco import make_task_env, match_hdf5_for_task, reset_env_done
    from dataset import SUITES, extract_proprio_from_env_obs

    model.eval()
    suites_to_run = suites or SUITES
    by_suite = {s: sorted(glob.glob(os.path.join(repo_root, "data", "libero", s, "*.hdf5"))) for s in SUITES}

    # Pre-encode all task instructions once
    all_langs = []
    for s in suites_to_run:
        b = benchmark.get_benchmark_dict()[s]()
        for tid in range(b.get_num_tasks()):
            all_langs.append(b.get_task(tid).language.strip())
    ebundle = encode_instruction_bundle(all_langs, siglip)

    results: dict[str, Any] = {"suites": {}, "per_task": []}
    all_lats: list[float] = []

    for suite in suites_to_run:
        b = benchmark.get_benchmark_dict()[suite]()
        max_steps = 320 if suite == "libero_10" else 230
        suite_hits, suite_lats = [], []

        for tid in range(b.get_num_tasks()):
            task = b.get_task(tid)
            hdf = match_hdf5_for_task(task, by_suite[suite])
            env = make_task_env(task, resolution=128)
            instr_dev = {k: v.to(device) for k, v in ebundle[task.language.strip()].items()}

            init_states = []
            with h5py.File(hdf, "r") as hf:
                dkeys = sorted(list(hf["data"].keys()), key=lambda k: int(k.split("_")[-1]))
                for dk in dkeys[20 : 20 + episodes_per_task]:
                    init_states.append(hf["data"][dk]["states"][0])

            thits = []
            for st0 in init_states:
                env.reset()
                reset_env_done(env)
                obs = env.set_init_state(st0)
                reset_env_done(env)
                for _ in range(3):
                    obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))

                model.reset_memory()
                prev_chunk = np.zeros((1, 35), dtype=np.float32)
                exec_buf: list[np.ndarray] = []
                succeeded = False
                cur_plan = np.zeros((5, 7), dtype=np.float32)

                for step in range(max_steps):
                    if step % 5 == 0:
                        av = np.transpose(obs["agentview_image"], (2, 0, 1))[None]
                        wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None]
                        pr_n = ((extract_proprio_from_env_obs(obs) - proprio_mean) / proprio_std)[None]
                        if exec_buf:
                            rec = np.stack(exec_buf[-5:], axis=0)
                            pc = np.zeros((5, 7), dtype=np.float32)
                            pc[-len(rec):] = rec
                            prev_chunk = pc.reshape(1, 35)
                        t0 = time.perf_counter()
                        act_c, _, _, _ = model.act_direct(
                            torch.from_numpy(av).to(device),
                            torch.from_numpy(wr).to(device),
                            torch.from_numpy(pr_n).to(device),
                            torch.from_numpy(prev_chunk).to(device),
                            instr_dev,
                            update_memory=True,
                        )
                        torch.cuda.synchronize(device)
                        lat = (time.perf_counter() - t0) * 1000.0
                        suite_lats.append(lat); all_lats.append(lat)
                        cur_plan = act_c[0].cpu().numpy()

                    act = cur_plan[step % 5].astype(np.float64)
                    exec_buf.append(act.astype(np.float32))
                    reset_env_done(env)
                    obs, _, _, _ = env.step(act)
                    if env.check_success():
                        succeeded = True
                        break
                thits.append(float(succeeded))

            env.close()
            sr = float(np.mean(thits))
            suite_hits.extend(thits)
            results["per_task"].append({"suite": suite, "task_id": tid, "language": task.language, "sr": sr})
            print(f"[{model.arm} | {suite} {tid}/9] SR={sr*100:.0f}% ({task.language})", flush=True)

        results["suites"][suite] = {
            "sr": float(np.mean(suite_hits)),
            "n_episodes": len(suite_hits),
            "p50_latency_ms": float(np.percentile(suite_lats, 50)) if suite_lats else 0.0,
            "p95_latency_ms": float(np.percentile(suite_lats, 95)) if suite_lats else 0.0,
        }
        print(f"=== [{model.arm}] {suite}: {results['suites'][suite]['sr']*100:.1f}% ===", flush=True)

    results["overall_macro_sr"] = float(np.mean([results["suites"][s]["sr"] for s in suites_to_run]))
    if all_lats:
        results["latency_ms"] = {
            "p50": float(np.percentile(all_lats, 50)),
            "p95": float(np.percentile(all_lats, 95)),
            "p99": float(np.percentile(all_lats, 99)),
            "max": float(np.max(all_lats)),
        }
    return results


def sync_to_gcs(local_dir: Path, gcs_dest: str | None) -> None:
    if not gcs_dest:
        return
    subprocess.run(["gcloud", "storage", "rsync", "-r", str(local_dir), gcs_dest], check=False)


# --------------------------------------------------------------------------------------
# CLI Entrypoint
# --------------------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", type=str, required=True, choices=sorted(ARM_SPECS.keys()))
    ap.add_argument("--repo-root", type=str, default="/tmp/osj/repo")
    ap.add_argument("--steps", type=int, default=2200)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--eval-episodes", type=int, default=3)
    ap.add_argument("--suites", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--gcs-sync", type=str, default="")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--ckpt", type=str, default="")
    ap.add_argument("--skip-mujoco", action="store_true")
    args = ap.parse_args()

    _setup_repo_imports(args.repo_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[osj_libero_v2] arm={args.arm} seed={args.seed} steps={args.steps} eval_eps={args.eval_episodes}", flush=True)
    siglip = SafeSigLIPEmbedder(device=str(device))

    if args.eval_only:
        payload = torch.load(args.ckpt, map_location=device, weights_only=False)
        model = LiberoV2Model(
            arm=payload["arm"],
            w_lex_orig=payload["w_lex_orig"],
            u_act_orig=payload["u_act_orig"],
            lex_contrast=payload["lex_contrast"],
            pretrained_backbone=False,
        ).to(device)
        model.load_state_dict(payload["model_state"])
        p_mean, p_std = payload["proprio_mean"], payload["proprio_std"]
        corpus = load_corpus_v2(siglip, args.repo_root)
        train_meta = {"eval_only": True, "ckpt": args.ckpt}
    else:
        t_load = time.time()
        corpus = load_corpus_v2(siglip, args.repo_root)
        print(f"[osj_libero_v2] Loaded 40-task corpus in {time.time() - t_load:.1f}s", flush=True)
        # Move SigLIP off GPU during training to save VRAM
        siglip.model.to("cpu")
        torch.cuda.empty_cache()
        model, train_meta = train_arm(
            arm=args.arm, corpus=corpus, out_dir=out_dir,
            steps=args.steps, batch_size=args.batch_size, lr=args.lr, seed=args.seed, device_str=str(device),
        )
        p_mean, p_std = corpus["proprio_mean"], corpus["proprio_std"]
        sync_to_gcs(out_dir, args.gcs_sync or None)
        siglip.model.to(device)

    offline_res = evaluate_offline_v2(model, corpus, siglip, device)
    with open(out_dir / "offline_eval.json", "w") as f:
        json.dump(offline_res, f, indent=2)
    print(f"[{args.arm}] OFFLINE: {json.dumps(offline_res, indent=2)}", flush=True)
    sync_to_gcs(out_dir, args.gcs_sync or None)

    mujoco_res = None
    if not args.skip_mujoco and args.eval_episodes > 0:
        suites = [s.strip() for s in args.suites.split(",") if s.strip()] or None
        mujoco_res = evaluate_mujoco_v2(
            model, p_mean, p_std, siglip, args.repo_root,
            episodes_per_task=args.eval_episodes, device=device, suites=suites,
        )
        with open(out_dir / "mujoco_eval.json", "w") as f:
            json.dump(mujoco_res, f, indent=2)

    summary = {
        "arm": args.arm,
        "seed": args.seed,
        "spec": ARM_SPECS[args.arm],
        "train": train_meta,
        "offline": offline_res,
        "mujoco": mujoco_res,
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    (out_dir / "DONE").write_text(f"done {args.arm} seed={args.seed} at {time.time()}\n")
    sync_to_gcs(out_dir, args.gcs_sync or None)
    print(f"[{args.arm}] ALL DONE! macro_sr={mujoco_res['overall_macro_sr']*100:.1f}%" if mujoco_res else f"[{args.arm}] OFFLINE DONE!", flush=True)


if __name__ == "__main__":
    main()
