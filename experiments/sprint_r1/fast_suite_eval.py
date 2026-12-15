#!/usr/bin/env python3
"""Zero-corpus-load single-suite LIBERO MuJoCo evaluator (1.5 GB RAM, 3s startup)."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
os.makedirs("./.tmp_mujoco", exist_ok=True)
os.environ.setdefault("TMPDIR", "./.tmp_mujoco")
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("LIBERO_CONFIG_PATH", "./.libero_cfg")

import torch
sys.path.insert(0, "/tmp/osj")
import osj_libero_v2 as lv2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--gcs-dest", required=True)
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--repo-root", default="/tmp/osj/repo")
    ap.add_argument("--is-baseline", action="store_true")
    args = ap.parse_args()

    lv2._setup_repo_imports(args.repo_root)
    device = torch.device("cuda")
    siglip = lv2.SafeSigLIPEmbedder(device="cuda")
    payload = torch.load(args.ckpt, map_location=device, weights_only=False)

    if args.is_baseline:
        # Wrap upstream UnifiedPlatonicJEPA to match LiberoV2Model.act_direct interface
        from models import UnifiedPlatonicJEPA
        base = UnifiedPlatonicJEPA(
            proprio_dim=12, embed_dim=256, chunk_steps=5, single_act_dim=7,
            history_size=3, siglip_dim=768, fiber_rank=16,
            w_lex=payload["w_lex"], u_act=payload["u_act"], pretrained_backbone=False,
        ).to(device)
        base.load_state_dict(payload["model_state"])
        base.eval()

        class _Wrap:
            arm = "BASE_PLATONIC"
            def eval(self): base.eval()
            def reset_memory(self): pass
            @torch.inference_mode()
            def act_direct(self, av, wr, pr, pa, instr_dict, update_memory=True):
                e = instr_dict["e"].unsqueeze(0) if instr_dict["e"].ndim == 1 else instr_dict["e"]
                ac, zt, mt = base.act_direct(av, wr, pr, pa, mode="platonic_intact", e_siglip=e)
                return ac, zt, mt, {}
        model = _Wrap()
    else:
        model = lv2.LiberoV2Model(
            arm=payload["arm"],
            w_lex_orig=payload["w_lex_orig"],
            u_act_orig=payload["u_act_orig"],
            lex_contrast=payload["lex_contrast"],
            pretrained_backbone=False,
        ).to(device)
        model.load_state_dict(payload["model_state"])
        model.eval()

    t0 = time.time()
    res = lv2.evaluate_mujoco_v2(
        model, payload["proprio_mean"], payload["proprio_std"],
        siglip, args.repo_root, episodes_per_task=args.episodes,
        device=device, suites=[args.suite],
    )
    res["elapsed_sec"] = round(time.time() - t0, 1)
    res["arm"] = "BASE_PLATONIC" if args.is_baseline else payload["arm"]
    res["suite"] = args.suite
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(res, f, indent=2)
    subprocess.run(["gcloud", "storage", "cp", args.out_json, args.gcs_dest], check=True)
    print(f"[FAST_EVAL {res['arm']} {args.suite}] SR={res['suites'][args.suite]['sr']*100:.1f}% ({res['elapsed_sec']}s) -> {args.gcs_dest}", flush=True)

if __name__ == "__main__":
    main()
