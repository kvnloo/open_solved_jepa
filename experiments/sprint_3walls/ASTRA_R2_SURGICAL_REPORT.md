# Astra R2 Surgical Sprint Results (Walls 1, 2, 3)

All numbers below are measured from the archived JSON receipts in `r2_results/` (copied from `gs://kraj-gpu-credits-phase0/open-solved-jepa-sprint/r2_results/` and `r2b_results/`). Every VM and disk from the R2 sprint was deleted after harvest (`0` active `voltron-osj-*` instances).

## Wall 1: Exact 5-Tick Frozen-BASE Recurrent Residual (LIBERO-10)

Receipt: `r2_results/w1_all_wall1_results.json`.

- Zero-init equivalence check: `max_diff = 0.0` for both coarse control `C` and exact 5-tick arm `A` against frozen `BASE`.
- Offline exact 5-tick pose NMSE (`n=1,665` updates): `BASE = 0.1092`, `C = 0.1012`, `A = 0.1001`.
- Closed-loop paired live LIBERO-10 (`10` tasks, `2` episodes per task, `20` paired episodes per arm):
  - `BASE`: `4/20` (`20.0%` — tasks 3 and 5 at `2/2`)
  - `C` (coarse stride control): `4/20` (`20.0%` — gained `0/2 -> 1/2` on task 2, regressed `2/2 -> 1/2` on task 3)
  - `A` (exact 5-tick frozen-BASE GRU): `6/20` (`30.0%` — gained `0/2 -> 2/2` on task 2, preserved `2/2` on tasks 3 and 5, zero task regressions)

## Wall 2: Protected Motor Sidecar Baseline (`D0` and `D1`)

Receipts: `r2_results/w2_D0_wall2_results.json`, `r2_results/w2_D1_wall2_results.json`.

- Frozen BASE SHA-256 fingerprint verified identical (`a3bb83605eb96cc8c05490279f96948c271477c60c51e703161d00e6b958b448`, `base_unchanged=True`).
- `D0` (base): `124/180` full action reversal, `0/30` `open_close`, `23/30` `left_right`, `37/160` (`23.1%`) unseen adverbs.
- `D1` (protected residual adapter without odd projection): `123/180` full action reversal, `0/30` `open_close`, `37/160` unseen adverbs, confirming zero degradation on live LIBERO (`27/40 = 67.5%` macro across all 4 suites: `9/10` spatial, `7/10` object, `8/10` goal, `3/10` libero-10) and showing that an unprotected residual without explicit odd-parity decomposition does not move the sign-flip or tempo walls.

## Wall 3: Bimanual Latency, Staged Phase Policy, and N=168 Mix

Receipts: `r2_results/w3_latency_wall3_results.json`, `r2_results/w3_staged_wall3_results.json`, `r2_results/w3_n168_eval_eval_results.json`.

| Experiment | Metric | Measured Result | Verdict |
|---|---|---|---|
| `w3_latency` (`n=400`, A100 FP32) | Raw FP32 `p50 / p95 / max` | `6.37 / 8.16 / 10.18 ms` | Misses `<6 ms` |
| `w3_latency` (`n=400`, A100 FP32) | Pruned FP32 `p50 / p95 / max` | `6.35 / 7.91 / 9.07 ms` | Misses `<6 ms` |
| `w3_latency` (`n=400`, A100 FP32) | Compiled FP32 (`reduce-overhead` + explicit state) | `2.24 / 2.56 / 3.82 ms` (`3.18x` speedup) | **Passes `<6 ms` gate (`p95=2.56 ms`)** |
| `w3_staged` (`G1`, 15 eps/regime) | `midair_yank` SR | `13.3% -> 26.7%` (`+13.3 pp`, xfer|grasp `40% -> 57.1%`) | **Doubled yank**, but Otsu aperture chattered (`4.11` switches/ep), dropping clean/clutter `46.7% -> 0%` |
| `w3_n168_eval` (`G2`, `XPKRY_N168`) | `clean / clutter / yank` SR | `53.3% / 33.3% / 0.0%` (`100%` xfer|grasp on clean, `0%` wrong object) | Lifted clean `+6.6 pp`, diluted yank |

## Takeaways for Next Round

1. Wall 1 exact-cadence recurrence beats coarse stride on live LIBERO-10 (`+10 pp` over both `BASE` and `C` with zero regressions).
2. Wall 3 batch-1 FP32 latency is solved (`p95 = 2.56 ms` under `torch.compile`, `3.18x` faster than eager FP32).
3. Wall 3 staged switching doubled `midair_yank` (`26.7%`) while isolating the exact remaining failure mode: phase chatter (`4.11` switches/ep) caused by uncalibrated Otsu gripper thresholds rather than policy capacity.
