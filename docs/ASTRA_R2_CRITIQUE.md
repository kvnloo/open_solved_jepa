@pc — R2: Preserve PLATONIC, isolate motor algebra, recover grasp, and test temporal alignment

Status: PLAN ONLY — not filed or executed, per the no-tools constraint.
Evidence: Supplied R1 GPU receipts, seed 11. Measurement timestamps were not supplied. All empirical numbers below refer to that snapshot; proposed thresholds and calculations are not new measurements.

VERDICT

R1 falsified the hypothesis that stacking individually promising representation-learning mechanisms produces a better generalist controller. It did not falsify temporal memory, motor factorization, or rollout prediction individually.

The strongest result is actually the separation of capabilities:

  BASE_PLATONIC: best general-purpose closed-loop controller.
  DS: best counterfactual motor controller.
  XPKR: best observed clutter handoff controller.
  XPKRY: best observed aggregate bimanual controller.
  B2: best observed clean bimanual controller.

R2 should preserve those capabilities and test narrowly scoped interventions. Do not train another FULL model yet.


1. WALL 1 — WHY EVERY LIBERO V2 ARM LOST

The relevant quantity is successful episodes, not retrieval accuracy.

  Arm       Successful / 120    Delta vs BASE
  BASE            65                  —
  DS              47                -18
  M               35                -30
  R               34                -31
  MC              24                -41
  FULL             7                -58

FULL is not a near miss. It destroyed 89% of BASE's successful episode count.

My ranking of the three leading mechanisms, by explanatory power and experimental priority:

1. Temporal distribution mismatch in M/MC/FULL

This is the clearest implementation-level defect.

Training:
  At most 8 recurrent updates.
  Approximately 10–30 simulator ticks between updates.

Inference:
  40–64 recurrent updates.
  Exactly 5 simulator ticks between updates.

The GRU experiences approximately 5–8 times as many recurrent transitions at deployment, with approximately 2–6 times finer temporal sampling.

That changes both the hidden-state distribution and the physical timescale represented by each transition. Previous-action dropout does not correct either problem.

The suite-level evidence for M:

  Spatial:      +2 successful episodes
  Object:      -15
  Goal:        -14
  LIBERO-10:    -3

This is consistent with temporal drift, but does not establish it. In particular, the Spatial improvement is only two episodes. Do not treat it as proof that memory works on short tasks.

Required diagnostic: replay identical recorded observation sequences through coarse-trained and cadence-matched recurrent heads. Measure prediction error, hidden-state norm, action magnitude, and deviation from the frozen BASE action at recurrent updates 1, 8, 16, 32, and 48.

A divergence that emerges after the training horizon would support the drift hypothesis.

2. Auxiliary objectives damaged control-relevant representation geometry

The R result is particularly informative:

  Retrieval R@1:       91.9% → 96.9%
  Projector rank:       34.0 → 10.7
  Closed-loop SR:      54.2% → 28.3%

On Goal specifically:

  BASE: 100% retrieval, 76.7% execution.
  R:    100% retrieval, 36.7% execution.

Identical perfect retrieval, twelve fewer successful episodes.

Retrieval can remain excellent when the representation distinguishes task identity but loses within-task information needed for contact, alignment, grasp timing, or recovery.

A nine-frame autoregressive objective could incentivize predictable, low-dimensional task structure over less predictable fine-grained control signals.

DS shows an even more extreme geometry change:

  Encoder rank:     61.1 → 24.2
  Projector rank:   34.0 → 1.7

That is a 95% reduction in effective projector rank.

However, rank collapse is not a universal explanation. FULL retained projector rank 28.5 and still achieved only 5.8% SR. Rank is a diagnostic, not a sufficient condition for control.

R2 should measure:

  Within-task effective rank, not just pooled effective rank.
  Frozen linear action-decoding error by trajectory phase.
  Auxiliary-versus-BC gradient cosine on shared parameters.
  Gripper transition prediction error.
  Short-horizon action error versus accumulated execution error.

Do not optimize effective rank directly until its causal relationship to control is established.

3. Destructive conditioning and actor shortcuts

Three separate warning signs:

  MC versus M:
    Retrieval drops 23.1 percentage points.
    Closed-loop SR drops 9.2 points.

  DS:
    Spatial language can be erased by neutralization.
    Motor reversal improves while manipulation deteriorates.

  FULL:
    Latent reversal is perfect.
    Motor reversal is only 51.7%.
    Closed-loop SR is 5.8%.

The architectural mistake was allowing experimental conditioning mechanisms to replace the existing action-production pathway before demonstrating that they preserve it.

The actor's ability to ignore the odd component is particularly damaging. Perfect latent algebra is irrelevant if the downstream controller can bypass it.

There is also a global experimental confound: BASE trained for 2,200 steps versus 2,000 for the experimental arms, with FULL additionally reporting a different batch configuration. R1 does not isolate architecture from optimization budget. A matched-step BASE control is necessary before attributing every loss to architecture.

Exact minimal Wall-1 R2 experiment

Objective: test whether correctly trained temporal state can improve long-horizon execution without modifying the successful BASE pathway.

Budget: 5 warmed A100-40GB GPUs, 20-minute hard cap.

Prerequisite: existing BASE checkpoint and immediately accessible demonstrations. The supplied measurements do not establish training or simulator throughput, so completion within 20 minutes cannot be guaranteed.

Architecture:

  Freeze the complete 2,200-step BASE_PLATONIC model.
  Preserve its original encoder, projector, language path, and actor.
  Add one 128-dimensional causal GRU residual head.
  Feed frozen BASE features, proprioception, and previous executed action.
  Initialize the residual output layer to zero.
  No clause attention, DS, SADL, Event, Q, or odd actor.

Action:

  a(t) = a_BASE(t) + gate(t) × bounded_delta(t)

Initial residual bound: 20% of each continuous action dimension's training-set standard deviation.

Keep the gripper on BASE initially. This is a conservative experiment testing temporal pose correction, not a complete solution to long-horizon manipulation.

Train two otherwise identical residual heads:

  C — coarse control
    Original K=8 coarse burn-in.
    Original recurrent-state mismatch.

  A — aligned candidate
    One recurrent update every 5 simulator ticks.
    Contiguous trajectories through the actual deployment horizon.
    Carry hidden state across training chunks.
    Detach gradients between chunks, not hidden-state values.
    Reset state only at episode boundaries.

Both heads:

  Same initialization.
  Same demonstrations and sampled target timesteps.
  Same optimizer and update count.
  Same previous-action treatment.
  Same supervised action target.
  Frozen BASE throughout.

Use the known long-horizon instruction set for the initial specialized experiment, with an explicit BASE fallback for other tasks. This is task-specialized routing and must be reported as such. It is not evidence of a generally learned routing policy.

Allocation:

  GPU 0–4:
    Two LIBERO-10 tasks each.
    Three held-out episodes per task.
    BASE, C, and A evaluated on identical initializations.

That gives 90 long-horizon rollouts, 18 per GPU.

Verify the unchanged BASE pathway on the remaining 90 non-long-horizon episodes, distributed evenly across the same GPUs. Shared deterministic fallback results may be reused only if the executed policy is genuinely identical.

Timebox:

  Minute 0–2:  Load checkpoints, verify residual-zero equivalence.
  Minute 2–7:  Train both residual heads against cached frozen features.
  Minute 7–19: Paired evaluation.
  Minute 19–20: Aggregate receipts and check invariants.

The evaluation budget requires an average of at most 20 seconds per rollout per GPU for the 180-rollout design. If the measured throughput misses that requirement, report the incomplete experiment rather than silently reducing the evaluation set.

Success criteria:

  LIBERO-10: at least 16/30 successes.
  Macro: at least 65/120 successes.
  Non-long-horizon fallback: no behavior changes.
  Aligned head beats coarse head on identical initializations.
  Report paired success gains and losses separately.

The arithmetic matters:

  BASE non-long-horizon successes: 60/90.
  BASE LIBERO-10 successes:         5/30.

  With 16/30 LIBERO-10 successes:
    (60 + 16) / 120 = 63.3% macro SR.

Preserving the other suites creates an 9.1-point macro improvement if the long-horizon target is reached.

But going from 5/30 to 16/30 requires eleven additional successful episodes. Nothing in R1 establishes that temporal alignment alone can deliver that. The experiment tests the most actionable defect; it cannot promise the target.

Also, 16/30 is only a point estimate above 50%. Approximately 21/30 successes are needed for a two-sided exact 95% binomial confidence interval whose lower endpoint exceeds 50%, assuming independent episodes. Task clustering makes the true generalization uncertainty larger.


2. WALL 2 — PRESERVE DS MOTOR ALGEBRA WITHOUT DESTROYING BASE

The most valuable Wall-2 finding is how concentrated DS's advantage is.

  Axis            BASE     DS      Success delta
  Open/Close       0/30   29/30        +29
  Turn On/Off     15/30   27/30        +12
  Pick/Put        28/30   28/30          0
  Push/Pull       29/30   30/30         +1
  In/Out          29/30   28/30         -1
  Left/Right      23/30   17/30         -6

  Total          124/180 159/180       +35

DS's Open/Close and Turn On/Off gains account for more than its entire net improvement. Left/Right is an actual regression.

Do not assume one global sparsified motor axis is the right representation.

R2 architecture: frozen BASE plus a protected motor sidecar

A. Preserve the original semantic pathway

Keep the original complete instruction available to BASE.

Construct a separate structured representation:

  target identity
  reference-object identity
  spatial relation
  reference frame
  motor-axis family
  signed polarity
  magnitude modifier

Do not globally replace prepositions.

For example:

  "put the mug in the drawer on the left"

must preserve:

  target = mug
  destination = drawer
  destination relation = containment
  reference relation = left

A generic in → at rewrite is not acceptable.

There is an important nuance: matching neutralized embeddings for an In/Out pair is not inherently a bug. It is appropriate if the signed relation is preserved elsewhere and reconstructed correctly downstream. It is a bug when neutralization irreversibly removes information required to identify the destination or spatial relationship.

Test this with minimal pairs and nested preposition examples before training.

B. Isolate DS gradients

Train the DS motor representation on a separate projection branch:

  z_BASE = frozen encoder and projector output
  z_motor = motor_adapter(stopgrad(z_BASE), structured_instruction)

Apply contrastive and odd-sparsification losses only to z_motor.

Never apply the sparsifier to the BASE representation used for ordinary control.

Required invariant: the original BASE encoder and projector outputs must remain numerically unchanged on the same inputs.

This protects the original representation by construction. It does not guarantee that the added motor branch will improve execution.

C. Eliminate the actor shortcut structurally

The current actor:

  a_pose = b_pose(x) + W(x)h_odd(x,m)

allows an unrestricted even component.

For a counterfactual action pair, define:

  a_even = (a_positive + a_negative) / 2
  a_odd  = (a_positive - a_negative) / 2

Then:

  dot(a_positive, a_negative)
    = ||a_even||² - ||a_odd||²

The actions cannot even have a negative dot product if the even component dominates the odd one.

Increasing the existing 0.02 bias penalty is a weak fix. Remove the shortcut in the motor subspace instead.

Proposed controller:

  P = axis-specific, sign-independent motor projector

  a = (I - P)a_BASE
      + signed_direction × positive_speed × P v(x)

The projected motor component is odd by construction. BASE retains control over orthogonal components, such as approach alignment and stabilization.

Requirements:

  P must not depend on motor polarity.
  The unsigned motor vector must not receive polarity information.
  Speed must be positive and sign-independent.
  Gripper transitions need their own discrete treatment.
  The projected action must not be dominated by unrelated orthogonal motion.

Do not force the entire pose vector to reverse indiscriminately. Opening versus closing a drawer may require reversed motion along its travel direction while retaining identical vertical stabilization.

Measure both the original full-action reversal metric and projected-axis reversal. Do not substitute the easier metric for the existing benchmark.

D. Fix Left/Right independently

DS achieved only 17/30 on Left/Right. The target of greater than 95% requires at least 29/30.

That is twelve additional successes.

Test three explanations separately:

  Reference-frame ambiguity.
  Reference-object information lost through neutralization.
  Suppression of lateral components by sparsification.

Use paired training examples that preserve the object and reference identities while reversing only the lateral relation.

Derive the motor direction from permitted observations, proprioception, and demonstration actions. No simulator object coordinates.

Include balanced references across camera orientations and object-relative configurations available in the training distribution.

Crucially, evaluate whether the learned lateral direction is correct, not merely whether two outputs are antiparallel. Two consistently reversed wrong directions can score perfectly on a sign-only test.

E. Unseen adverbs require magnitude supervision

The R1 speed ratios:

  BASE: 1.001
  DS:   1.010
  FULL: 1.034

FULL's 0.993 direction cosine demonstrates directional consistency, not speed understanding.

The current models are producing almost the same speed for different adverbs.

Separate direction from magnitude explicitly:

  direction = normalized motor direction
  log_speed = speed_head(state, adverb_embedding)
  velocity = exp(log_speed) × direction

Train with:

  Demonstration-derived speed targets.
  Pairwise ordering loss for slower versus faster instructions.
  Magnitude-sensitive regression on matched movement phases.
  Direction-preservation loss.
  Phase-conditioned speed limits near contact.

Use a pretrained semantic embedding for modifier generalization if already available in the architecture. Keep evaluation adverbs and their exact lexical variants out of the training supervision and calibration set.

If the training demonstrations contain no reliable speed differences associated with language, architecture alone cannot identify the desired magnitude mapping. Collect or construct valid training supervision first.

The target of greater than 80% requires 129/160 correct, versus FULL's 71/160. That is 58 additional correct trials, not a calibration tweak.

Minimal Wall-2 ablation:

  D0   Frozen BASE.
  D1   Protected DS branch, standard actor.
  D2   D1 + sign-independent projected odd motor output.
  D3   D2 + supervised magnitude branch.

For every arm, run the original reversal trials, unseen-adverb trials, and closed-loop LIBERO evaluation.

Promotion gates:

  Open/Close:       ≥29/30.
  Left/Right:       ≥29/30.
  Latent reversal:  180/180.
  Unseen adverbs:   ≥129/160.
  LIBERO macro:     ≥65/120 on the original evaluation allocation.
  BASE geometry:    unchanged under identical feature extraction.
  No new ground-truth state inputs.

Do not route based on whether an input came from the counterfactual benchmark. The same deployed policy must face both counterfactual and ordinary manipulation instructions.


3. WALL 3 — THE INTERACTION IS INTERESTING, BUT GRASP IS THE BOTTLENECK

First, quantify the apparent K×R interaction conditional on X+P.

  Arm     Clean successes    Clutter successes
  XP            3/15                5/15
  XPK           2/15                4/15
  XPR           7/15                4/15
  XPKR          7/15                7/15

The factorial interaction is:

  XPKR - XPK - XPR + XP

  Clean:    (7 - 2 - 7 + 3)/15 = +6.7 pp
  Clutter:  (7 - 4 - 4 + 5)/15 = +26.7 pp

There is an interesting positive clutter interaction. The clean interaction is much smaller, and XPKR does not improve clean success over XPR at all.

Furthermore, XP was preempted at 1,500 steps. Without confirming matched training budgets for the other cells, this is not a clean factorial interaction estimate.

The plausible mechanism:

  P identifies spatially relevant visual tokens.
  K retains target identity through occlusion and motion.
  R encourages prediction of downstream handoff dynamics.
  K+R may jointly improve continuity during the transfer phase.

This is a hypothesis, not a verified mechanistic explanation.

The phase counts are more useful than the aggregate scores:

  Arm       Clean grasp → xfer    Clutter grasp → xfer
  B2             15 → 14                  7 → 0
  XPK             7 → 2                   7 → 4
  XPR             7 → 7                   8 → 4
  XPKR            7 → 7                   7 → 7
  XPKRY           7 → 7                   6 → 6

XPKR's remaining clean and clutter failures occur before successful initial grasp, according to the supplied counters.

However, 100% transfer given grasp means 7/7, not a statistically established near-perfect capability. The two-sided exact 95% lower confidence bound for 7/7 is approximately 59%.

The clean grasp problem is the immediate priority.

A. Recover grasp without sacrificing transfer

B2 demonstrates that 15/15 clean grasps are achievable with the existing observation configuration.

The obvious R2 experiment is staged policy specialization:

  Phase G — approach and initial grasp.
    Initialize from B2.
    Preserve its clean grasp behavior through frozen-teacher distillation.
    Fine-tune or adapt on clutter and perturbed approach examples.

  Phase T — lift, alignment, and transfer.
    Initialize from XPKRY.
    Preserve recurrent state and transfer conditioning.

  Phase transition:
    Learned from permitted camera observations, gripper state,
    proprioception, and temporal consistency.
    No privileged object information.
    No access to evaluation-regime identity.

Use a short hysteresis interval around grasp detection so that transient visual occlusion does not repeatedly switch controllers.

Maintain recurrent context during approach, or initialize the transfer state from a short observation history. A cold-start handoff to a recurrent transfer controller is another distribution shift.

First ablation:

  G0   Reproduce B2 and XPKRY checkpoints.
  G1   B2 approach + XPKRY transfer.
  G2   G1 + clutter-aware approach adaptation.
  G3   G2 + perturbation-conditioned recovery training.

Keep total demonstration count and training updates matched when comparing adaptation strategies.

Separate the following failure labels:

  Never reached grasp pose.
  Reached pose but missed closure.
  Grasped and immediately slipped.
  Grasped distractor.
  Lost grasp during yank.
  Failed receiving-hand alignment.
  Completed transfer but failed terminal success condition.

The supplied data already show that transfer events and final success are not synonymous. For example, B0's yank transfer-given-grasp is nonzero despite zero final yank success.

B. Do not overinterpret the yank result

XPKRY achieved:

  3/15 final yank successes.
  4/15 initial grasps.
  3/4 transfers given grasp.

XPKR achieved:

  0/15 final yank successes.
  6/15 initial grasps.
  3/6 transfers given grasp.

This is important: the reported conditional transfer counts imply three transfer events in both arms. The improvement in terminal success may involve persistence, recovery, or another post-transfer condition rather than simply more transfer events.

Inspect the event definitions and paired episode traces before claiming that Y specifically taught yank recovery.

If the three new successful episodes are the only discordant paired outcomes, an exact two-sided paired sign test gives p=0.25.

Promising, not confirmed.

Also, upstream reported 10% yank success. XPKRY is the only successful yank arm among the nine experimental configurations, not the only successful model in the entire table.

C. Initial-grasp target

Achieving greater than 90% on 15 episodes requires 14/15 successful grasps.

For XPKRY this means:

  Clean:    7 → 14, seven additional grasps.
  Clutter:  6 → 14, eight additional grasps.
  Yank:     4 → 14, ten additional grasps.

The clean target is supported by B2's observed ceiling. The clutter and yank targets are substantially more ambitious; the current evidence does not establish that either is attainable without new demonstrations or recovery supervision.

D. Batch-1 latency below 6 ms

The actual deployment baseline is the in-loop measurement, not the isolated forward pass.

  XPKRY in-loop p50:   9.23 ms
  XPKRY in-loop p95:   9.84 ms
  Isolated FP32 p50:   7.25 ms
  Isolated BF16 p50:  10.21 ms

Required reductions:

  In-loop p50:   >3.23 ms, approximately 35%.
  In-loop p95:   >3.84 ms, approximately 39%.
  Isolated FP32: >1.25 ms, approximately 17%.

BF16 was approximately 41% slower than isolated FP32. Do not enable eager autocast by default.

The isolated-versus-in-loop measurements are not sufficient to attribute the difference to preprocessing, simulation synchronization, or any particular module. Profile those separately.

Optimization order:

  L0. Establish a reproducible FP32 benchmark.

      Fixed batch size and camera shapes.
      Warmed model.
      Identical device and synchronization boundaries.
      Separate GPU forward latency from observation-to-action latency.
      Record p50, p95, and p99.

  L1. Remove inference-dead work.

      Exclude training-only rollout decoders, auxiliary prediction
      heads, loss computations, and diagnostic feature collection,
      provided they do not feed the deployed action.

      Verify numerical action equivalence.

  L2. Eliminate batch-1 dispatch overhead.

      Preallocate observation and recurrent-state buffers.
      Avoid per-step CPU-to-GPU synchronization.
      Batch all three camera encodings into one encoder invocation.
      Test static-shape compilation and CUDA graph capture.

      Preserve recurrent-state update semantics.

  L3. Profile K and P directly.

      XPR p50:    7.35 ms.
      XPKR p50:   9.44 ms.

      The observed difference is 2.09 ms. It motivates profiling
      recurrent execution, but is not an isolated kernel benchmark.

      Evaluate a smaller recurrent state, fused recurrent operations,
      and fewer spatial queries with identical evaluation episodes.

  L4. Distill the controller.

      B2 p50: 5.92 ms.
      X p50:  5.76 ms.
      X p95:  5.94 ms.

      A sub-6 ms architecture already exists in this system.

      Distill B2's grasp behavior and XPKRY's transfer/recovery
      behavior into an X-sized student, with additional supervision
      concentrated on grasp transitions, occlusions, and perturbations.

      Do not run two full teachers online and expect the latency
      budget to survive.

Acceptance criterion: observation-to-action p95 below 6.0 ms, with no material regression in paired task success. If the intended requirement is only median latency, report that separately and retain the tail measurement.


4. WHAT IS ACTUALLY PUBLISHABLE TODAY

Safe to publish as measured, seed-specific experimental results:

  1. Unmodified PLATONIC achieved the highest observed LIBERO-40
     macro success among the six tested configurations:
     65/120 episodes, 54.2%.

  2. The rollout configuration achieved the highest observed
     retrieval score, 96.9%, despite substantially worse
     closed-loop manipulation than BASE.

  3. DS achieved 159/180 counterfactual motor reversals,
     including 29/30 Open/Close reversals, and perfect observed
     latent reversal on the supplied test set.

  4. FULL demonstrated a dissociation between perfect observed
     latent reversal and substantially lower motor reversal:
     180/180 versus 93/180.

  5. B2 achieved 14/15 clean bimanual handoff successes but
     no successful clutter or yank episodes in its evaluation.

  6. XPKR achieved 7/15 clean and 7/15 clutter successes,
     with all seven observed grasps in each regime progressing
     to transfer.

  7. XPKRY achieved the highest observed aggregate experimental
     bimanual success, 16/45 episodes, including 3/15 yank successes.

  8. Eager BF16 autocast was slower than FP32 in the supplied
     isolated XPKRY latency measurements.

The strongest paper-level contribution is a negative result with a constructive implication:

  Improved semantic retrieval and counterfactual latent structure
  did not reliably translate into improved closed-loop robotic
  manipulation. The experiments motivate evaluating representation
  quality through motor behavior, phase-conditioned execution,
  and deployment-matched temporal dynamics.

That is a defensible empirical observation.

Not yet publishable as established conclusions:

  Memory solves long-horizon manipulation.
  Rollout-SADL causally destroys control through rank collapse.
  DS learns a universally compositional motor representation.
  K and R have a statistically established synergistic interaction.
  Yank augmentation reliably teaches disturbance recovery.
  The model understands unseen adverb magnitude.
  Transfer reliability is effectively 100%.
  The generalist controller achieves sub-6 ms latency.
  LIBERO or bimanual manipulation is solved.

The repository name is not evidence for the scientific claim.

Deployment recommendation:

  General LIBERO reference:      BASE_PLATONIC.
  Motor research checkpoint:    DS, explicitly experimental.
  Clean bimanual reference:     B2.
  Mixed-regime research model:  XPKRY.
  FULL:                         Archive as a negative control.

These are recommendations for simulation and research deployment, not physical-robot readiness.


5. ORDERED R2 EXECUTION PLAN

Priority 0 — Preserve the evidence.

  Freeze R1 checkpoints, configurations, evaluation initializations,
  per-episode outcomes, latency methodology, and metric definitions.
  Recover measurement timestamps from the original receipts.
  Verify that paired outcomes can be reconstructed by episode ID.

Priority 1 — Run the five-GPU, twenty-minute Wall-1 experiment.

  Frozen BASE.
  Coarse versus aligned residual memory.
  Explicit non-long-horizon fallback.
  No additional auxiliary objectives.

Priority 2 — Run protected DS motor ablations.

  First establish that motor factorization can coexist with
  unchanged BASE features and closed-loop execution.
  Then add magnitude supervision.
  Reject any improvement obtained through evaluation-aware routing.

Priority 3 — Recover bimanual grasp.

  Test B2 approach plus XPKRY transfer before inventing another
  visual architecture.
  Measure every phase transition.
  Audit why transfer events do not always become final successes.

Priority 4 — Optimize deployment latency.

  FP32 inference pruning, static execution, recurrent profiling,
  then teacher-to-student distillation if necessary.

Priority 5 — Confirm the winning configurations.

  At least three independently trained seeds.
  Matched training budgets.
  Fresh held-out initializations for final confirmation.
  Paired comparisons with task-clustered uncertainty estimates.
  Predeclared primary metrics and promotion thresholds.

Do not spend the next sprint maximizing the number of architectures tested. Spend it identifying which interventions preserve the existing successful behavior.

The R1 data support three distinct engineering problems: temporal exposure mismatch, motor readout fidelity, and initial grasp acquisition. Treat them independently until each intervention earns its place in a combined policy.
