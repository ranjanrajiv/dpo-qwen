# Results: every experiment in order

All model results are pass@1 on `python_eval_v3` (508 held-out BigCodeBench problems, 10
samples at temperature 0.2), paired against the base `Qwen2.5-Coder-7B-Instruct`, unless
stated otherwise.

![Every model experiment, with paired 95% intervals](figures/experiments.png)

## 1. Summary

| # | Experiment | Change | pass@1 vs base (95% CI) | Outcome |
|---|---|---|---|---|
| 1 | 7B DPO | first 7B run | +0.5 (+0.1, +0.9) | below the +4 bar used then |
| 2 | 7B DPO | pair-selection hierarchy | −0.1 (−0.8, +0.7) | below the bar |
| 3 | D2 | strict policy | +0.1 (−0.6, +0.8) | below the bar |
| 4 | SFT adapter | supervised fine-tuning | −1.5 (−3.5, +0.6) | `no_detectable_difference` |
| 5 | R1 | does DPO change how the model ranks its own attempts? | — | it doesn't |
| 6 | V1 | a learned verifier to re-rank attempts | +7.83 selection gain (−4.35, +20.0) | `insufficient_evidence` |
| 7 | Resolution | how small an effect can the benchmark see? | ±2.14 | explains 1–4 |
| 8 | **D4** | **20 attempts per problem instead of 5** | **+3.35 (+1.55, +5.35)** | **met the pre-registered bar** |
| 9 | C1a | D4 on a second benchmark (120 problems) | +1.42 (−1.25, +4.58) | `insufficient_evidence` |
| 10 | C1b-A | D4 with a new training seed | +3.31 (+1.40, +5.35) | **`improvement`, replicated** |
| 11 | P1 | can a newer benchmark settle C1a? | — | no |

## 2. Getting the apparatus right: 10 problems and a 3B model

The pipeline was first built on 10 hand-written problems, training a 3B model with 4-bit
QLoRA on a 12 GB RTX 3060. Its purpose was to verify every stage, not to produce a result.
The first lesson came immediately: the model reliably solved 4 problems and reliably failed
3, so **only 3 of 10 produced any preference pairs**. Error analysis also found the training
and evaluation problems shared no categories. Both observations foreshadowed the project's
central problem.

## 3. Four nulls

**7B DPO, first run.** The 7B model solved 68% of training problems on all 5 attempts.
Only 132 of 483 problems produced pairs; 411 pairs reached training, below the 500-pair
minimum, a gate that fired for the first time here. Result +0.5 points; the training reward
margin barely moved (0.048).

**7B DPO, selection hierarchy.** If pairs are few, make them better: prefer near-miss
failures and structurally different programs. Result −0.1 points. The loss went from 0.693
to just 0.648 in 46 steps; 354 pairs were too few to move a 7B model. Two confounds were
ruled out: log-probabilities were computed on the answer only, and nothing was truncated.
*Pair quality can't make up for pair quantity.*

**D2, strict policy.** Only fully-correct versus incorrect pairs: 545 training records
from 136 problems. Result +0.1 points. This adapter later became D4's control.

**SFT adapter.** Supervised fine-tuning on correct attempts instead of DPO. pass@1 fell 1.5
points, but pass@10 **rose** 2.6 points (50.2% → 52.8%), and McNemar's test favoured it (29
problems solved only by SFT against 15 only by base, p = 0.049). It solved more problems but
less reliably: the pass@k curves cross at k = 3. It changed outcomes on 133 problems, against
8–19 for the DPO runs: the only intervention so far that had visibly moved the model.

## 4. Diagnosing instead of guessing

**R1: does DPO change ordering?** Three of the nulls were interventions whose whole mechanism
is making the model prefer correct code, and none had measured that directly. R1 scored a
fixed set of attempts under base and under each adapter. Result: **the DPO adapters changed
nothing about how the model ranks its own attempts.** Separately, ranking attempts by the
model's own mean token log-probability did beat a random pick (+9.4 points selection gain on
the SFT model's 115 mixed problems), worth about 2 points on the benchmark.

**V1: a learned verifier.** A verifier trained to judge correctness re-ranked attempts
+7.83 points better than log-probability, against a +10 bar, with an interval from −4.35 to
+20.0: `insufficient_evidence`. I first labelled it `no_detectable_difference`, which was
wrong: that label needs enough resolving power, and 115 problems gave a 24-point-wide
interval. The finding worth more than the verdict: the verifier separated correct from
incorrect code well in isolation (AUC 0.870) but poorly among ten near-identical attempts at
one problem (0.679).

**The resolution ceiling.** Resampling a stored evaluation showed the benchmark resolves
about ±2.14 points, that this is set by problem count rather than samples, and that every
earlier intervention had hoped for effects at or below it. They **couldn't have succeeded as
designed**. A planned experiment to buy resolution with more samples (M1) was refuted before
it ran, at no cost. A $0.30 check also showed generation doesn't reproduce across machines
(1 of 20 outputs matched), which ruled out M1's design a second way.

## 5. D4: the pair-scarcity hypothesis

The last untested explanation: **DPO wasn't failing; it was starved.** A pair needs a problem
the model sometimes solves, and with 5 attempts most problems were always or never solved.

![Problems by outcome band](figures/problem_bands.png)

**One change:** attempts per problem 5 → 20, everything else held, including the policy, the
6-per-problem cap, every training setting and the benchmark. Pre-registered bar: at least
+2.5 points with the interval above zero, at most 2.0 points of regression; and a stop rule:
fewer than 900 pairs would mean the intervention didn't happen.

| | Control (D2's data) | D4 |
|---|---|---|
| Problems with pairs | 136 | 221 |
| Selected pairs | 657 | 1,326 |
| Training records | 545 | 1,047 |

**Result: pass@1 41.9% → 45.2%, +3.35 points (95% CI +1.55 to +5.35).** The control adapter,
re-measured in the same session, scored +0.24, so D4 beat its own control by +3.11. pass@5
and pass@10 rose 2.2 points each; no guardrail regressed.

![pass@k for base and D4](figures/pass_at_k.png)

Two caveats were recorded with it: the benchmark had been consulted 8 times before, so the
result was **exploratory**; and the pipeline's generic gate, which asks for +4 points, labelled
it `no_detectable_difference`. That gate wasn't D4's bar, and by the project's own definitions
the right label against it would have been `insufficient_evidence`, since the interval
includes 4.

## 6. Confirmation series

**C1a: a second benchmark.** On 120 MBPP and HumanEval problems never used to evaluate a
model, D4 scored +1.42 points (−1.25 to +4.58): `insufficient_evidence`, as predicted in
advance. The benchmark's power to detect a 3.35-point effect was about 36%, and 107 of 120
problems were tied.

**C1b-A: a second training seed.** Retrained with seed 43, evaluated in one session alongside
the original:

| Comparison | pass@1 difference |
|---|---|
| Seed 43 vs base | **+3.31** (+1.40, +5.35) |
| Seed 42 vs base, re-measured | +3.44 (+1.50, +5.53) |
| Seed 43 vs seed 42 | −0.10 (−0.61, +0.41) |
| Base vs base (noise floor) | −0.04 (−0.33, +0.26) |

Verdict: **`improvement`, replicated.** The effect is about 80 times the noise floor.

**P1: a newer benchmark.** Problems published after the model's training cutoff
(LiveCodeBench) would be fresh, but the model failed every attempt on 62% of them, leaving
26.4% "live" against the 52% needed to resolve the effect. Verdict `H_dead`: the importer was
not built.

## 7. Standing position

- **D4's gain is real and repeatable on `python_eval_v3`.**
- **It is not shown to be general.** No reachable benchmark resolves a 3-point effect on
  fresh problems; writing about 400 new problems was the one remaining route, and it was
  declined.
- The series closed with no further runs licensed: no scaling run and no third seed.