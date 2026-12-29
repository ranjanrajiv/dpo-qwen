# Evaluation: how a result is measured and judged

The evaluation answers one question: **does the tuned model write correct code more often
than the original, on problems neither has trained on?** Everything here is designed so the
answer can only reflect the training: not luck, not a changed test, not unequal treatment.

## 1. The unit of evidence is a problem

Each problem gets 10 answers per model, but those 10 share the problem's difficulty, tests
and quirks; they aren't 10 independent pieces of evidence. So:
- statistics resample **problems**, not answers;
- splits are made **by problem**;
- a benchmark's precision depends mainly on **how many problems** it has (section 7).

## 2. Benchmarks

| Benchmark | Problems | Source | Role |
|---|---|---|---|
| `python_eval_v3` | 508 | BigCodeBench | Main benchmark |
| `python_eval_v4` | 120 | 72 MBPP + 48 HumanEval | Second benchmark |

- **Excluded from training** at the pair-building stage, by problem.
- **Checked for leakage before every evaluation**, by ID and by content, against the exact
  training and validation data. A missing or malformed split file is an error, not a pass.
- **Frozen** by content hash; any change makes a new version.

## 3. A fair comparison

Base and tuned model get identical conditions:

| Held equal | D4's value |
|---|---|
| Problems and tests | `python_eval_v3`, hash-checked |
| Answers per problem | 10 |
| Sampling | temperature 0.2, top-p 0.95, up to 512 tokens |
| Seeds | answer *n* to problem *X* uses the same seed for both models |
| Server | one vLLM process serving the base and the adapter, on one machine |
| Grader | the same sandbox and test files as training-data scoring |

The only difference is the adapter.

## 4. Metrics

| Metric | Question | Role |
|---|---|---|
| **pass@1** | Ask once: how likely is a correct answer? | **Primary** |
| pass@5, pass@10 | Ask k times: how likely is at least one correct? | Secondary; pass@5 must not fall |
| Test pass rate | What share of individual tests pass? | Secondary |
| Valid-Python and timeout rates | Did the model start writing broken or slow code? | Guardrails |

pass@k uses the standard unbiased estimator over the 10 samples. An answer is correct only
if it passes **every** test.

## 5. Statistics

**Paired bootstrap.** Take each problem's pass@1 difference (tuned minus base); draw 508
problems at random with replacement and average; repeat 1,000 times; the middle 95% is the
interval. Pairing cancels the "some problems are just hard" variation that affects both
models equally. In D4, the two models' individual intervals overlap (base 37.7–45.6%, tuned
41.2–49.1%), but the paired interval on the difference is **+1.55 to +5.35** points.

**McNemar's exact test** counts problems one model ever solved and the other never did.
For D4: 25 versus 13, p = 0.073. It measures **coverage** (closer to pass@10) rather than
reliability, which is why it can disagree with pass@1.

## 6. Verdicts

Checked in this order:

1. **`insufficient_evidence`** if the benchmark has fewer than 30 problems, more than 5% of
   evaluations are invalid, the interval is wider than 15 points, fewer than 90% of problems
   were evaluated for both models, or the run was an equipment check.
2. **`improvement`** if the gain meets the pre-registered minimum and nothing regresses:
   pass@5, valid-Python rate, timeouts, the paired evidence, and no catastrophic regression.
3. **`regression`** if the change is negative with the whole interval below zero.
4. **`no_detectable_difference`** otherwise: the experiment could have seen the effect and
   didn't.

`insufficient_evidence` is never read as success or failure, and the bar is never moved
after the result is known.

## 7. Before running: can the benchmark see the effect?

A design-time check estimates a benchmark's resolution from a previous run's interval,
scaled by the square root of the problem count, and requires it to beat the declared effect
with a 20% margin. It also flags a minimum effect that **drifts downward** between runs on
one benchmark: that pattern means a bar being lowered until something passes.

![Resolution against problems and samples](figures/resolution.png)

The measurement that set the project's direction:
- `python_eval_v3` resolves about **±2.14 points** on paired pass@1.
- **Samples per problem barely matter:** 5× the samples bought 1.3×. Most of the
  uncertainty is between problems, which resampling within a problem can't reduce.
- **Problem count is what scales**, as 1/√N. Reaching ±1.0 point would need about 2,000
  comparable problems; no reachable pool had them.
- At temperature 0.2, most problems are always or never solved by both models and carry no
  information about the difference.

## 8. Exploratory versus confirmatory

Each look at a benchmark makes it slightly less trustworthy for proof, because later
decisions may have been nudged by what was seen. Every report counts previous uses and labels
its comparison **exploratory** unless declared confirmatory. D4's main benchmark had been
consulted 8 times before, so D4 was exploratory, and needed confirmation.

## 9. Confirmation

| Check | Question | D4 |
|---|---|---|
| Noise floor | Same model, scored twice: how much does the number move? | −0.04 points (462 of 508 problems identical) |
| Seed replication | Retrain with a new seed: does the gain return? | +3.31 vs +3.44; seed-to-seed −0.10 |
| Second benchmark | Does it carry over to other problems? | +1.42, CI −1.25 to +4.58: too small to tell |

## 10. Diagnostics are not results

DPO's loss, reward margin and reward accuracy are logged and reported, but never used as
evidence of better code. Two earlier runs had healthy-looking training curves and no gain;
D4's validation reward accuracy stayed at chance while its benchmark gain replicated.