# The project from first principles

## 1. The question

A code model learns from enormous amounts of code what code *looks like*. Nothing in that
training checks whether the code it writes **runs**. This project asks:

> Can `Qwen2.5-Coder-7B-Instruct` become measurably better at writing correct Python by
> learning from its own attempts, where "better" is decided only by executing the code?

Two constraints shape everything:
- **No human labels and no AI judge.** Which attempt is better is decided by running tests.
- **The answer must be trustworthy.** When you measure your own training, mistakes tend to
  produce *good-looking* wrong answers. Much of the system exists to stop that.

## 2. The idea in five steps

1. Give the model a problem and let it write several attempts.
2. **Run** each attempt against the problem's tests in a sandbox.
3. Pair a working attempt with a failing one for the same problem.
4. Fine-tune the model on those pairs: "prefer this one over that one".
5. Measure on problems it never trained on, against the unchanged model.

Step 2 is the pivot. It turns "which answer is better?" from a judgement into a fact.

## 3. The problems

1,204 Python problems, each with a function to write, a reference solution and tests:

| Source | Problems | Tests per problem | Test style |
|---|---|---|---|
| BigCodeBench | 721 | 5–15 | the benchmark's own `unittest` methods |
| MBPP (sanitized) | 325 | up to 25 | assertions, many from the extended MBPP+ suite |
| HumanEval | 148 | up to 25 | assertions, many from the extended HumanEval+ suite |
| Hand-written | 10 | 6–9 | input and expected output |

Every imported reference solution is run against its own tests, **in the sandbox**, before
the problem is admitted. A problem whose reference fails its own tests is rejected.

They're split **by problem**, never by pair, so no problem contributes to both training and
testing:

| Set | Problems | Use |
|---|---|---|
| `python_eval_v3` | 508 BigCodeBench | Main benchmark; never trained on |
| `python_eval_v4` | 120 MBPP + HumanEval | Second benchmark; also excluded from training |
| Training pool | 576 | Source of all preference pairs |

## 4. Attempts and tests

For training data, the model writes up to 20 attempts per problem (D4) at temperature 0.8,
using five prompt strategies for variety. Each attempt is:
1. parsed (never executed) to check it's valid Python with the right function;
2. wrapped in a generated pytest file, one test function per stored test;
3. run in a fresh, locked-down container;
4. classified: all tests passed, some failed, crashed, timed out, or **couldn't be measured**
   because of an infrastructure problem. The last is never treated as "wrong".

Tests are never written during this process: they come from the datasets and are fixed by
content hash. See [Architecture](architecture.md#the-sandbox).

## 5. From attempts to preference pairs

Every two attempts at one problem form a *possible* pair. In D4 that was **132,183**. Most
can't be used:

![Pair funnel](figures/pair_funnel.png)

- **Ties (65%).** If the model solves a problem every time, or never, its attempts all score
  the same. There's nothing to prefer.
- **The `strict` policy.** A pair is allowed only if the chosen attempt passed **every** test
  and the rejected one failed at least one. "Passed 60% vs 40%" is weaker evidence and isn't
  used.
- **Filters**, each with a recorded reason: the two programs differ only cosmetically; the
  rejected attempt timed out (a timeout can be the host's fault); the score gap is too small
  to trust.
- **A cap of 6 pairs per problem**, chosen by a fixed hierarchy: prefer **near-miss** failures
  (the rejected attempt passed most tests) over total failures, then structurally different
  programs, with score margin only as a tie-break.

D4 ended with **1,047 records** (933 for training, 114 for validation) from 221 problems. In
those records the rejected attempt passed a median of 40% of its tests: most pairs teach
"this nearly-right program is wrong; this one is right".

## 6. Direct Preference Optimization

DPO teaches by comparison. For a pair (prompt *x*, chosen *y_w*, rejected *y_l*), it compares
how much the model's preference for each answer has moved since training started:

```
implicit reward  r(y) = β · [ log π(y | x) − log π_ref(y | x) ]
loss             L    = −log σ( r(y_w) − r(y_l) )
```

- `π` is the model being trained; `π_ref` is the frozen original. β = 0.1.
- `r(y_w) − r(y_l)` is the **reward margin**. At the start it's 0, so the loss is
  ln 2 ≈ 0.693.
- The gradient pushes hardest on pairs the model currently has backwards, and fades for pairs
  it already separates.
- No separate reward model is needed: the reward is defined by the model itself.

**Reward accuracy** (how often the margin is positive) and the margin are reported, but
they describe the training pairs, not whether the model writes better code. In D4 the
validation reward accuracy stayed at chance (46%) while the benchmark gain replicated.

## 7. LoRA: training a small correction

Updating all 7.6 billion weights would need well over 100 GB of GPU memory. LoRA freezes them and
learns a small low-rank correction for each targeted layer:

```
h = W x  +  (α / r) · B (A x)        W frozen; A is r × d_in, B is d_out × r
```

- `B` starts at zero, so training starts from exactly the original model.
- D4 used rank r = 32, α = 64, dropout 0.05, on all 7 projection layers (attention q, k, v, o
  and MLP gate, up, down) of all 28 transformer blocks: 196 adapted layers and **80,740,352
  trainable parameters, 1.05%** of the model.
- The adapter file is 308 MB, against 15 GB for the model.

Optimisation used AdamW at a peak learning rate of 1 × 10⁻⁵ with a 5% warm-up and cosine
decay, gradient clipping at 1.0, an effective batch of 16 pairs and 2 epochs: **118
updates, 41 minutes** on one 48 GB RTX A6000 in bf16, peaking at 35.9 GB.

Earlier 3B runs used **QLoRA**, the same idea with the frozen weights stored in 4 bits, to
fit a 12 GB RTX 3060.

## 8. Measuring the result

Both models answer the 508 benchmark problems 10 times each, with identical settings and
seeds, on the same machine; every answer runs in the sandbox. The main score is **pass@1**,
compared **problem by problem** with a paired bootstrap, and judged against a bar written
down before the run.

D4: pass@1 41.9% → 45.2%, **+3.35 points, 95% CI +1.55 to +5.35**. See
[Evaluation](evaluation.md) for the method and [Results](results.md) for every experiment.

## 9. What the project concluded

- **DPO on execution-verified pairs works for this model, once it has enough pairs.** The
  gain repeats with a new training seed and is about 80 times the measured noise floor.
- **Its generality is not established.** On a second, smaller benchmark the gain was +1.42
  points with an interval spanning zero: too few problems to tell.
- **The binding constraints were data and measurement, not the algorithm.** A strong base
  model leaves few problems to learn from, and a 508-problem benchmark can't see effects
  much below 2 points.