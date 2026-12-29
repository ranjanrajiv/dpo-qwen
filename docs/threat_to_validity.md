# Threats to validity

What could make the results wrong or narrower than they look, what was done about each, and
what remains open.

## Summary

| Threat | Status |
|---|---|
| The main benchmark was consulted many times | Mitigated by replication; generality still open |
| Only one benchmark family shows the gain | **Open** |
| Benchmark problems may be in the base model's pretraining data | Partly open |
| Tests can be too weak to catch wrong code | Mitigated; some lineage gaps |
| Benchmark too coarse for small effects | Measured; shaped every later design |
| Generation not reproducible across machines | Mitigated by same-machine comparisons |
| Two versions of D4's interval, and a wrong automatic label | Recorded; doesn't change the outcome |
| One base model, one set of training settings | **Open** by design |
| Some settings recorded only implicitly | Open, minor |
| The merged model was not evaluated separately | **Open** |

## A. The benchmark

### The main benchmark was consulted many times

`python_eval_v3` had been used to evaluate 8 earlier models before D4. Each look makes it
easier, even unintentionally, to steer choices toward what scores well on it. The pipeline
counts uses and labelled D4 **exploratory**.

*Done:* D4 was pre-registered before its data was built, with one change and a fixed bar; a
new training seed reproduced the gain (+3.31 vs +3.35), in one session with a measured noise
floor. *Remains:* replication shows the effect is **repeatable**, not that it's **general**.

### Only one benchmark family shows the gain

`python_eval_v3` is all BigCodeBench. On 120 MBPP and HumanEval problems the gain was +1.42
points with an interval from −1.25 to +4.58: consistent with a gain, and with none.
Post-cutoff problems (LiveCodeBench) were too hard to help. *Remains:* the only route found
was writing about 400 new problems, which was declined.

### Pretraining contamination

BigCodeBench, MBPP and HumanEval are public, so the base model may have seen some of them
during pretraining. This affects both models equally, so it doesn't bias the paired
comparison. It could still make absolute scores, and possibly the size of a fine-tuning
effect, unrepresentative of truly new problems. *Done:* project-level leakage (training vs
benchmark) is checked by ID and content and fails closed. *Remains:* pretraining overlap
can't be checked from outside the model.

### Tests can be too weak

A wrong answer that passes weak tests counts as correct, and becomes a "chosen" example in
training. *Done:* MBPP and HumanEval problems use up to 25 tests, many from the extended
EvalPlus suites (MBPP+ and HumanEval+) rather than only the originals; every reference solution must pass its own tests;
pairs need at least 5 executed tests. *Remains:* BigCodeBench problems have 5–15 tests, some
problems' tests lean heavily one way (one has 22 of 25 tests expecting `False`), and for some
MBPP problems the dataset metadata names the original corpus but not the EvalPlus suite the
tests came from.

## B. Measurement

### The benchmark is too coarse for small effects

At 508 problems, the paired interval on pass@1 is about ±2.14 points; more samples barely
help, and no reachable pool gets to ±1. Four early experiments hoped for effects at or below
that and couldn't have detected them. *Done:* the resolution is now checked at design time
and quoted beside every declared effect. *Implication:* the project can't say whether those
interventions did nothing or did something small.

### Generation doesn't reproduce across machines

Identical seeds reproduced 1 of 20 outputs on a different GPU and driver, with every package
matched. *Done:* every comparison is generated within one session on one machine; no result
depends on matching a stored run from elsewhere. *Remains:* cross-run differences of a few
tenths of a point are noise.

### Train-time and test-time generation differ

Training attempts used temperature 0.8 and five prompt strategies; evaluation uses 0.2 and
one prompt. This is deliberate (variety for training, typical use for testing), but it means
the pairs come from a different distribution than the answers being judged. It's the leading
explanation for the verifier experiment's weaker within-problem discrimination.

### Two versions of D4's interval, and a wrong automatic label

The evaluation run reports +1.55 to +5.35; some summary documents quote +1.44 to +5.39 from
a separate computation. Both clear the bar. The pipeline's generic gate, which asks for +4
points, labelled D4 `no_detectable_difference`; that gate wasn't D4's bar, and against it the
correct label would have been `insufficient_evidence`, since the interval includes 4.

## C. Training

### One model, one set of settings

Everything is on `Qwen2.5-Coder-7B-Instruct`, with one set of DPO and LoRA settings held
fixed across experiments so that each tested one change. That makes causes clear but says
nothing about other models, sizes or settings, where the effect could be larger or smaller.

### Some settings recorded only implicitly

AdamW's β₁, β₂, ε and weight decay (0.0) came from the training library's defaults, and some
pair-filter thresholds came from configuration defaults; neither appears in the run's own
manifest. The results don't depend on them changing, but a library upgrade could change them
silently.

### Training diagnostics don't explain the gain

D4's validation reward accuracy stayed at chance (46%) while the benchmark gain replicated.
The project treats this as expected, since diagnostics aren't results, but it means there's
no mechanistic account of *why* the gain happens beyond "more eligible problems".

## D. Release

### The merged model was not evaluated separately

All results were measured with the **LoRA adapter** served on top of the base model. The
published model also includes a **merged** version: the correction folded into the weights
and saved in bf16. D4's per-weight changes are tiny, around 10⁻⁵, while bf16 near a typical
weight of 0.016 can only move in steps of about 1.2 × 10⁻⁴. Measured on nine layers, an
estimated **73–92% of individual weight changes are smaller than half a bf16 step** and are
lost in the merge, while the rest are rounded to a whole step. This doesn't show the merged
model is worse, but it isn't the same model as the one measured. *Remains:* compare the two
directly, or re-run the benchmark on the merged model; until then, the results apply to the
adapter.