# Teaching a Code Model by Running Its Code: DPO on Execution-Verified Preferences

**Python 3.11 · PyTorch · Hugging Face Transformers, TRL, PEFT · vLLM · Docker · pytest**

Can a code model get better at Python by learning from its own attempts, with no human
writing correct answers and no AI judge deciding which attempt is better? This project
builds the system to find out. The model writes many attempts at each problem; every attempt
runs against real tests in a locked-down container; working attempts are paired against
failing ones; and the model is fine-tuned on those pairs with Direct Preference Optimization
(DPO). Then it's measured on problems it has never seen.

> **About this repository:** it's a showcase of the design, method, results and lessons. The
> source code is private and available on request: I'm happy to walk through it.
> References in the documents to modules, stages or other documents point to the private
> repository.

```mermaid
flowchart LR
    P[1,204 Python<br/>problems] --> G[Generate attempts<br/>vLLM]
    G --> S[Run against tests<br/>Docker sandbox]
    S --> R[Rank attempts<br/>per problem]
    R --> F[Build preference pairs<br/>correct vs incorrect]
    F --> T[DPO + LoRA<br/>training]
    T --> E[Evaluate on held-out<br/>problems, paired stats]
    E --> A[Error analysis<br/>and next experiment]
```

## Highlights

- **Built a 12-stage pipeline, end to end**, from problem import to a packaged model:
  - about 59,000 lines of Python with 3,382 automated tests, including a security suite for
    the sandbox;
  - every stage persists hashed, versioned artifacts with full lineage, so any training
    pair can be traced back to the exact problem, attempt and test run that produced it.
- **Executed untrusted model code safely at scale.** Attempts run only inside a Docker
  sandbox: no network, non-root, all capabilities dropped, a read-only filesystem, and CPU,
  memory, process and time limits. Host-side failures are recorded as infrastructure
  failures and never become "wrong answer" training signal.
- **Ran a dual-host setup:** rented GPUs (which can't run Docker) for generation and
  training, and a local machine that executes the tens of thousands of attempts each
  experiment produces (D4: 13,917 training-side attempts and 10,160 evaluation answers).
- **Got a replicated result after four nulls.** Diagnosed the binding constraint as
  *pair scarcity*: the 7B model solved most training problems every time, leaving nothing to
  compare. One pre-registered change, 5 → 20 attempts per problem, gave **+3.35 points
  pass@1** (95% CI +1.55 to +5.35) on 508 held-out problems, and a second training seed
  reproduced it (+3.31).
- **Measured the limits of the measurement.** Showed the benchmark can resolve only about
  ±2.1 points, that this is set by the number of problems rather than samples per problem,
  and that this explained every earlier null.

## Key results

### Four nulls, then a replicated gain

![Every model experiment, with paired 95% intervals](docs/figures/experiments.png)

| Experiment | One change | pass@1 vs base | Verdict |
|---|---|---|---|
| 7B DPO, first run | first DPO run on the 7B model | +0.5 | below the bar |
| 7B DPO, second run | a smarter pair-selection hierarchy | −0.1 | below the bar |
| D2 | stricter preference policy | +0.1 | below the bar |
| SFT adapter | supervised fine-tuning instead of DPO | −1.5 | `no_detectable_difference` |
| **D4** | **20 attempts per problem instead of 5** | **+3.35** | **met the pre-registered bar** |
| D4, seed 43 | same as D4, new training seed | +3.31 | **`improvement` (replicated)** |
| D4 on a second benchmark | 120 MBPP/HumanEval problems | +1.42 | `insufficient_evidence` |

### Why D4 worked: pair scarcity

![Problems by outcome band, 5 vs 20 attempts](docs/figures/problem_bands.png)

A preference pair needs a problem the model **sometimes** solves. With 5 attempts per
problem, only 143 of 576 training problems qualified; the rest were always solved or never
solved. With 20 attempts, 229 qualified, and the training data roughly doubled to 1,047
records. Better pair *selection* had not helped (the second 7B run); more *eligible
problems* did.

### What D4 changed

![pass@k for base and D4](docs/figures/pass_at_k.png)

The gain is largest at pass@1 and smaller at pass@10: DPO mainly made the model **right more
consistently** on problems it could already sometimes solve, rather than unlocking new ones.
Of 508 problems, 25 went from never solved to solved and 13 the other way.

### The benchmark's resolution

![Resolution against problems and samples](docs/figures/resolution.png)

Five times the samples per problem narrowed the interval by only 1.3×; problem count is
what matters. At 508 problems the benchmark resolves about ±2.1 points, so the earlier
experiments, which hoped for smaller effects, could not have succeeded as designed.

## Method

- **One change per experiment**, against a control, with every other variable held and
  recorded.
- **Pre-registration:** hypothesis, primary metric, minimum meaningful effect and maximum
  regression are written down before the run, and never moved after it.
- **Paired evaluation:** both models answer the same problems with the same seeds on the same
  machine; pass@1 is compared problem by problem with a paired bootstrap, plus McNemar's
  test.
- **Four verdicts only:** `improvement`, `regression`, `no_detectable_difference` (the test
  could have seen it, and didn't) or `insufficient_evidence` (it couldn't have).
- **Leakage checks that fail closed**, a benchmark-use counter that marks a benchmark
  "exploratory" once it's been consulted too often, and a noise floor measured by scoring
  the same model twice (0.04 points).
- **Diagnostics are not results:** DPO's reward accuracy and loss are reported but never
  treated as evidence of better code.

## Documents

| Document | Contents |
|---|---|
| [Article](docs/article.md) | The story for a general engineering audience (about 10 minutes) |
| [Overview](docs/overview.md) | The project from first principles: DPO, LoRA, preference pairs, evaluation |
| [Architecture](docs/architecture.md) | The 12 stages, the sandbox, the dual-host design, lineage and the safety gates |
| [Evaluation](docs/evaluation.md) | How a result is measured and judged: metrics, statistics, verdicts, resolution |
| [Results](docs/results.md) | Every experiment in order: what was asked, what was found, what it meant |
| [Threats to validity](docs/threats_to_validity.md) | What could bias the results, what was done about it, and what remains open |
| [Lessons](docs/lessons.md) | What I'd tell a team starting the same project |

## The model

The D4 model is on the Hugging Face Hub as
[`ranjanrajib/DPO-trained-Qwen2.5-Python-Coder-7B`](https://huggingface.co/ranjanrajib/DPO-trained-Qwen2.5-Python-Coder-7B),
as a merged model and as a LoRA adapter for `Qwen/Qwen2.5-Coder-7B-Instruct`. The results
above were measured with the **adapter**; see
[threats to validity](docs/threats_to_validity.md#the-merged-model-was-not-evaluated-separately).

## Environment

Base model `Qwen/Qwen2.5-Coder-7B-Instruct` (pinned revision). Local: NVIDIA RTX 3060
(12 GB), Ubuntu 24.04, Docker, for sandboxed execution and the early 3B QLoRA runs. Rented:
NVIDIA RTX A6000 (48 GB) and A40 for vLLM generation and bf16 LoRA training.

Figures are generated by [`scripts/make_figures.py`](scripts/make_figures.py) from numbers
copied out of the private repository's run artifacts.