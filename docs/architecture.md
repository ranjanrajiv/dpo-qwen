# Architecture and design

## 1. Design goals

1. **Untrusted code stays untrusted.** Model-written code, imported reference solutions and
   the test files built around them run only inside the Docker sandbox. Everything else may
   *parse* that code (with `ast.parse`) or hash it, never execute it.
2. **Refuse rather than flatter.** When a result can't be trusted, the system stops with a
   reason instead of producing a number.
3. **Every result is traceable.** Any number in a report can be followed back through
   problem → attempt → execution → ranking → pair → training run → evaluation.
4. **Every stage can be resumed.** Long runs are interrupted by preempted GPUs, full disks
   and reboots; restarting must neither redo finished work nor double-count it.
5. **One change per experiment.** Every setting that could affect a result is recorded, so
   two runs can be checked for differing in only the intended variable.

## 2. The stages

```mermaid
flowchart TD
    S2[2 Problem dataset] --> S3[3 Candidate generation]
    S3 --> S4[4 Persistence and runs]
    S4 --> S5[5 Docker sandbox]
    S5 --> S6[6 Test executor]
    S6 --> S7[7 Ranking]
    S7 --> S8[8 Preference pairs]
    S8 --> S9[9 DPO + LoRA training]
    S9 --> S10[10 Base vs DPO evaluation]
    S10 --> S11[11 Error analysis]
    S10 --> S12[12 Packaging]
    S12 -.orchestrates.-> S2
```

| Stage | Delivers |
|---|---|
| 1. Skeleton | Installable package, CLI, logging, typed configuration |
| 2. Problem dataset | Problems with reference solutions and tests; importers for BigCodeBench, MBPP and HumanEval; validation |
| 3. Candidate generation | Model abstraction, five prompt strategies, code extraction, syntax validation |
| 4. Persistence | Per-run directories, manifests, SHA-256 hashes, atomic writes, resume, retry, integrity checks |
| 5. Sandbox | Locked-down container execution, resource limits, structured results, security tests |
| 6. Test executor | Deterministic pytest files per attempt, sandboxed runs, per-test evidence |
| 7. Ranking | Correctness classes, scores, deterministic per-problem ranking |
| 8. Preference pairs | Policies, filters, selection, deduplication, problem-level splits |
| 9. Training | DPO with LoRA or QLoRA, preflight checks, metrics, checkpointing, adapter reload |
| 10. Evaluation | Paired generation, pass@k, paired bootstrap, McNemar, verdicts, leakage checks |
| 11. Error analysis | Error taxonomy, per-problem improvement and regression, evidence-backed recommendations |
| 12. Orchestration | One-command experiments, stage graph, caching, resume, lineage, packaging, model registry |

A 13th step scaled the whole pipeline from 10 hand-written problems to 1,204 imported ones,
which forced batched generation, parallel execution and the dual-host design below. It
began with an audit of the code as built against its specification: thirteen findings,
including a leakage check that **failed open**, reporting "no leakage" when the split file
was missing. It now fails closed.

Each stage is a Python package (about 59,000 lines in total):

| Package | Lines | Role |
|---|---|---|
| `problems` | 1,900 | schema, importers, reference validation |
| `generation`, `candidates` | 1,600 | prompting, extraction, validation, candidate storage |
| `sandbox` | 2,700 | container execution and isolation |
| `evaluation` | 4,100 | test-file building, result parsing, failure classification |
| `ranking` | 2,500 | correctness classes and ordering |
| `preferences` | 6,200 | pair building, selection, splits, audits |
| `training` | 5,000 | DPO trainer, preflight, hardware checks, verification |
| `model_evaluation` | 5,800 | benchmark runs, statistics, verdicts, reports |
| `analysis` | 5,800 | error analysis, diagnostics, resolving power |
| `pipeline` | 4,400 | orchestration, caching, lineage, experiment definitions |
| `packaging`, `runs`, `sft`, `verifier` | 4,800 | model packages, run storage, side experiments |

## 3. Artifacts and lineage

Every stage writes a **run directory** with a manifest naming its inputs by run ID and
content hash, its configuration, library versions and host. Records are JSON Lines with a
versioned schema.

- **Hashes everywhere.** Problems, attempts, datasets, benchmarks and adapters are
  identified by SHA-256 of their content. A benchmark whose hash differs from the one
  recorded is a different benchmark.
- **Atomic writes.** Files are written to a temporary name and renamed, so a crash never
  leaves a half-written artifact that looks complete.
- **Immutable once used.** A dataset or benchmark that has contributed to a result is never
  edited; a change makes a new version.
- **Reuse by identity, not by name.** A cached artifact is reused only if its input hashes,
  configuration, model revision and code version all match the request.
- **Nothing silently dropped.** Every attempt, pair or problem set aside carries a recorded
  reason: D4's preference run records 130,857 set-aside pairs, each with its reason.

## 4. The sandbox

```mermaid
flowchart LR
    C[attempt text] --> W[candidate.py]
    T[stored tests] --> B[test_candidate.py<br/>+ conftest.py]
    W --> D[docker run<br/>fixed argv, no shell]
    B --> D
    D --> J[per-test JSON events<br/>on stdout]
    J --> V[reconcile against the<br/>problem's test list]
    V --> R[result: passed / failed /<br/>crashed / timeout / infrastructure]
```

**Isolation:** no network; non-root user; all Linux capabilities dropped; read-only root
filesystem; limits on CPU, memory, process count, output size and wall time; the container
is removed after each run. The attempt reaches Python only as a file path in a fixed
argument list. `shell=True` appears nowhere in the code, and tests assert that.

**Test files.** For each attempt, a pytest file is generated with one test function per
stored test:
- *Data-form tests* (hand-written problems) become a call plus a strict equality check, with
  values written via `repr()`, never by pasting text.
- *Body-form tests* (MBPP, HumanEval) are the dataset's own assertions, inserted unchanged,
  because rewriting someone else's assertions can silently change what they check.
- *BigCodeBench* tests are its `unittest` class; each stored test runs exactly one method
  and fails if anything other than one test ran.

**Text from an attempt is never pasted into a test file.** This invariant has its own test.

**Results** come back as one JSON line per test on stdout, tagged with a per-run random
token. The token only prevents accidental collisions with the attempt's own `print`
output; the real check is that the set of reported tests must exactly match the problem's
declared tests, or the result is rejected.

**Failures are classified, not lumped.** A container killed by the host, a Docker failure
or memory pressure is an **infrastructure** result: it's retried serially in a quiet slot,
and it never becomes evidence that the attempt was wrong. A run with more than a configured
number of unmeasured attempts fails rather than training on a dataset with holes.

**Parallelism.** Twelve containers run at once. Running in parallel can starve containers of
CPU and cause false timeouts, so contention is detected and attributed, and affected
attempts are re-run.

## 5. Generation

Generation runs against a **vLLM server**, batched, with the model's revision pinned. The
same server can serve the base model and a LoRA adapter side by side (`--enable-lora`), so
base and DPO answers for a benchmark come from one process on one machine.

Every attempt records its seed, prompt hash, strategy and generation settings. Generation is
**deterministic on one machine but not across machines**: on a second GPU, identical seeds
reproduced 1 of 20 outputs, even with every package version matched, because floating-point
kernel choices differ and one flipped token changes everything after it. So comparisons are
always run within one machine, never against a stored run from another.

## 6. Two hosts

Rented GPU servers run in containers, so they can't run Docker themselves. The pipeline is
split:

| Host | Runs |
|---|---|
| Rented GPU (RTX A6000 / A40, 48 GB) | vLLM generation, DPO training |
| Local machine (RTX 3060, Docker) | sandboxed execution, ranking, pairs, evaluation scoring |

Stages are tagged by host, and sync scripts move run directories between them with hashes
checked on arrival. Training is minutes to an hour; scoring an evaluation's 10,160 answers
takes about ten hours of local CPU.

## 7. Training

DPO with LoRA (bf16) or QLoRA (4-bit) through TRL's `DPOTrainer`, behind **preflight checks**
that refuse to start when:
- the dataset has fewer training pairs than the configured minimum (500);
- more than 5% of examples would be truncated at the maximum length;
- more than 5% of parameters would be trainable (guarding against accidental full
  fine-tuning) or the target layers don't exist;
- the GPU can't fit the configuration.

After training, the trainer, model and optimizer are released, CUDA is synchronised and its
cache cleared, and free memory is **re-measured**, so a temporary low-memory state isn't
mistaken for a hardware limit. All checkpoints are kept: a lower DPO loss isn't known to mean
better code, so evaluation, not the trainer, chooses. The saved adapter is reloaded and
checked before the run is marked complete.

## 8. Evaluation, analysis and orchestration

- **Evaluation** (Stage 10) is described in [Evaluation](evaluation.md).
- **Error analysis** (Stage 11) classifies every benchmark problem as improved, regressed or
  unchanged, sorts every failure into a fixed taxonomy (generation failure, no code
  extracted, syntax error, import error, runtime error, assertion failure, timeout, memory
  error, infrastructure error) by deterministic rules, never by an AI judge, and recommends a next step such as `refine_data` or `adjust_training`. Each
  recommendation carries the evidence behind it, or isn't emitted.
- **Orchestration** (Stage 12) runs a whole experiment from one configuration file as a stage
  graph, with caching, resume and a lineage record. It packages the result, but **never
  promotes a model automatically**.

## 9. Gates that stop the system

| The system refuses to... | Because |
|---|---|
| admit a problem whose reference fails its own tests | the tests or the reference is wrong |
| run imported code outside the sandbox, even if routing fails | imported code is unreviewed |
| count an infrastructure failure as a wrong answer | it would create false training signal |
| train on too few pairs or too much truncation | the run couldn't answer its question |
| evaluate when a training problem appears in the benchmark, or the split file is missing | leakage must fail closed |
| declare improvement on a too-small or too-noisy comparison | it would be `insufficient_evidence` |
| read an engineering check-run as evidence of improvement | it tests the equipment, not the model |
| emit a recommendation without evidence, or promote a model automatically | a person decides |

Several of these fired on the project's own data, including the minimum-pairs gate on the
first 7B run.

## 10. Testing

3,382 automated tests across 174 files (about 45,000 lines):

| Suite | Tests | Needs |
|---|---|---|
| Default | 3,306 | nothing beyond Python |
| Integration | 63 | Docker (sandbox, executor, end-to-end) |
| GPU | 13 | a CUDA GPU |

Tests check artifacts, not just exit codes: schemas, hashes, lineage, split integrity,
deterministic pair selection, trainable-parameter counts, and the sandbox's security
invariants.