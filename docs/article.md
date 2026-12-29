# Teaching a Code Model by Running Its Code

*How four failed experiments, one diagnosis and one change made a 7B code model 3 points
better at Python, and why I still can't say how general that is.*

## The idea

Code models learn what code looks like. Whether it *runs* is a different question, and it's
one a computer can answer for free: run the code against tests.

So the plan was simple. Give `Qwen2.5-Coder-7B-Instruct` a Python problem and let it write
several attempts. Run every attempt against the problem's tests inside a locked-down
container. Pair an attempt that passed with one that failed, and fine-tune the model with
Direct Preference Optimization (DPO) to prefer the first. No human labels, no AI judge:
correctness decided by execution.

Then measure it on 508 problems it never trained on, against the unchanged model, with the
same problems, seeds and settings for both.

## Building the machine

The pipeline has twelve stages, from importing problems to packaging a model, and grew to
about 59,000 lines of Python with 3,382 tests. Three parts mattered most.

**The sandbox.** The model's code is untrusted, so it runs only in a container with no
network, no privileges, a read-only filesystem and hard limits on CPU, memory, processes and
time. Under load, containers also fail for reasons unrelated to the code, so every failure
is classified by cause. A container the host killed isn't a wrong answer, and must never
become a "rejected" training example.

**Lineage.** Every artifact is hashed and versioned, so any training pair can be traced to
the exact problem, attempt and test run behind it, and any result to the exact data and
settings that produced it.

**Refusal.** When a result can't be trusted, the system stops: too few training pairs, a
benchmark problem leaking into training, a comparison too noisy to support a verdict. These
gates fired on real data more than once.

GPUs were rented by the hour, and rented GPU servers can't run Docker, so generation and
training ran on the rented machine and every attempt was executed on a local one. An
evaluation means 10,160 answers to run, about ten hours of CPU; training D4 took 41 minutes.

## Four nulls

The first 7B run gained +0.5 points. A smarter way of choosing pairs gave −0.1. A stricter
policy, +0.1. Supervised fine-tuning instead of DPO, −1.5.

It would have been easy to keep turning knobs. Instead, two measurements changed the
direction.

**The first:** the model solved 68% of training problems on every attempt. Problems the model
always solves, or never solves, produce no pairs, because every attempt scores the same. The
7B run trained on about 400 pairs. A smarter selection rule can't help when there's almost
nothing to select from.

**The second:** I resampled a stored evaluation to see how precise the benchmark actually was.
With 508 problems, it can resolve about **±2.1 points**, and adding samples per problem barely
helps; only more problems would. Every experiment so far had hoped for effects at or below
that. They hadn't failed. They couldn't have succeeded.

## One change

That pointed to a single, testable hypothesis: **DPO isn't failing; it's starved.**

A problem gives pairs only if the model sometimes solves it. With 5 attempts, a problem the
model solves 90% of the time usually looks "always solved". With 20, it's much more likely to
show a failure. So D4 changed exactly one thing, **5 → 20 attempts per problem**, and held
everything else.

Before running it, I wrote down the bar (at least +2.5 points, with the interval above zero)
and a stop rule (fewer than 900 pairs would mean the intervention hadn't happened).

The number of problems able to give a pair rose from 143 to 229, and training records from
545 to 1,047. The result:

**pass@1: 41.9% → 45.2%, +3.35 points, 95% interval +1.55 to +5.35.**

The previous adapter, re-measured alongside it, scored +0.24.

## Trying to break it

The benchmark had been used for eight earlier evaluations, so a good result on it was a
reason to suspect luck. Three checks followed.

- **Noise floor:** scoring the same base model twice moved pass@1 by 0.04 points.
- **A new training seed:** +3.31 points, within 0.10 of the original.
- **A different benchmark** (120 MBPP and HumanEval problems): +1.42 points, with an interval
  from −1.25 to +4.58. Consistent with a gain, and with none: 120 problems are too few to
  tell, as predicted before running it.

So the gain is real and repeatable on its benchmark, about 80 times the noise floor. Whether
it carries to other kinds of problems is **not established**: the only route was writing
about 400 new problems, and I stopped there.

## What it changed in the model

The gain is largest at pass@1 (+3.3) and smaller at pass@10 (+2.2). DPO mostly made the model
**right more consistently** on problems it could already sometimes solve, rather than teaching
it to solve new ones. That fits the mechanism: every pair came from a problem the model
sometimes got right.

The training metrics didn't predict any of this. Earlier runs had healthy-looking training
curves and no gain; D4's reward accuracy on held-out pairs stayed at chance while its benchmark
gain replicated.

## What I'd take away

- **Measure your measurement first.** Know the smallest effect your benchmark can see before
  designing anything that needs to see it.
- **For a strong model, the scarce resource is problems it sometimes fails.** Count them
  before training.
- **Diagnose before you tweak.** The best experiments here were the cheap ones that separated
  explanations.
- **Write the bar down first, and label "couldn't tell" honestly.** It's a different result
  from "no effect".
- **Evaluate exactly what you ship.**