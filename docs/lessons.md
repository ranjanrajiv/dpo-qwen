# Lessons

What I'd tell a team starting the same project, in roughly the order it cost me to learn.

## 1. Build the measurement before the thing being measured

Four experiments hoped for effects the benchmark couldn't see. A day of resampling a stored
evaluation would have shown, before any of them ran, that 508 problems resolve about ±2.1
points. **Work out the smallest effect your benchmark can detect in week one**, from the base
model's own results, and don't design experiments below it.

## 2. More samples don't sharpen a benchmark; more problems do

The 10 answers to one problem share its difficulty. Five times the samples narrowed the
interval by 1.3×, not the 2.2× independent noise would give. If you need precision, you need
problems, and good held-out problems are the scarcest resource in the project.

## 3. With a strong model, the bottleneck is problems it sometimes gets wrong

A preference pair needs a problem the model solves *sometimes*. The 7B model solved most
training problems every time, so most produced no pairs at all. Smarter pair selection
didn't help; more attempts per problem, which moved problems into the "sometimes" band, did.
**Measure pair yield as soon as you have data**, before training anything.

## 4. Diagnose before intervening again

After three DPO nulls, the useful experiment wasn't a fourth variation but a diagnostic:
does DPO change how the model ranks its own attempts at all? (It didn't.) Cheap diagnostics
that separate competing explanations beat expensive runs that test one of them.

## 5. Training curves are not results

Healthy-looking loss and reward accuracy came with no benchmark gain; the replicated gain
came with validation reward accuracy at chance. Report diagnostics, but decide on the
held-out benchmark only.

## 6. Write the bar down first, and use honest labels

Pre-registering the hypothesis, metric, minimum effect and maximum regression stopped every
temptation to reinterpret a result after seeing it. The four-verdict vocabulary matters too:
"couldn't tell" (`insufficient_evidence`) is a different finding from "looked and found
nothing" (`no_detectable_difference`). I got this wrong once myself, labelling an
experiment with a 24-point-wide interval as "no difference", and the correction became a rule.

## 7. A benchmark wears out

Every look at a benchmark makes the next result on it less convincing. Count the looks, keep
one benchmark sealed for confirmation, and replicate anything found on a well-used one.

## 8. Same machine, or it doesn't count

Identical seeds on a different GPU reproduced 1 of 20 outputs. Run both arms of a comparison
in one session on one machine, and never design a check that depends on regenerating a past
run elsewhere. That cost $0.30 to learn and saved an experiment built on the opposite
assumption.

## 9. Infrastructure failure is not candidate failure

Under load, containers get killed and attempts time out for reasons that have nothing to do
with the code. If those become "rejected" examples, the model is trained on noise. Classify
failures by cause, retry host-caused ones, and refuse to train when too many attempts went
unmeasured.

## 10. Record everything, including the defaults

Most settings were in the run manifests, but a few came silently from library and
configuration defaults. They didn't change the results, but they could have, unnoticed, after
an upgrade. Write the **resolved** value of every setting into the run record.

## 11. Evaluate what you ship

The measured model was base + LoRA adapter. The published merged model was saved in bf16,
which can't represent most of the adapter's tiny weight changes. The fix is cheap (compare
the two, or re-run the benchmark), but it has to be part of the release checklist.

## 12. Protect the main branch mechanically

After the experiments closed, a bad merge of an artifacts branch silently rolled back 17
code, test and configuration files and broke a module's syntax. It sat unnoticed for weeks,
because nothing ran the test suite on merge. It was fixed by restoring the files and
re-running all 3,382 tests, but the lesson is to make CI block any merge that fails.