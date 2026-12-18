# Known issues

Things that are deliberate, and things that are known about.

## Deliberate

**Accuracy is a bad metric here and the project says so loudly.** 26.5 percent
of customers churned, so predicting "No" for everybody scores 73.5 percent.
The logistic model scores 73.8 percent. If you report accuracy alone you have
reported almost nothing.

**`class_weight="balanced"` is on by default.** Without it the model learns
that guessing "No" is usually safe, and recall collapses. Turn it off and
watch what happens, it is instructive.

**The threshold is 0.5 and that is not a considered choice.** It is the
default. `docs/choosing-a-threshold.md` works through what picking it
properly looks like.

**`TotalCharges` has 11 blanks.** Not a data error to be silently fixed.
Every one is a customer with tenure 0, and working out why is step 3.

## Known, not deliberate

**7,043 rows is small.** Differences of a point or two between models are
inside the noise. Two models a point apart are not meaningfully different and
should not be described as if they are.

**The split is fixed at `random_state=42`.** Good for reproducibility, and it
also means every score is one draw. A model that looks better on this split
might not be on another. Proper practice is cross validation, which the
tuning path uses and the plain training path does not.

**No monitoring exists.** The API makes predictions and forgets them. You
cannot tell whether it is still accurate next month, because nothing records
what it predicted or what actually happened. Option D is about that gap.

**The model has no idea when it is out of its depth.** Send it a customer
unlike anything in the training data and it returns a confident number
anyway. `handle_unknown="ignore"` stops unseen categories crashing it, which
is good for uptime and hides the problem.

**Nothing here is personal data**, but the shape of it is. If this were real
customers, the dataset, the model file and the logs would each need thinking
about. Worth noticing now, because the habit transfers.
