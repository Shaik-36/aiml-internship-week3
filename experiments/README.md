# Experiments

One file per person. Name it after yourself, lower case, for example
`experiments/priya.md`. Your pull request adds that one file.

The point is not the result. The point is that someone reading it six months
from now can tell whether to believe you.

## The shape to follow

```markdown
# Priya, Option B

## What I changed
Removed class_weight="balanced" from build_pipeline.

## Before
accuracy 73.8%  precision 50.4%  recall 78.3%  roc auc 0.842
caught 293, missed 81

## After
accuracy 79.5%  precision 64.1%  recall 49.7%  roc auc 0.841
caught 186, missed 188

## Is it real?
Accuracy went up almost six points and I would have called that a win if I
had stopped there. Recall fell from 78% to 50%. We now miss 188 leavers
instead of 81, so the model got better at the number I was watching and much
worse at the job.

I reran with random_state=0 and 7 and the pattern held both times, so this is
the change doing it rather than one lucky split.

## What I could not explain
Why roc auc barely moved when everything else did.
```

## The three things that must be in it

1. **Before and after, both.** A single number with nothing to compare it to
   says nothing.
2. **Whether you believe it.** The test set is 1,409 customers, so one percent
   is about fourteen people. If you changed `random_state` and the gain
   disappeared, it was never there. Say if you did not check.
3. **One thing you could not explain.** Not optional, and not a weakness.

A change that did not help, reported clearly, is worth more than a number
that went up for reasons you cannot account for.
