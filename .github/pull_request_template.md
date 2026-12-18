## What this changes

<!-- One or two sentences. What does the reviewer need to know before reading the diff? -->

## The numbers

<!-- Retrain before you open this, and paste the before and after.
     ml/metrics.json is committed so the reviewer can see the change too. -->

| | before | after |
|---|---:|---:|
| accuracy |  |  |
| precision |  |  |
| recall |  |  |
| roc auc |  |  |

Is that difference real, or is it noise on 1,409 test rows? Say what you think and why.

## How I checked it

<!-- Not "it works". What did you run, and what did it say? -->

- [ ] `python ml/train.py` runs clean
- [ ] `cd backend && python -m pytest` passes
- [ ] I looked at my own diff with `git diff origin/main`
- [ ] No `.env`, no `model.joblib`, no key in the diff

## Working with an assistant

<!-- Honest. This is the part being marked. -->

- Which assistant, and roughly how many attempts:
- One thing it got wrong (quote it):
- How I spotted that:

## Anything you are unsure about

<!-- Say so. It is the most useful part of a review. -->
