# Choosing a threshold

The model does not output "churn" or "not churn". It outputs a probability
between 0 and 1. Something has to decide where to draw the line, and that
something is you, not the model.

The default is 0.5, which feels neutral and is not. It is a choice, and
usually the wrong one.

## What the line actually costs

Run `python ml/evaluate.py` and you get this table. These are real numbers
from the test set of 1,409 customers, 374 of whom churned.

| threshold | caught | missed | false alarms | precision | recall |
|---:|---:|---:|---:|---:|---:|
| 0.2 | 360 | 14 | 566 | 38.9% | 96.3% |
| 0.3 | 347 | 27 | 460 | 43.0% | 92.8% |
| 0.4 | 324 | 50 | 371 | 46.6% | 86.6% |
| 0.5 | 293 | 81 | 288 | 50.4% | 78.3% |
| 0.6 | 264 | 110 | 225 | 54.0% | 70.6% |
| 0.7 | 225 | 149 | 149 | 60.2% | 60.2% |
| 0.8 | 149 | 225 | 61 | 71.0% | 39.8% |

There is no correct row in that table.

At 0.2 you catch almost everyone who was going to leave, and you also pester
566 people who were perfectly happy. At 0.8 you barely bother anyone, and 225
customers walk out of the door unnoticed.

## How to actually decide

Put numbers on the two mistakes.

Suppose keeping a customer is worth 500, and a retention call costs 20.

* Missing a churner costs you 500.
* A false alarm costs you 20.

At 0.2: 14 missed is 7,000 lost, 566 calls is 11,320 spent. Total 18,320.
At 0.5: 81 missed is 40,500 lost, 288 calls is 5,760 spent. Total 46,260.

On those numbers the aggressive threshold wins comfortably, and the "neutral"
0.5 costs you two and a half times as much.

Now make the retention call cost 200 instead of 20, and the answer flips:
0.5 becomes the cheapest at 98,100 and 0.2 the most expensive but one at
120,200. Same model, same predictions, opposite decision. Neither threshold
is right in the abstract.

**This is the point.** A model is a number generator. Turning numbers into
decisions needs someone who knows what the business loses either way, and
that conversation is the job.

## Changing it here

```
CHURN_THRESHOLD=0.3 uvicorn app.main:app --reload --port 8000
```

`/api/health` reports the threshold in use, so you can confirm rather than
assume.

Note that the ROC AUC does not change when you move the threshold. It
measures how well the model ranks customers by risk, across every possible
threshold at once. That is why it is the fairer number for comparing two
models, and why accuracy is not.
