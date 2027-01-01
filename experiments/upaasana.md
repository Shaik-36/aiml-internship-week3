# Upaasana, Option B

## What I changed

Removed `class_weight="balanced"` from LogisticRegression in
`build_pipeline`. I wanted to see how the model behaved without
giving extra weight to the less common churn class.

## Before

Original Logistic Regression, with class_weight="balanced",
SEED=42.

- Accuracy: 73.8%
- Precision: 50.4%
- Recall: 78.3%
- ROC AUC: 0.842
- Churners caught: 293
- Churners missed: 81
- False alarms: 288

## After

Logistic Regression without class_weight="balanced",
SEED=42.

- Accuracy: 80.5%
- Precision: 65.7%
- Recall: 55.9%
- ROC AUC: 0.842
- Churners caught: 209
- Churners missed: 165
- False alarms: 109

## Is it real?

I changed the random seed from 42 to 123 and repeated the
experiment without changing anything else.

With seed 123, accuracy was 79.6%, precision was 64.3%,
recall was 52.4%, and ROC AUC was 0.845. The model caught
196 churners, missed 178, and produced 109 false alarms.

The results were reasonably close across both seeds, so the
accuracy improvement does not appear to be caused only by
one lucky split.

However, the higher accuracy comes with a serious trade-off:
the model misses more customers who actually churn. I would
consider the balanced model if catching as many churners as
possible is the business priority.

## What I could not explain

Why did ROC AUC remain almost unchanged even though accuracy,
precision, and recall changed considerably?

## Which model would I deploy?

I would initially choose the balanced Logistic Regression model
if identifying as many churners as possible is the priority.
It caught 293 churners and missed 81, compared with 209 caught
and 165 missed by my modified model. The modified model creates
fewer false alarms, so the final choice depends on the business
cost of contacting customers unnecessarily versus losing them.

## Setup issues

I did not encounter a blocking setup issue. All dependencies
installed successfully. The test suite showed two dependency
deprecation warnings, but all 20 tests passed.

### Issue encountered

I did not encounter a major environment setup error.
However, during data inspection, I found 11 blank values
in the TotalCharges column. I investigated these records
and found that all 11 customers had zero tenure and had
not churned. The cleaning code converted the blank values
to missing values and filled them with 0.0 so that these
records could be retained for training.
