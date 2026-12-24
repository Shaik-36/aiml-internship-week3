# Option D – Decide What Being Wrong Is Worth

## 1. Business Decision and Threshold Selection

I recommend a churn prediction threshold of **0.2 (20%)** for the initial retention strategy.

The evaluation dataset contains 1,409 customers, including 374 customers who churned. At a threshold of 0.2, the model identifies 360 churners and misses 14, while generating 566 false alarms. This gives a recall of 96.3% and precision of 38.9%.

I selected this threshold because missing a customer who is likely to leave is assumed to be more expensive than contacting a customer who eventually stays.

## 2. Cost Assumptions and Justification

For the initial calculation, I assumed:

- Cost of losing a customer: £500.
- Cost of a retention call: £20.

At threshold 0.2:

- Missed churners: 14 × £500 = £7,000.
- False alarms: 566 × £20 = £11,320.
- **Total estimated cost: £18,320.**

At threshold 0.5:

- Missed churners: 81 × £500 = £40,500.
- False alarms: 288 × £20 = £5,760.
- **Total estimated cost: £46,260.**

Therefore, threshold 0.2 has the lower estimated cost under these assumptions.

These costs are hypothetical. In a real company, customer lifetime value, revenue and cancellation data would help estimate the cost of losing a customer. Retention campaign budgets, staff salaries and contact expenses would help establish the cost of a retention call.

However, the recommendation could be wrong if retention calls were significantly more expensive. For example, at £200 per call, threshold 0.5 becomes cheaper, with an estimated cost of £98,100 compared with £120,200 at threshold 0.2.

This demonstrates that the threshold is a business decision rather than a universally correct model setting.

## 3. Prediction Logging Implementation

I implemented prediction logging in `backend/app/prediction_logger.py` and integrated it into the FastAPI prediction endpoint in `backend/app/main.py`.

Each prediction is recorded in a JSONL file with:
- UTC timestamp.
- Customer input features.
- Predicted churn probability.
- Decision threshold.
- Predicted churn decision.

The logger was tested independently using `backend/tests/test_prediction_logger.py`. I also tested the live API and confirmed that predictions were successfully written to `backend/predictions.jsonl`.

The log file is excluded from Git because it contains customer prediction records.

The current prototype does not record direct customer identifiers. In production, I would use pseudonymous identifiers and apply access controls and data retention policies.

The complete test suite passed: **18 tests passed**.

## 4. Monitoring Strategy

I designed a monitoring approach covering five areas.

**Prediction records:** Record timestamps, input features, probabilities, thresholds and predicted decisions. Avoid storing unnecessary personal identifiers.

**Actual customer outcomes:** In production, use a unique prediction ID and pseudonymous customer ID to connect predictions with actual churn outcomes when they become available. This enables calculation of precision, recall and classification errors.

**Model staleness:** Monitor daily prediction volume, missing values, input feature distributions and changes in predicted probabilities. A quiet week would show reduced prediction volume without necessarily indicating a change in the underlying data. Significant distribution changes or deteriorating performance would require investigation.

**Alerts:** Notify the Data Science team and responsible ML engineer when data quality, prediction patterns or model performance exceed agreed limits. Alerts should identify the issue, affected records, metric values and recommended investigation.

**Changing customer behaviour:** Review prediction patterns daily and conduct weekly monitoring reviews. Review actual model performance monthly as customer outcomes mature. Changes in customer behaviour should trigger an investigation into whether retraining or threshold adjustment is necessary.

Changes in input patterns would be identified during the next daily monitoring check and investigated during the weekly review. However, changes in actual churn behaviour may take longer to confirm because reliable customer outcomes become available only after a delay.

The current implementation provides local prediction logging, not a complete production monitoring platform. Automated alerts, drift detection and customer outcome matching remain future improvements.

## 5. Limitations and Uncertainties

The recommended threshold depends on hypothetical business costs and the assumption that retention activity can influence customer decisions. Actual customer lifetime value, intervention effectiveness and operational capacity could change the preferred threshold.

One thing I cannot yet fully explain is how to establish statistically defensible drift detection limits for each input feature and determine when a change is significant enough to trigger model retraining. This would require further investigation and validation.
