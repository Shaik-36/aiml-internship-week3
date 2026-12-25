# Prediction Monitoring Plan

## 1. What should be recorded for every prediction?

The current prediction logger records:
- UTC timestamp.
- Customer input features.
- Predicted churn probability.
- Decision threshold used.
- Final churn prediction.

The prototype currently records 19 customer input features in a JSONL file. It does not record names, email addresses or telephone numbers.

In production, I would minimise the stored information and use a pseudonymous customer identifier rather than direct personal identifiers. Access to prediction logs would be restricted and retention periods defined.

## 2. How would predictions be connected to actual customer outcomes?

A production system would assign each prediction a unique prediction ID and associate it with a pseudonymous customer ID.

When the customer outcome becomes available, the prediction ID and customer ID would be used to join the original prediction to the actual churn outcome in the customer database.

For example, if a prediction was made in January and the customer left in March, the March outcome could be linked to the January prediction.

This would allow the team to calculate actual precision, recall, false positives and false negatives after outcomes mature.

The current prototype does not yet implement customer IDs or outcome matching. This is a production enhancement.

## 3. How would we distinguish model staleness from a quiet week?

I would monitor prediction volume, input data quality and feature distributions.

A quiet week would show fewer predictions while the incoming data remains consistent with normal patterns.

Model staleness would be suspected if input distributions or prediction patterns changed significantly compared with the training baseline. Once actual outcomes became available, deteriorating precision or recall would provide further evidence.

Monitoring would therefore include:
- Daily prediction volume.
- Missing values and invalid input rates.
- Changes in feature distributions.
- Changes in predicted churn probabilities.
- Performance metrics when actual outcomes become available.

## 4. Who receives alerts, and what should the alert contain?

Alerts would be sent to the Data Science team and the responsible ML engineer.

An alert would contain:
- The issue detected.
- The time it occurred.
- The affected number of predictions.
- The relevant metric and its current value.
- The expected baseline or acceptable range.
- The recommended investigation.

For example, an alert could report a sudden increase in missing input values or a significant change in the distribution of churn probabilities.

## 5. How quickly would changes in customer churn behaviour be detected?

I would monitor input distributions and prediction patterns daily, with a weekly monitoring review.

Actual model performance would be reviewed monthly as customer outcomes became available. Since churn outcomes may take months to mature, this delay must be considered when interpreting performance metrics.

A significant change in customer behaviour would trigger an investigation. The team could then assess whether the model requires retraining or whether the decision threshold needs to change.

## Limitations and future improvements

The current implementation records prediction inputs, probabilities, thresholds and predicted churn decisions in a local JSONL file. It does not yet provide automated alerts, customer outcome matching, drift detection or a monitoring dashboard.

A production implementation would require a secure central logging system, pseudonymous customer identifiers, automated monitoring and a process for reviewing model performance.
