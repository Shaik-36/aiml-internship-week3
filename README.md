# Churn Prediction

A machine learning project end to end. Take a real dataset, clean it, train
a model, measure it honestly, and put it behind an API that something else
can call.

The dataset is 7,043 telecom customers. For each one you know what they pay,
what they subscribe to, how long they have been a customer, and whether they
left. The job is to predict who leaves next.

```
data/           the dataset, committed so nothing needs a Kaggle account
ml/data.py      loading and cleaning, in one place
ml/train.py     trains the model and saves it
ml/evaluate.py  measures it, and shows what moving the threshold costs
backend/        a FastAPI app that serves the saved model
backend/tests/  17 tests
notebook/       the whole thing in Colab, for Option A
docs/           how to run it, and what the numbers mean
```

## The one number you should know first

**26.5%** of these customers churned.

So a model that predicts "nobody ever churns" is right **73.5%** of the time.
It is also completely useless. Any accuracy you report has to be compared
against that number, and on this dataset accuracy is close to meaningless on
its own. That is not a quirk of this exercise. It is what most real datasets
look like.

## Running it

Python 3.11 or newer.

```
git clone https://github.com/Shaik-36/aiml-internship-week3
cd aiml-internship-week3
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python ml/train.py            # trains and saves ml/model.joblib
python ml/evaluate.py         # measures it

cd backend && uvicorn app.main:app --reload --port 8000
```

Then open http://localhost:8000/docs for the interactive API.

Option A does all of this in Colab with nothing installed. See the notebook.

## What training prints

```
  accuracy         73.8%
  saying No always 73.5%   <- the number to beat
  precision        50.4%   of those we flagged, this many really churned
  recall           78.3%   of those who really churned, we caught this many
  roc auc          0.842

  caught 293 churners, missed 81
  false alarms 288, correctly left alone 747
```

Read that twice. The accuracy is barely above doing nothing, and the model is
still genuinely useful. Both of those are true at once, and understanding why
is most of what this week is about.

## Two models, and a trap

```
python ml/train.py                  logistic regression
python ml/train.py --model forest   random forest
```

| | accuracy | precision | recall | caught | missed |
|---|---:|---:|---:|---:|---:|
| predict No for everyone | 73.5% | n/a | 0% | 0 | 374 |
| logistic regression | 73.8% | 50.4% | 78.3% | 293 | 81 |
| random forest | **79.9%** | 65.5% | 51.3% | 192 | **182** |

The random forest has the best accuracy by six points. It also misses more
than twice as many churners. If you choose your model by accuracy you choose
the one that is worse at the actual job.

"Which model is better" is not a question that has an answer. "Better at
what, and what does being wrong cost us" does.

## Predicting

```
curl -X POST http://localhost:8000/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No",
       "tenure":1,"PhoneService":"No","MultipleLines":"No phone service",
       "InternetService":"DSL","OnlineSecurity":"No","OnlineBackup":"Yes",
       "DeviceProtection":"No","TechSupport":"No","StreamingTV":"No",
       "StreamingMovies":"No","Contract":"Month-to-month",
       "PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
       "MonthlyCharges":29.85,"TotalCharges":29.85}'
```

```json
{"churn": true, "probability": 0.8064, "threshold": 0.5, "band": "high"}
```

Change `Contract` to `Two year` and `tenure` to 60 and the probability drops
to 0.0833. The model has learned something real about contracts.

## Where the data came from

The Telco Customer Churn dataset, published by IBM as sample data and widely
used for teaching. The copy in `data/` came from IBM's own repository, so
this project needs no Kaggle account and no API token.
