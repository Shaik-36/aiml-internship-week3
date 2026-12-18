"""Train the churn model and save it.

    python ml/train.py                 logistic regression, the default
    python ml/train.py --model forest  random forest instead
    python ml/train.py --tune          search for better settings

Saves to ml/model.joblib. That one file holds the cleaning, the encoding
and the model together, so whatever loads it later cannot accidentally
prepare the data differently from the way it was trained.
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.data import clean, feature_names, load, split_xy  # noqa: E402

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "model.joblib"
METRICS_PATH = HERE / "metrics.json"
SEED = 42


def build_pipeline(kind: str = "logistic") -> Pipeline:
    """Cleaning, encoding and the model, as one object.

    OneHotEncoder turns "Contract = Two year" into columns of 0 and 1,
    because a model cannot multiply the word "Two year" by anything.
    handle_unknown="ignore" means a category it never saw at training time
    does not crash the API later, which is a real thing that happens.
    """
    numeric, categorical = feature_names(split_xy(clean(load()))[0])

    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])

    if kind == "forest":
        model = RandomForestClassifier(
            n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
    else:
        # class_weight balanced: the data is 73 percent "No", and without
        # this the model learns that saying "No" is usually safe.
        model = LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=SEED)

    return Pipeline([("prepare", pre), ("model", model)])


def main(kind="logistic", tune=False, quiet=False):
    df = clean(load())
    x, y = split_xy(df)

    # stratify keeps the same share of churners in both halves. Without it
    # the test set can end up with a different churn rate from the training
    # set, and then the score is measuring luck.
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y)

    pipe = build_pipeline(kind)

    if tune:
        grid = ({"model__C": [0.01, 0.1, 1.0, 10.0]} if kind == "logistic"
                else {"model__max_depth": [8, 12, None],
                      "model__min_samples_leaf": [1, 3, 10]})
        # scoring on recall: missing a churner costs more than a false alarm
        search = GridSearchCV(pipe, grid, cv=5, scoring="recall", n_jobs=-1)
        search.fit(x_train, y_train)
        pipe = search.best_estimator_
        best = search.best_params_
    else:
        pipe.fit(x_train, y_train)
        best = None

    predicted = pipe.predict(x_test)
    probability = pipe.predict_proba(x_test)[:, 1]

    # The number to beat. Predicting "nobody churns" scores this, and it is
    # a completely useless model.
    naive = float((y_test == 0).mean())

    metrics = {
        "model": kind,
        "tuned": bool(tune),
        "best_params": best,
        "rows": int(len(df)),
        "test_rows": int(len(y_test)),
        "churn_rate": round(float(y.mean()), 4),
        "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "accuracy_of_predicting_no_for_everyone": round(naive, 4),
        "precision": round(float(precision_score(y_test, predicted)), 4),
        "recall": round(float(recall_score(y_test, predicted)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probability)), 4),
        "confusion_matrix": confusion_matrix(y_test, predicted).tolist(),
    }

    joblib.dump(pipe, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n")

    if not quiet:
        print(f"\n  model            {kind}{'  (tuned)' if tune else ''}")
        if best:
            print(f"  best params      {best}")
        print(f"  trained on       {len(y_train)} rows, tested on {len(y_test)}")
        print(f"\n  accuracy         {metrics['accuracy']:.1%}")
        print(f"  saying No always {naive:.1%}   <- the number to beat")
        print(f"  precision        {metrics['precision']:.1%}   of those we flagged, this many really churned")
        print(f"  recall           {metrics['recall']:.1%}   of those who really churned, we caught this many")
        print(f"  roc auc          {metrics['roc_auc']:.3f}")
        tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
        print(f"\n  caught {tp} churners, missed {fn}")
        print(f"  false alarms {fp}, correctly left alone {tn}")
        print(f"\n  saved {MODEL_PATH.name} and {METRICS_PATH.name}")
        print(classification_report(y_test, predicted,
                                    target_names=["stayed", "churned"]))
    return metrics


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="logistic", choices=["logistic", "forest"])
    p.add_argument("--tune", action="store_true")
    a = p.parse_args()
    main(a.model, a.tune)
