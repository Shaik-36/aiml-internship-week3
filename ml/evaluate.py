"""Measure the model honestly, and compare it to doing nothing.

    python ml/evaluate.py                 the saved model
    python ml/evaluate.py --threshold 0.6 move the line and see what changes

A model is not good or bad on its own. It is good or bad at a job, and
this dataset makes that unusually clear: the two models here disagree
about which one is better depending on which number you look at.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (confusion_matrix, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ml.data import clean, load, split_xy  # noqa: E402
from ml.train import MODEL_PATH, SEED  # noqa: E402


def main(threshold=0.5):
    if not MODEL_PATH.exists():
        print("No model found. Run python ml/train.py first.")
        raise SystemExit(1)

    pipe = joblib.load(MODEL_PATH)
    x, y = split_xy(clean(load()))
    _, x_test, _, y_test = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y)

    probability = pipe.predict_proba(x_test)[:, 1]
    predicted = (probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, predicted).ravel()
    naive = (y_test == 0).mean()

    print(f"\n  threshold {threshold}")
    print(f"  {'=' * 58}")
    print(f"  accuracy          {(tp + tn) / len(y_test):.1%}")
    print(f"  predicting No     {naive:.1%}   <- beat this or go home")
    print(f"  precision         {precision_score(y_test, predicted, zero_division=0):.1%}")
    print(f"  recall            {recall_score(y_test, predicted, zero_division=0):.1%}")
    print(f"  roc auc           {roc_auc_score(y_test, probability):.3f}   (threshold does not change this)")
    print(f"\n  caught {tp} churners, missed {fn}, false alarms {fp}")

    print(f"\n  moving the threshold")
    print(f"  {'=' * 58}")
    print(f"  {'threshold':>10} {'caught':>8} {'missed':>8} {'false alarms':>14} {'precision':>11} {'recall':>8}")
    for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        p = (probability >= t).astype(int)
        tn2, fp2, fn2, tp2 = confusion_matrix(y_test, p).ravel()
        print(f"  {t:>10} {tp2:>8} {fn2:>8} {fp2:>14} "
              f"{precision_score(y_test, p, zero_division=0):>10.1%} "
              f"{recall_score(y_test, p, zero_division=0):>7.1%}")

    print("\n  There is no correct row in that table. There is only the row")
    print("  that matches what it costs you to miss a churner, against what")
    print("  it costs you to chase someone who was never leaving.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--threshold", type=float, default=0.5)
    main(p.parse_args().threshold)
