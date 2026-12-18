"""Loading and cleaning the churn data.

One place for this, so the notebook, the training script and the API all
clean the data the same way. If cleaning lives in three files it will
quietly become three different cleanings, and the model will be served
data that does not look like the data it learned from.
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "telco-churn.csv"

# Public copy of the dataset, so nothing here needs a Kaggle account.
URL = ("https://raw.githubusercontent.com/Shaik-36/aiml-internship-week3/"
       "main/data/telco-churn.csv")

TARGET = "Churn"
DROP = ["customerID"]          # an id tells you nothing about churning


def load(path=None) -> pd.DataFrame:
    """Read the csv. Pass a url or a path, or leave it to find the local copy."""
    return pd.read_csv(path or (DATA if DATA.exists() else URL))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix the one thing that is genuinely wrong with this dataset.

    TotalCharges arrives as text, because 11 rows hold a single space
    instead of a number. Those 11 are not corrupt. Every one of them is a
    customer whose tenure is 0: they signed up and have not been billed
    yet, so there is no total to report.

    Dropping them loses real customers. Filling them with the average
    invents money that was never charged. 0 is what actually happened.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    return df


def split_xy(df: pd.DataFrame):
    """Separate the answer from everything else."""
    y = (df[TARGET] == "Yes").astype(int)
    x = df.drop(columns=[TARGET] + [c for c in DROP if c in df.columns])
    return x, y


def feature_names(x: pd.DataFrame):
    """Which columns are numbers and which are categories.

    They need different treatment, so the pipeline has to be told apart.
    """
    numeric = x.select_dtypes(include=["int64", "float64", "int32", "float32"]).columns.tolist()
    categorical = [c for c in x.columns if c not in numeric]
    return numeric, categorical
