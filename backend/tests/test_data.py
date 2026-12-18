"""Tests for the cleaning. These need no model and no network."""
import pandas as pd

from ml.data import clean, feature_names, load, split_xy


def test_the_dataset_is_the_one_we_expect():
    df = load()
    assert df.shape == (7043, 21)
    assert "Churn" in df.columns


def test_total_charges_arrives_as_text():
    """If this ever starts failing, the source data changed. That matters."""
    raw = load()
    assert raw["TotalCharges"].dtype == object or str(raw["TotalCharges"].dtype) == "str"


def test_cleaning_makes_total_charges_a_number():
    df = clean(load())
    assert pd.api.types.is_numeric_dtype(df["TotalCharges"])


def test_the_eleven_blanks_are_all_brand_new_customers():
    """The reason 0 is the right fill, rather than the mean."""
    df = clean(load())
    zero_charge = df[df["TotalCharges"] == 0]
    assert len(zero_charge) == 11
    assert set(zero_charge["tenure"]) == {0}


def test_cleaning_loses_nobody():
    assert len(clean(load())) == len(load())


def test_the_id_is_not_a_feature():
    x, _ = split_xy(clean(load()))
    assert "customerID" not in x.columns
    assert "Churn" not in x.columns


def test_the_target_is_zero_and_one():
    _, y = split_xy(clean(load()))
    assert set(y.unique()) == {0, 1}


def test_the_classes_are_not_balanced():
    """26 percent. This is why accuracy is a trap on this dataset."""
    _, y = split_xy(clean(load()))
    assert 0.25 < y.mean() < 0.28


def test_numeric_and_categorical_are_split_correctly():
    x, _ = split_xy(clean(load()))
    numeric, categorical = feature_names(x)
    assert set(numeric) == {"SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"}
    assert len(categorical) == 15
