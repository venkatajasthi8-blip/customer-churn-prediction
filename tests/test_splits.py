import pandas as pd

from churn.splits import make_splits


def test_train_always_ends_before_validation_with_gap():
    days = pd.date_range("2017-01-01", "2018-06-01", freq="D")
    df = pd.DataFrame({"prediction_time": days})

    folds, final = make_splits(df, "prediction_time", 2, 2, 3, 90)

    for train_idx, val_idx in folds:
        last_train = df.loc[train_idx, "prediction_time"].max()
        first_val = df.loc[val_idx, "prediction_time"].min()
        assert first_val - last_train >= pd.Timedelta(days=90)

    last_val = df.loc[final["val"], "prediction_time"].max()
    first_test = df.loc[final["test"], "prediction_time"].min()
    assert first_test > last_val