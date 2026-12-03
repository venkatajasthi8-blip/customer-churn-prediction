import pandas as pd


def make_splits(df, time_col, test_months, val_months, n_folds, gap_days):
    times = df[time_col]
    gap = pd.Timedelta(days=gap_days)

    # the last few months are the test set and stay untouched until the very end
    test_start = times.max() - pd.DateOffset(months=test_months)

    # walk-forward folds, oldest first
    folds = []
    for i in range(n_folds, 0, -1):
        val_end = test_start - pd.DateOffset(months=val_months * (i - 1))
        val_start = val_end - pd.DateOffset(months=val_months)

        train_idx = df.index[times <= val_start - gap]
        val_idx = df.index[(times > val_start) & (times <= val_end)]

        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError("A fold is empty. Try fewer folds or a shorter horizon/gap.")
        folds.append((train_idx, val_idx))

    # final split: same as the last fold, plus the test set
    val_start = test_start - pd.DateOffset(months=val_months)
    final = {
        "train": df.index[times <= val_start - gap],
        "val": df.index[(times > val_start) & (times <= test_start)],
        "test": df.index[times > test_start],
    }
    return folds, final