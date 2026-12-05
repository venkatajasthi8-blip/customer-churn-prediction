
import pandas as pd


def make_splits(df, time_col, test_months, val_months, n_folds, gap_days):
    times = df[time_col]
    gap = pd.Timedelta(days=gap_days)

    # Reserve the final months for the untouched test set.
    test_start = times.max() - pd.DateOffset(months=test_months)

    # Validation periods must finish before the test period,
    # leaving enough time for their future outcomes to be observed.
    validation_end_limit = test_start - gap

    # Create walk-forward validation folds, oldest first.
    folds = []

    for i in range(n_folds, 0, -1):
        val_end = validation_end_limit - pd.DateOffset(
            months=val_months * (i - 1)
        )
        val_start = val_end - pd.DateOffset(months=val_months)

        train_idx = df.index[times <= val_start - gap]
        val_idx = df.index[
            (times > val_start) & (times <= val_end)
        ]

        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError(
                "A fold is empty. Try fewer folds or a shorter horizon/gap."
            )

        folds.append((train_idx, val_idx))

    # Final train, validation and test split.
    val_end = validation_end_limit
    val_start = val_end - pd.DateOffset(months=val_months)

    final = {
        "train": df.index[times <= val_start - gap],
        "val": df.index[
            (times > val_start) & (times <= val_end)
        ],
        "test": df.index[times > test_start],
    }

    if any(len(final[name]) == 0 for name in ("train", "val", "test")):
        raise ValueError(
            "The final train, validation or test split is empty. "
            "Try adjusting the split configuration."
        )

    return folds, final
