"""Loading, cleaning and patient-level (group) splitting of the AMD dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    """Read the raw CSV. 'NA' / 'NULL' / empty cells become NaN."""
    return pd.read_csv(path, na_values=["NA", "NULL", ""], keep_default_na=True)


def clean(df: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Clean the raw data.

    1. Drop rows without a target label (cannot be used for supervised learning).
    2. Drop rows without OCT segmentation (no scan -> no signal; we do not invent
       8 biomarkers by imputation).
    3. Merge repeated scans of the same eye on the same day with the same label
       (average the voxel counts) - removes near-duplicate rows.
    Categorical gaps (Gender, FirstTreatedEye, grouped_age: ~15 rows) are filled
    later with the TRAINING-set mode inside FeatureProcessor, to avoid leakage.
    """
    log = {"raw_rows": len(df), "raw_ids": df[C.GROUP].nunique()}

    df = df.dropna(subset=[C.TARGET])
    log["after_drop_missing_target"] = len(df)

    df = df.dropna(subset=C.OCT_COLS, how="any")
    log["after_drop_missing_oct"] = len(df)

    keys = [C.GROUP, "DaysSinceBaseline", C.TARGET]
    agg = {c: "mean" for c in C.OCT_COLS}
    agg.update({c: "first" for c in C.META_COLS})  # 'first' skips NaN
    df = df.groupby(keys, as_index=False).agg(agg)
    log["after_merge_same_day_scans"] = len(df)

    df = df[C.RAW_COLS].sort_values([C.GROUP, "DaysSinceBaseline"]).reset_index(drop=True)
    log["final_rows"] = len(df)
    log["final_ids"] = df[C.GROUP].nunique()

    if verbose:
        for k, v in log.items():
            print(f"{k:>30}: {v:,}")
    return df, log


def stratified_group_split(
    df: pd.DataFrame, n_splits: int = 5, seed: int = C.SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split so that every ID (eye) lands in exactly ONE side.

    StratifiedGroupKFold keeps groups intact while trying to keep the class
    distribution similar in both parts. The first fold is used as the held-out
    part, so held-out size ~= 1 / n_splits (5 -> 20 %).
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, hold_idx = next(sgkf.split(df, df[C.TARGET], groups=df[C.GROUP]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[hold_idx].reset_index(drop=True)


def check_no_leakage(a: pd.DataFrame, b: pd.DataFrame, names=("train", "test")) -> None:
    overlap = set(a[C.GROUP]) & set(b[C.GROUP])
    assert not overlap, f"{len(overlap)} IDs appear in both {names[0]} and {names[1]}!"
    print(
        f"No leakage: {a[C.GROUP].nunique():,} {names[0]} IDs and "
        f"{b[C.GROUP].nunique():,} {names[1]} IDs share 0 IDs."
    )


def encode_labels(series: pd.Series) -> np.ndarray:
    """Map class strings -> ordered integers 0..3."""
    y = series.map(C.CLASS_TO_IDX)
    if y.isna().any():
        bad = series[y.isna()].unique()
        raise ValueError(f"Unknown target values: {bad}")
    return y.to_numpy(dtype=np.int64, copy=True)


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[C.TARGET].value_counts().reindex(C.CLASS_NAMES).fillna(0).astype(int)
    return pd.DataFrame({"count": counts, "percent": (100 * counts / counts.sum()).round(2)})
