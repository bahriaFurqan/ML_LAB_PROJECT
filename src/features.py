"""Feature engineering + scaling, fitted on TRAINING data only.

Two groups of features:
* current-visit features (22): log OCT volumes, fluid/PED aggregates, demographics
* visit-history features (36): for every visit, information from EARLIER visits of the
  same eye only (previous values, change since previous / first visit, running max,
  visit count, time gaps). No future visits and no VA labels are used, so there is no
  leakage. Because we split by eye ID, each eye's full history lives in one split.

The fitted state is stored as plain Python types so it can be saved inside the model
checkpoint and re-used by test.py and the GUI (identical preprocessing).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _eth_col(e: str) -> str:
    return "eth_" + e.replace(" ", "_")


# ----------------------------------------------------------- current visit
BASE_CONT = [f"log_{c}" for c in C.OCT_COLS] + [
    "log_total_fluid",
    "log_total_PED",
    "fluid_ratio",
    "DaysSinceBaseline",
    "age_ord",
]
BASE_BIN = [
    "has_IRF",
    "has_SRF",
    "has_SHRM",
    "is_first_treated_eye",
    "gender_male",
] + [_eth_col(e) for e in C.ETHNICITIES]

# ----------------------------------------------------------- visit history
HIST_CONT = ["log_visit_idx", "days_since_prev", "days_since_first"]
for _c in C.OCT_COLS:
    HIST_CONT += [f"prev_{_c}", f"d_prev_{_c}", f"d_first_{_c}", f"cummax_{_c}"]
HIST_BIN = ["has_prev"]

FEATURE_NAMES = BASE_CONT + HIST_CONT + BASE_BIN + HIST_BIN  # default (use_history=True)
CONT_FEATURES = BASE_CONT  # current-visit continuous features (used by the EDA notebook)


def history_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-visit features built from earlier visits of the same eye.

    Rows are processed in (ID, DaysSinceBaseline) order but returned in the ORIGINAL
    row order, so they stay aligned with the labels. Same-day scans of one eye are
    ordered by their OCT values, so the result never depends on the input row order.
    """
    order = df.sort_values([C.GROUP, "DaysSinceBaseline"] + C.OCT_COLS, kind="stable").index
    s = df.loc[order]
    ids = s[C.GROUP]
    g_days = s.groupby(ids, sort=False)["DaysSinceBaseline"]

    out = pd.DataFrame(index=s.index)
    visit_idx = s.groupby(ids, sort=False).cumcount()
    out["log_visit_idx"] = np.log1p(visit_idx)
    out["days_since_prev"] = (s["DaysSinceBaseline"] - g_days.shift(1)).fillna(0)
    out["days_since_first"] = s["DaysSinceBaseline"] - g_days.transform("first")
    for c in C.OCT_COLS:
        lc = np.log1p(s[c].astype(float).clip(lower=0))
        grp = lc.groupby(ids, sort=False)
        prev = grp.shift(1)
        out[f"prev_{c}"] = prev.fillna(lc)            # first visit: no history -> itself
        out[f"d_prev_{c}"] = (lc - prev).fillna(0)     # change since previous visit
        out[f"d_first_{c}"] = lc - grp.transform("first")  # change since first visit
        out[f"cummax_{c}"] = grp.cummax()              # worst value seen so far
    out["has_prev"] = (visit_idx > 0).astype(float)
    return out.loc[df.index]


class FeatureProcessor:
    """fit(train_df) -> transform(any_df) -> float32 matrix (n, n_features)."""

    def __init__(self, use_history: bool = True, clip_q: tuple[float, float] = (0.005, 0.995)):
        self.use_history = use_history
        self.clip_q = clip_q
        self.cont_features = BASE_CONT + (HIST_CONT if use_history else [])
        self.bin_features = BASE_BIN + (HIST_BIN if use_history else [])
        self.feature_names = self.cont_features + self.bin_features
        self.fitted = False

    # ------------------------------------------------------------------ helpers
    def _fill(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill the few missing categorical values with the TRAIN-set mode."""
        df = df.copy()
        for col, value in self.modes.items():
            df[col] = df[col].fillna(value)
        return df

    def _engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        oct_ = df[C.OCT_COLS].astype(float).clip(lower=0)

        # 1) log1p: voxel counts are heavily right-skewed with many zeros
        for col in C.OCT_COLS:
            out[f"log_{col}"] = np.log1p(oct_[col])

        # 2) clinically motivated aggregates
        total_fluid = oct_["IRF"] + oct_["SRF"]
        total_ped = oct_[["Drusenoid_PED", "Serous_PED", "Fibrovascular_PED"]].sum(axis=1)
        out["log_total_fluid"] = np.log1p(total_fluid)
        out["log_total_PED"] = np.log1p(total_ped)
        out["fluid_ratio"] = total_fluid / (oct_["Neurosensory"] + 1.0)

        # 3) time on treatment + ordinal age group
        out["DaysSinceBaseline"] = df["DaysSinceBaseline"].astype(float)
        age_fill = C.AGE_ORDER.index(self.modes["grouped_age"])
        out["age_ord"] = (
            df["grouped_age"].map({a: i for i, a in enumerate(C.AGE_ORDER)}).fillna(age_fill)
        ).astype(float)

        # 4) binary flags + one-hot ethnicity
        out["has_IRF"] = (oct_["IRF"] > 0).astype(float)
        out["has_SRF"] = (oct_["SRF"] > 0).astype(float)
        out["has_SHRM"] = (oct_["SHRM"] > 0).astype(float)
        out["is_first_treated_eye"] = (df["Eye"] == df["FirstTreatedEye"]).astype(float)
        out["gender_male"] = (df["Gender"] == "Male").astype(float)
        for e in C.ETHNICITIES:
            out[_eth_col(e)] = (df["grouped_ethnicity"] == e).astype(float)

        # 5) visit history of the same eye
        if self.use_history:
            out = pd.concat([out, history_features(df)], axis=1)

        return out[self.feature_names]

    # --------------------------------------------------------------------- API
    def fit(self, df: pd.DataFrame) -> "FeatureProcessor":
        self.modes = {col: str(df[col].mode(dropna=True).iloc[0]) for col in C.META_COLS}
        feats = self._engineer(self._fill(df))
        cont = feats[self.cont_features]
        lo = cont.quantile(self.clip_q[0])
        hi = cont.quantile(self.clip_q[1])
        clipped = cont.clip(lower=lo, upper=hi, axis=1)
        std = clipped.std(ddof=0).replace(0, 1.0)

        self.lo = [float(v) for v in lo]
        self.hi = [float(v) for v in hi]
        self.mean = [float(v) for v in clipped.mean()]
        self.std = [float(v) for v in std]
        # raw statistics used by the GUI (default values + range warnings)
        raw_cols = C.OCT_COLS + ["DaysSinceBaseline"]
        self.raw_median = {c: float(df[c].median()) for c in raw_cols}
        self.raw_p995 = {c: float(df[c].quantile(0.995)) for c in raw_cols}
        self.raw_p005 = {c: float(df[c].quantile(0.005)) for c in raw_cols}
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Rows keep the order of `df`. With history on, pass ALL visits of each eye."""
        if not self.fitted:
            raise RuntimeError("FeatureProcessor must be fitted first.")
        required = C.OCT_COLS + ["DaysSinceBaseline"]
        missing = [c for c in required if c not in df or df[c].isna().any()]
        if missing:
            raise ValueError(f"Missing values in required columns: {missing}")
        feats = self._engineer(self._fill(df))
        cf = self.cont_features
        cont = feats[cf]
        lo, hi = pd.Series(self.lo, index=cf), pd.Series(self.hi, index=cf)
        mean, std = pd.Series(self.mean, index=cf), pd.Series(self.std, index=cf)
        cont = (cont.clip(lower=lo, upper=hi, axis=1) - mean) / std
        out = pd.concat([cont, feats[self.bin_features]], axis=1)[self.feature_names]
        return out.to_numpy(dtype=np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    def engineered_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Unscaled engineered features (handy for EDA)."""
        return self._engineer(self._fill(df))

    # ------------------------------------------------------- (de)serialisation
    def to_dict(self) -> dict:
        return {
            "use_history": self.use_history,
            "clip_q": list(self.clip_q),
            "modes": self.modes,
            "lo": self.lo,
            "hi": self.hi,
            "mean": self.mean,
            "std": self.std,
            "raw_median": self.raw_median,
            "raw_p995": self.raw_p995,
            "raw_p005": self.raw_p005,
            "feature_names": self.feature_names,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureProcessor":
        fp = cls(use_history=d.get("use_history", False), clip_q=tuple(d["clip_q"]))
        for k in ("modes", "lo", "hi", "mean", "std", "raw_median", "raw_p995", "raw_p005"):
            setattr(fp, k, d[k])
        if list(d["feature_names"]) != fp.feature_names:
            raise ValueError("Checkpoint feature list does not match the current code.")
        fp.fitted = True
        return fp
