"""Data loading, validation, cleaning, feature engineering and preprocessing.

Everything that turns the raw CSV into model-ready data lives here, so the
training script, the recommender and the tests all use identical logic.
"""
from __future__ import annotations

import json
import string
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    AREA_COORDINATES,
    DATA_REPORT_PATH,
    PROCESSED_DATA_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_SIZE,
)

ANY = "Any"
TARGET = "suitable"

# The original nine columns, unchanged in name, order and format.
PROPERTY_COLUMNS = [
    "property_id",
    "user_location",
    "property_location",
    "property_type",
    "bedrooms",
    "bathrooms",
    "price_kes",
    "furnished",
    TARGET,
]
# The renter's stated preferences for that record (the same fields as the app's
# search form). "Any" / 0 means "no preference" / "no minimum".
RENTER_COLUMNS = [
    "max_budget_kes",
    "preferred_location",
    "preferred_property_type",
    "min_bedrooms",
    "min_bathrooms",
    "furnished_preference",
]
REQUIRED_COLUMNS = PROPERTY_COLUMNS + RENTER_COLUMNS

# Features given to the model. `property_id` is deliberately excluded: it is only
# an identifier and would let the model memorise rows. No feature is derived from
# the target, which prevents label leakage.
CATEGORICAL_FEATURES = ["user_location", "property_location", "property_type"]
NUMERIC_FEATURES = [
    "bedrooms",
    "bathrooms",
    "price_kes",
    "is_furnished",       # furnished Yes/No -> 1/0
    "same_area",          # renter's current area == property's area
    "price_per_bedroom",  # rent / bedrooms (a studio counts as one room)
    "total_rooms",        # bedrooms + bathrooms
    "distance_km",        # straight-line distance between the two area centres
    "price_to_budget",    # rent / renter's maximum budget
    "location_match",     # 1 if the renter has no preferred area or this is it
    "type_match",         # 1 if no preferred type or this is it
    "furnished_match",    # 1 if no furnishing preference or it is met
    "bedroom_surplus",    # bedrooms - renter's minimum (negative = too few)
    "bathroom_surplus",   # bathrooms - renter's minimum
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

_YES = {"yes", "y", "true", "1"}
_NO = {"no", "n", "false", "0"}


class DataValidationError(ValueError):
    """Raised when the dataset is missing, unreadable or structurally wrong."""


# --------------------------------------------------------------------------- #
# Loading and validation
# --------------------------------------------------------------------------- #
def load_raw_data(path: str | Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV and check that the expected columns exist."""
    path = Path(path)
    if not path.exists():
        raise DataValidationError(f"Dataset file not found: {path}")
    try:
        df = pd.read_csv(path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise DataValidationError(f"Could not read {path.name}: {exc}") from exc
    validate_columns(df)
    return df


def validate_columns(df: pd.DataFrame) -> None:
    """Raise a readable error if required columns are missing or the data is empty."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Dataset is missing required column(s): {', '.join(missing)}")
    if df.empty:
        raise DataValidationError("Dataset contains no records.")


# --------------------------------------------------------------------------- #
# Profiling (used to document data quality in the README)
# --------------------------------------------------------------------------- #
def profile_dataset(df: pd.DataFrame) -> dict:
    """Summarise the raw data: size, dtypes, missing values, duplicates, distributions."""
    props = df.drop_duplicates("property_id")
    return {
        "n_records": int(len(df)),
        "n_unique_property_ids": int(df["property_id"].nunique()),
        "properties_in_multiple_records": int((df["property_id"].value_counts() > 1).sum()),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(n) for c, n in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_rows_ignoring_id": int(df.drop(columns="property_id").duplicated().sum()),
        "property_type_counts": props["property_type"].value_counts().to_dict(),
        "bedroom_counts": {int(k): int(v) for k, v in props["bedrooms"].value_counts().sort_index().items()},
        "property_location_counts": props["property_location"].value_counts().to_dict(),
        "user_location_counts": df["user_location"].value_counts().to_dict(),
        "price_kes_summary": {
            k: float(v) for k, v in props["price_kes"].describe().round(0).items()
        },
        "median_price_by_location": {
            k: float(v) for k, v in props.groupby("property_location")["price_kes"].median()
            .sort_values(ascending=False).items()
        },
        "target_counts": df[TARGET].value_counts().to_dict(),
        "target_positive_rate": float((df[TARGET].astype(str).str.lower() == "yes").mean()),
    }


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def _normalise_yes_no(series: pd.Series) -> pd.Series:
    """Map Yes/No-like values to exactly 'Yes' / 'No'; anything else becomes missing."""
    lowered = series.astype("object").map(lambda v: str(v).strip().lower() if pd.notna(v) else None)
    return lowered.map(lambda v: "Yes" if v in _YES else ("No" if v in _NO else None))


def _tidy_text(series: pd.Series) -> pd.Series:
    """Collapse whitespace and capitalise each word ("south  b" -> "South B",
    "lang'ata" -> "Lang'ata"). Missing stays missing."""
    return series.astype("object").map(
        lambda v: string.capwords(" ".join(str(v).split())) if pd.notna(v) and str(v).strip() else None
    )


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return (cleaned dataframe, report of what was changed or removed).

    Policy:
    * text columns are stripped and tidied (no spelling "fixes" beyond case/whitespace);
    * a missing renter preference means "no preference" ("Any" / minimum 0);
    * exact duplicate rows are removed;
    * rows we cannot train on or recommend are dropped: no target, no price, no
      budget, no property id/location, impossible counts or prices, or an
      unrecognised furnishing preference;
    * other gaps (e.g. a missing user_location) are kept and imputed inside the
      scikit-learn pipeline, so the same rule applies at prediction time.
    """
    validate_columns(df)
    report = {"rows_in": int(len(df))}
    out = df[REQUIRED_COLUMNS].copy()

    for col in ["user_location", "property_location", "property_type",
                "preferred_location", "preferred_property_type"]:
        out[col] = _tidy_text(out[col])
    for col in ["furnished", TARGET]:
        out[col] = _normalise_yes_no(out[col])
    for col in ["property_id", "bedrooms", "bathrooms", "price_kes",
                "max_budget_kes", "min_bedrooms", "min_bathrooms"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # A missing preference is treated as "no preference", matching the app's "Any" option.
    out["preferred_location"] = out["preferred_location"].fillna(ANY)
    out["preferred_property_type"] = out["preferred_property_type"].fillna(ANY)
    out["min_bedrooms"] = out["min_bedrooms"].fillna(0)
    out["min_bathrooms"] = out["min_bathrooms"].fillna(0)
    pref = out["furnished_preference"].astype("object").map(
        lambda v: str(v).strip().title() if pd.notna(v) and str(v).strip() else ANY)
    # Unrecognised values become NaN so the row is rejected below, not guessed at.
    out["furnished_preference"] = pref.where(pref.isin([ANY, "Yes", "No"]))

    before = len(out)
    out = out.drop_duplicates()
    report["exact_duplicates_removed"] = int(before - len(out))

    bad = (
        out[TARGET].isna()
        | out["property_id"].isna()
        | out["property_location"].isna()
        | out["price_kes"].isna()
        | (out["price_kes"] <= 0)
        | out["max_budget_kes"].isna()
        | (out["max_budget_kes"] <= 0)
        | out["bedrooms"].isna()
        | (out["bedrooms"] < 0)
        | out["bathrooms"].isna()
        | (out["bathrooms"] < 0)
        | (out["min_bedrooms"] < 0)
        | (out["min_bathrooms"] < 0)
        | out["furnished_preference"].isna()
    )
    report["invalid_rows_removed"] = int(bad.sum())
    out = out[~bad].copy()

    for col in ["property_id", "bedrooms", "bathrooms", "price_kes",
                "max_budget_kes", "min_bedrooms", "min_bathrooms"]:
        out[col] = out[col].astype(int)

    report["rows_out"] = int(len(out))
    report["missing_values_remaining"] = {c: int(n) for c, n in out.isna().sum().items() if n}
    if out.empty:
        raise DataValidationError("No valid records remain after cleaning.")
    return out.reset_index(drop=True), report


# --------------------------------------------------------------------------- #
# Feature engineering
# --------------------------------------------------------------------------- #
def distance_km(from_area: pd.Series, to_area: pd.Series) -> pd.Series:
    """Straight-line (haversine) distance between area centres; NaN for an unknown area."""
    coords = pd.DataFrame(AREA_COORDINATES, index=["lat", "lon"]).T
    a = np.radians(coords.reindex(from_area.to_numpy()).to_numpy(dtype=float))
    b = np.radians(coords.reindex(to_area.to_numpy()).to_numpy(dtype=float))
    dlat, dlon = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
    h = np.sin(dlat / 2) ** 2 + np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin(dlon / 2) ** 2
    return pd.Series(2 * 6371.0 * np.arcsin(np.sqrt(h)), index=from_area.index)


def _matches(preference: pd.Series, actual: pd.Series) -> pd.Series:
    """1 if there is no preference ("Any"/missing) or the actual value equals it."""
    return (preference.isna() | (preference == ANY) | (preference == actual)).astype(int)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the engineered model features. Works for training data and for the
    one-row-per-candidate frames the recommender builds. Uses only property
    attributes and renter preferences, never the target. Missing values become
    NaN (imputed later by the pipeline) rather than raising."""
    out = df.copy()
    budget = pd.to_numeric(out["max_budget_kes"], errors="coerce")
    out["is_furnished"] = out["furnished"].map({"Yes": 1.0, "No": 0.0})
    out["same_area"] = (out["user_location"] == out["property_location"]).astype(int)
    # A studio has 0 bedrooms; counting it as one room avoids division by zero.
    out["price_per_bedroom"] = out["price_kes"] / out["bedrooms"].clip(lower=1)
    out["total_rooms"] = out["bedrooms"] + out["bathrooms"]
    out["distance_km"] = distance_km(out["user_location"], out["property_location"])
    # A missing or non-positive budget yields NaN (imputed later) instead of inf.
    out["price_to_budget"] = out["price_kes"] / budget.where(budget > 0)
    out["location_match"] = _matches(out["preferred_location"], out["property_location"])
    out["type_match"] = _matches(out["preferred_property_type"], out["property_type"])
    out["furnished_match"] = _matches(out["furnished_preference"], out["furnished"])
    out["bedroom_surplus"] = out["bedrooms"] - out["min_bedrooms"].fillna(0)
    out["bathroom_surplus"] = out["bathrooms"] - out["min_bathrooms"].fillna(0)
    return out


def get_target(df: pd.DataFrame) -> pd.Series:
    """Target as 1 (suitable = Yes) / 0 (suitable = No)."""
    return (df[TARGET] == "Yes").astype(int)


def prepare_data(raw_path: str | Path = RAW_DATA_PATH) -> tuple[pd.DataFrame, dict]:
    """Load -> clean -> engineer features. Returns (model-ready frame, cleaning report)."""
    raw = load_raw_data(raw_path)
    clean, report = clean_data(raw)
    return add_features(clean), report


def save_processed(df: pd.DataFrame, report: dict, raw_profile: dict) -> None:
    """Write the cleaned data and the data-quality report to data/processed/."""
    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    DATA_REPORT_PATH.write_text(
        json.dumps({"raw_profile": raw_profile, "cleaning": report}, indent=2, default=str),
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# Preprocessing and splitting
# --------------------------------------------------------------------------- #
def build_preprocessor() -> ColumnTransformer:
    """Scikit-learn preprocessing: impute + scale numbers, impute + one-hot categories.

    Scaling matters for Logistic Regression; tree models are unaffected by it.
    handle_unknown="ignore" means a category never seen in training (for example
    a new location) does not crash prediction; it is encoded as all zeros.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, NUMERIC_FEATURES),
        ("cat", categorical, CATEGORICAL_FEATURES),
    ])


def property_level_split(
    df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split so that no property_id appears in both train and test (prevents leakage).

    The split is made over unique properties (stratified on the label of each
    property's first record), then every record follows its property.
    """
    props = df.drop_duplicates("property_id")[["property_id", TARGET]]
    train_ids, test_ids = train_test_split(
        props["property_id"], test_size=test_size, random_state=seed, stratify=props[TARGET]
    )
    train = df[df["property_id"].isin(train_ids)].reset_index(drop=True)
    test = df[df["property_id"].isin(test_ids)].reset_index(drop=True)
    assert set(train["property_id"]).isdisjoint(test["property_id"])
    return train, test
