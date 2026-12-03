"""Data pipeline: loading, validation, cleaning, feature engineering, preprocessing, splits."""
import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    FEATURE_COLUMNS,
    REQUIRED_COLUMNS,
    DataValidationError,
    add_features,
    build_preprocessor,
    clean_data,
    get_target,
    load_raw_data,
    prepare_data,
    profile_dataset,
    property_level_split,
)


def make_df(**overrides):
    """One valid raw record as a DataFrame; keyword arguments override individual fields."""
    row = dict(property_id=1, user_location="Kilimani", property_location="Kilimani",
               property_type="Apartment", bedrooms=2, bathrooms=2, price_kes=75000,
               furnished="Yes", suitable="Yes", max_budget_kes=100000, preferred_location="Any",
               preferred_property_type="Any", min_bedrooms=0, min_bathrooms=0,
               furnished_preference="Any")
    row.update(overrides)
    return pd.DataFrame([row])


# ---- loading and validation ------------------------------------------------
def test_load_real_dataset():
    df = load_raw_data()
    assert list(df.columns) == REQUIRED_COLUMNS
    assert len(df) > 0


def test_missing_file_raises_friendly_error(tmp_path):
    with pytest.raises(DataValidationError, match="not found"):
        load_raw_data(tmp_path / "nope.csv")


def test_missing_column_raises(tmp_path):
    path = tmp_path / "bad.csv"
    make_df().drop(columns="price_kes").to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="price_kes"):
        load_raw_data(path)


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(DataValidationError):
        load_raw_data(path)


def test_profile_reports_basic_facts():
    profile = profile_dataset(load_raw_data())
    assert profile["n_records"] >= 1000
    assert profile["duplicate_rows"] == 0
    assert 0 < profile["target_positive_rate"] < 1


# ---- cleaning ----------------------------------------------------------------
def test_clean_normalises_text_and_yes_no():
    df = make_df(property_location="  westlands ", furnished="yes", suitable="NO")
    clean, _ = clean_data(df)
    assert clean.loc[0, "property_location"] == "Westlands"
    assert clean.loc[0, "furnished"] == "Yes"
    assert clean.loc[0, "suitable"] == "No"


def test_clean_removes_duplicates_and_invalid_rows():
    df = pd.concat([
        make_df(property_id=1),
        make_df(property_id=1),                 # exact duplicate
        make_df(property_id=2, price_kes=-5),   # impossible price
        make_df(property_id=3, suitable="maybe"),  # unusable label
        make_df(property_id=4, bedrooms=None),  # missing bedrooms
    ], ignore_index=True)
    clean, report = clean_data(df)
    assert list(clean["property_id"]) == [1]
    assert report["exact_duplicates_removed"] == 1
    assert report["invalid_rows_removed"] == 3


def test_clean_handles_new_renter_columns():
    df = pd.concat([
        make_df(property_id=1, preferred_location=None, min_bedrooms=None,
                furnished_preference=None, preferred_property_type="  maisonette "),
        make_df(property_id=2, property_location="lang'ata", preferred_location="south  b"),
        make_df(property_id=3, max_budget_kes=0),               # impossible budget
        make_df(property_id=4, max_budget_kes=None),            # missing budget
        make_df(property_id=5, min_bathrooms=-1),               # impossible minimum
        make_df(property_id=6, furnished_preference="maybe"),   # unrecognised preference
    ], ignore_index=True)
    clean, report = clean_data(df)
    assert list(clean["property_id"]) == [1, 2]
    assert report["invalid_rows_removed"] == 4
    first, second = clean.iloc[0], clean.iloc[1]
    # A missing preference means "no preference".
    assert first["preferred_location"] == "Any" and first["min_bedrooms"] == 0
    assert first["furnished_preference"] == "Any"
    assert first["preferred_property_type"] == "Maisonette"
    # Apostrophes and multi-word names keep the correct capitalisation.
    assert second["property_location"] == "Lang'ata" and second["preferred_location"] == "South B"


def test_clean_raises_when_nothing_valid():
    with pytest.raises(DataValidationError):
        clean_data(make_df(price_kes=0))


# ---- feature engineering and preprocessing ---------------------------------------
def test_add_features():
    clean, _ = clean_data(make_df(user_location="Ruaka", bedrooms=2, bathrooms=1, price_kes=60000,
                                  max_budget_kes=80000, preferred_property_type="Maisonette",
                                  min_bedrooms=3, furnished_preference="No"))
    f = add_features(clean).iloc[0]
    assert f["same_area"] == 0
    assert f["is_furnished"] == 1.0
    assert f["price_per_bedroom"] == 30000
    assert f["total_rooms"] == 3
    assert f["price_to_budget"] == 0.75
    assert 5 < f["distance_km"] < 15          # Ruaka -> Kilimani
    assert f["location_match"] == 1           # no preferred location
    assert f["type_match"] == 0 and f["furnished_match"] == 0
    assert f["bedroom_surplus"] == -1 and f["bathroom_surplus"] == 1


def test_features_are_safe_for_studios_and_missing_values():
    df = pd.concat([
        make_df(bedrooms=0, price_kes=20000),                    # studio
        make_df(property_id=2, user_location="Atlantis"),        # unknown area
        make_df(property_id=3, furnished=None, preferred_location=None, min_bedrooms=None),
    ], ignore_index=True)
    f = add_features(df)
    assert f.loc[0, "price_per_bedroom"] == 20000               # a studio counts as one room
    assert np.isfinite(f[["price_per_bedroom", "price_to_budget"]].to_numpy()).all()
    assert np.isnan(f.loc[1, "distance_km"])                   # imputed later, not a crash
    assert f.loc[2, "location_match"] == 1 and f.loc[2, "bedroom_surplus"] == 2
    assert np.isnan(f.loc[2, "is_furnished"])


def test_features_do_not_use_the_target(properties):
    """Flipping every label must not change any model feature (no target leakage)."""
    flipped = properties.copy()
    flipped["suitable"] = flipped["suitable"].map({"Yes": "No", "No": "Yes"})
    pd.testing.assert_frame_equal(add_features(properties)[FEATURE_COLUMNS],
                                  add_features(flipped)[FEATURE_COLUMNS])
    assert "suitable" not in FEATURE_COLUMNS and "property_id" not in FEATURE_COLUMNS


def test_target_encoding(properties):
    y = get_target(properties)
    assert set(y.unique()) <= {0, 1}
    assert y.sum() == (properties["suitable"] == "Yes").sum()


def test_preprocessor_handles_missing_and_unseen_values(properties):
    pre = build_preprocessor().fit(properties[FEATURE_COLUMNS])
    odd = properties[FEATURE_COLUMNS].head(3).copy()
    odd.loc[odd.index[0], "price_kes"] = np.nan          # missing number
    odd.loc[odd.index[1], "property_type"] = None        # missing category
    odd.loc[odd.index[2], "property_location"] = "Atlantis"  # unseen category
    out = pre.transform(odd)
    assert out.shape[0] == 3
    assert not np.isnan(np.asarray(out.todense() if hasattr(out, "todense") else out)).any()


def test_prepare_data_has_all_feature_columns(properties):
    assert set(FEATURE_COLUMNS) <= set(properties.columns)


# ---- splitting ---------------------------------------------------------------------
def test_property_level_split_has_no_overlap(properties):
    train, test = property_level_split(properties)
    assert set(train["property_id"]).isdisjoint(test["property_id"])
    assert len(train) + len(test) == len(properties)


def test_split_keeps_repeated_properties_together():
    """If one property appeared in several records, all of them must land on the same side."""
    base = prepare_data()[0]
    extra = base.head(10).copy()
    extra["user_location"] = "Langata"
    df = pd.concat([base, extra], ignore_index=True)
    for seed in range(5):
        train, test = property_level_split(df, test_size=0.3, seed=seed)
        assert set(train["property_id"]).isdisjoint(test["property_id"])
