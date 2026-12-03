"""Recommender: model loading, ranking, filters, explanations, validation, train/serve consistency."""
import pandas as pd
import pytest

from src.config import MODEL_PATH
from src.data_pipeline import FEATURE_COLUMNS
from src.recommender import (
    ANY,
    InvalidPreferencesError,
    ModelLoadError,
    Preferences,
    build_model_input,
    get_options,
    load_model,
    recommend,
    score_label,
    validate_preferences,
)


# ---- model loading ------------------------------------------------------------
def test_saved_model_loads_and_predicts(properties):
    assert MODEL_PATH.exists(), "Run `python -m src.train` first"
    loaded = load_model()
    from src.data_pipeline import FEATURE_COLUMNS
    proba = loaded.predict_proba(properties[FEATURE_COLUMNS].head(3))
    assert proba.shape == (3, 2)


def test_missing_model_raises_friendly_error(tmp_path):
    with pytest.raises(ModelLoadError, match="not found"):
        load_model(tmp_path / "missing.joblib")


def test_corrupt_model_raises_friendly_error(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    with pytest.raises(ModelLoadError):
        load_model(bad)


# ---- recommendation generation ------------------------------------------------------
def test_results_are_ranked_best_first(model, properties):
    result = recommend(model, properties, Preferences("Kasarani", 150000))
    scores = result.recommendations["suitability_score"].tolist()
    assert scores == sorted(scores, reverse=True)
    assert result.recommendations["rank"].tolist() == list(range(1, len(scores) + 1))
    assert all(0 <= s <= 1 for s in scores)


def test_hard_filters_are_respected(model, properties):
    # Build the filters from a real furnished 2+ bed / 2+ bath apartment so a match exists.
    target = properties[(properties["furnished"] == "Yes") & (properties["property_type"] == "Apartment")
                        & (properties["bedrooms"] >= 2) & (properties["bathrooms"] >= 2)].iloc[0]
    area, budget = target["property_location"], int(target["price_kes"])
    prefs = Preferences("Kilimani", budget, area, "Apartment", 2, 2, "Yes")
    recs = recommend(model, properties, prefs).recommendations
    assert not recs.empty
    assert (recs["price_kes"] <= budget).all()
    assert (recs["property_location"] == area).all()
    assert (recs["property_type"] == "Apartment").all()
    assert (recs["bedrooms"] >= 2).all() and (recs["bathrooms"] >= 2).all()
    assert (recs["furnished"] == "Yes").all()


def test_any_returns_more_than_a_specific_choice(model, properties):
    anything = recommend(model, properties, Preferences("Kilimani", 200000)).n_candidates
    narrow = recommend(model, properties, Preferences("Kilimani", 200000, "Ruaka")).n_candidates
    assert anything > narrow > 0


def test_top_n_limits_results(model, properties):
    recs = recommend(model, properties, Preferences("Kilimani", 200000), top_n=3).recommendations
    assert len(recs) == 3


@pytest.mark.parametrize("bad_top_n", [0, -1, 2.5, True])
def test_invalid_top_n_is_rejected(model, properties, bad_top_n):
    with pytest.raises(ValueError, match="top_n"):
        recommend(model, properties, Preferences("Kilimani", 200000), top_n=bad_top_n)


def test_explanations_use_real_attributes(model, properties):
    recs = recommend(model, properties, Preferences("Ruaka", 90000, "Ruaka", furnished="No")).recommendations
    row = recs.iloc[0]
    text = " ".join(row["reasons"])
    assert f"KSh {int(row['price_kes']):,}" in text
    assert "Ruaka" in text
    assert "same area as your current location" in text
    assert "Unfurnished" in text


def test_current_location_changes_the_model_input(model, properties):
    """The renter's own location is part of the model input, so scores can differ by it."""
    a = recommend(model, properties, Preferences("Westlands", 200000)).recommendations
    b = recommend(model, properties, Preferences("Embakasi", 200000)).recommendations
    merged = a.merge(b, on="property_id", suffixes=("_a", "_b"))
    assert (merged["suitability_score_a"] != merged["suitability_score_b"]).any()


def test_training_and_inference_features_are_identical(properties):
    """Re-creating each training record through the recommender's input builder (with the
    record's own renter as the preferences) must give exactly the training features."""
    opts = get_options(properties)
    sample = properties.sample(60, random_state=0)
    for _, row in sample.iterrows():
        prefs = validate_preferences(Preferences(
            row["user_location"], row["max_budget_kes"], row["preferred_location"],
            row["preferred_property_type"], row["min_bedrooms"] or ANY, row["min_bathrooms"] or ANY,
            row["furnished_preference"]), opts)
        rebuilt = build_model_input(row.to_frame().T, prefs).iloc[0]
        for col in FEATURE_COLUMNS:
            assert rebuilt[col] == pytest.approx(row[col]) if isinstance(row[col], (int, float))                 else rebuilt[col] == row[col], col


def test_model_input_uses_the_renters_preferences_not_the_records(properties):
    candidates = properties.head(5)
    prefs = validate_preferences(Preferences("Kitengela", 50000, furnished="Yes"), get_options(properties))
    built = build_model_input(candidates, prefs)
    assert (built["user_location"] == "Kitengela").all()
    assert (built["max_budget_kes"] == 50000).all()
    assert (built["price_to_budget"] == candidates["price_kes"] / 50000).all()
    assert (built["furnished_match"] == (candidates["furnished"] == "Yes").astype(int)).all()


def test_ties_are_broken_by_lower_rent(properties):
    class ConstantModel:
        """Stub that scores every candidate equally, so only the tie-break decides the order."""
        def predict_proba(self, X):
            import numpy as np
            return np.tile([0.5, 0.5], (len(X), 1))
    recs = recommend(ConstantModel(), properties, Preferences("Kilimani", 80000, "Kilimani")).recommendations
    assert recs["price_kes"].is_monotonic_increasing


def test_explanations_mention_studios_and_distance(model, properties):
    recs = recommend(model, properties, Preferences("Westlands", 1_000_000, "Kitengela")).recommendations
    text = " ".join(sum(recs["reasons"], []))
    assert "km from Westlands" in text
    if (recs["bedrooms"] == 0).any():
        assert "Studio" in text


def test_score_label_bands():
    assert score_label(0.9) == "High"
    assert score_label(0.6) == "Medium"
    assert score_label(0.1) == "Low"


def test_duplicate_property_records_are_not_listed_twice(model, properties):
    doubled = pd.concat([properties, properties.head(5)], ignore_index=True)
    recs = recommend(model, doubled, Preferences("Kilimani", 200000)).recommendations
    assert recs["property_id"].is_unique


# ---- no matches ------------------------------------------------------------------------
def test_no_match_returns_helpful_message_not_fabrication(model, properties):
    cheapest = properties.loc[properties["property_location"] == "Westlands", "price_kes"].min()
    result = recommend(model, properties, Preferences("Kasarani", cheapest - 1, "Westlands"))
    assert result.recommendations.empty
    assert result.n_candidates == 0
    assert "cheapest property in Westlands" in result.message
    assert f"KSh {cheapest:,}" in result.message  # real minimum rent in Westlands


def test_no_match_for_impossible_combination(model, properties):
    # Apartments in the data never have 5 bedrooms.
    result = recommend(model, properties, Preferences("Kasarani", 1_000_000, property_type="Apartment",
                                                      min_bedrooms=5))
    assert result.recommendations.empty
    assert result.message


# ---- invalid input -----------------------------------------------------------------------
@pytest.mark.parametrize("prefs", [
    Preferences(None, 80000),
    Preferences("", 80000),
    Preferences("Atlantis", 80000),
    Preferences("Kilimani", 0),
    Preferences("Kilimani", -100),
    Preferences("Kilimani", None),
    Preferences("Kilimani", "abc"),
    Preferences("Kilimani", float("nan")),
    Preferences("Kilimani", True),
    Preferences("Kilimani", 80000, min_bedrooms=True),
    Preferences("Kilimani", 80000, preferred_location="Narnia"),
    Preferences("Kilimani", 80000, property_type="Castle"),
    Preferences("Kilimani", 80000, min_bedrooms=-1),
    Preferences("Kilimani", 80000, min_bathrooms="lots"),
    Preferences("Kilimani", 80000, furnished="Maybe"),
])
def test_invalid_inputs_raise_readable_error(model, properties, prefs):
    with pytest.raises(InvalidPreferencesError) as err:
        recommend(model, properties, prefs)
    assert "Traceback" not in str(err.value)
    assert len(str(err.value)) > 10


def test_string_any_values_are_accepted(model, properties):
    prefs = Preferences("Kilimani", "120000", "any", "Any", "Any", "Any", "Any")
    assert recommend(model, properties, prefs).n_candidates > 0


def test_options_come_from_the_data(properties):
    opts = get_options(properties)
    assert set(opts["preferred_locations"]) == set(properties["property_location"])
    assert opts["price_min"] == properties["price_kes"].min()
