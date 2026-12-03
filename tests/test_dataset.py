"""Checks on the synthetic dataset itself and on the documented labelling rule."""
import pandas as pd
import pytest

from src.config import AREA_COORDINATES
from src.data_pipeline import PROPERTY_COLUMNS, REQUIRED_COLUMNS, load_raw_data
from src.generate_data import TYPES, generate_dataset, suitability_probability

ORIGINAL_COLUMNS = ["property_id", "user_location", "property_location", "property_type",
                    "bedrooms", "bathrooms", "price_kes", "furnished", "suitable"]


@pytest.fixture(scope="module")
def raw():
    return load_raw_data()


@pytest.fixture(scope="module")
def labelled(raw):
    df = raw.copy()
    df["p"] = df.apply(lambda r: suitability_probability(r.to_dict()), axis=1)
    return df


# ---- size, coverage and format -----------------------------------------------------
def test_original_columns_are_preserved_in_order(raw):
    assert PROPERTY_COLUMNS == ORIGINAL_COLUMNS
    assert list(raw.columns[:9]) == ORIGINAL_COLUMNS
    assert list(raw.columns) == REQUIRED_COLUMNS


def test_dataset_is_large_and_covers_all_areas_and_types(raw):
    props = raw.drop_duplicates("property_id")
    assert len(raw) >= 1000
    assert set(props["property_location"]) == set(AREA_COORDINATES)
    assert set(raw["user_location"]) == set(AREA_COORDINATES)
    assert set(props["property_type"]) == set(TYPES)
    assert 0 in set(props["bedrooms"])               # studios are included
    assert set(raw["furnished"]) == {"Yes", "No"}


def test_no_duplicate_records_and_consistent_properties(raw):
    assert not raw.duplicated().any()
    attrs = ["property_location", "property_type", "bedrooms", "bathrooms", "price_kes", "furnished"]
    # A property has the same attributes in every record it appears in.
    assert (raw.groupby("property_id")[attrs].nunique() == 1).all().all()


def test_prices_are_plausible(raw):
    props = raw.drop_duplicates("property_id")
    assert props["price_kes"].between(5_000, 600_000).all()
    medians = props.groupby("property_location")["price_kes"].median()
    assert medians[["Karen", "Lavington", "Westlands"]].min() > medians[["Kitengela", "Ruiru", "Embakasi"]].max()
    by_beds = props[props["property_type"] == "Apartment"].groupby("bedrooms")["price_kes"].median()
    assert by_beds.is_monotonic_increasing                       # more bedrooms, higher rent
    furnished = props.groupby("furnished")["price_kes"].median()
    assert furnished["Yes"] > furnished["No"]


def test_generator_is_deterministic():
    pd.testing.assert_frame_equal(generate_dataset(seed=7), generate_dataset(seed=7))


# ---- labels ---------------------------------------------------------------------------
def test_label_distribution_is_imbalanced_but_not_extreme(raw):
    rate = (raw["suitable"] == "Yes").mean()
    assert 0.15 < rate < 0.5


def test_labels_follow_the_documented_rule(labelled):
    is_yes = labelled["suitable"] == "Yes"
    deal_breaker = labelled["p"] == 0.03
    all_met_nearby = labelled["p"] >= 0.6
    assert is_yes[deal_breaker].mean() < 0.1
    assert is_yes[all_met_nearby].mean() > 0.7


def test_price_alone_does_not_decide_the_label(raw):
    """Every price band contains both suitable and unsuitable records."""
    bands = pd.qcut(raw["price_kes"], 5)
    rates = (raw["suitable"] == "Yes").groupby(bands, observed=True).mean()
    assert rates.between(0.1, 0.6).all()


@pytest.mark.parametrize("change, expected", [
    ({}, 0.90),                                            # everything fits, nearby
    ({"price_kes": 120_000}, 0.03),                        # over budget: deal-breaker
    ({"preferred_location": "Karen"}, 0.03),               # not the preferred area
    ({"min_bedrooms": 3}, 0.03),                           # too few bedrooms
    ({"preferred_property_type": "Bungalow"}, 0.25),       # one negotiable miss
    ({"furnished_preference": "Yes", "min_bathrooms": 3}, 0.05),   # two misses
    ({"price_kes": 95_000}, 0.90 * 0.75),                  # uses >90 % of the budget
    ({"user_location": "Kitengela"}, 0.90 * 0.30),         # over 20 km away
])
def test_suitability_probability_rule(change, expected):
    record = dict(user_location="Kilimani", property_location="Kileleshwa", property_type="Apartment",
                  bedrooms=2, bathrooms=2, price_kes=70_000, furnished="No", max_budget_kes=100_000,
                  preferred_location="Any", preferred_property_type="Any", min_bedrooms=2,
                  min_bathrooms=1, furnished_preference="Any")
    assert suitability_probability({**record, **change}) == pytest.approx(expected)
