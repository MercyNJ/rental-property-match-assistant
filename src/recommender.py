"""Recommendation logic: hard filters -> model scoring -> ranking -> explanations.

This module knows nothing about Streamlit, so it can be tested and reused on its own.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODEL_PATH
from src.data_pipeline import ANY, FEATURE_COLUMNS, add_features


class ModelLoadError(RuntimeError):
    """Raised when the trained model file is missing or cannot be loaded."""


class InvalidPreferencesError(ValueError):
    """Raised when the renter's inputs are missing or invalid. The message is user-friendly."""


@dataclass
class Preferences:
    """A renter's search criteria. "Any" (or None) means no restriction."""
    current_location: str
    max_budget: float
    preferred_location: str = ANY
    property_type: str = ANY
    min_bedrooms: int | str = ANY      # minimum count, or "Any"
    min_bathrooms: int | str = ANY     # minimum count, or "Any"
    furnished: str = ANY               # "Any", "Yes" or "No"


@dataclass
class RecommendationResult:
    """Output of `recommend`."""
    recommendations: pd.DataFrame      # ranked best-first; empty if nothing matched
    message: str = ""                  # user-facing note (always set when empty)
    n_candidates: int = 0              # properties that passed the hard filters
    filters_applied: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def load_model(path: str | Path = MODEL_PATH):
    """Load the saved scikit-learn pipeline (preprocessing + Random Forest)."""
    path = Path(path)
    if not path.exists():
        raise ModelLoadError(
            f"Trained model not found at {path.name}. Run `python -m src.train` to create it."
        )
    try:
        model = joblib.load(path)
    except Exception as exc:  # a corrupt file, or one saved by an incompatible scikit-learn version
        raise ModelLoadError(
            f"The model file could not be loaded ({type(exc).__name__}). "
            "Re-create it with `python -m src.train`."
        ) from exc
    if not hasattr(model, "predict_proba"):
        raise ModelLoadError("The loaded file is not a trained classifier.")
    return model


# --------------------------------------------------------------------------- #
# Options and validation
# --------------------------------------------------------------------------- #
def get_options(properties: pd.DataFrame) -> dict:
    """Dropdown options taken from the data itself (no invented neighbourhoods)."""
    return {
        "locations": sorted(set(properties["property_location"]) | set(properties["user_location"].dropna())),
        "preferred_locations": sorted(properties["property_location"].unique()),
        "property_types": sorted(properties["property_type"].dropna().unique()),
        "bedrooms": sorted(int(b) for b in properties["bedrooms"].unique()),
        "bathrooms": sorted(int(b) for b in properties["bathrooms"].unique()),
        "price_min": int(properties["price_kes"].min()),
        "price_max": int(properties["price_kes"].max()),
    }


def _is_any(value) -> bool:
    """True for None, an empty string or "any" in any letter case."""
    return value is None or (isinstance(value, str) and value.strip().lower() in {"", "any"})


def validate_preferences(prefs: Preferences, options: dict) -> Preferences:
    """Check the inputs and return a cleaned copy, or raise InvalidPreferencesError.

    Every problem is collected first, so the user sees all of them in one message.
    """
    problems = []

    current = (prefs.current_location or "").strip() if isinstance(prefs.current_location, str) else ""
    if not current:
        problems.append("Please choose your current location.")
    elif current not in options["locations"]:
        problems.append(f"'{current}' is not a location in the dataset.")

    budget = None
    try:
        # bool is a subclass of int, so True/False would otherwise be accepted as 1/0.
        if isinstance(prefs.max_budget, bool):
            raise ValueError
        budget = float(prefs.max_budget)
        if math.isnan(budget) or math.isinf(budget) or budget <= 0:
            raise ValueError
    except (TypeError, ValueError):
        problems.append("Please enter a maximum monthly budget greater than 0.")

    preferred = ANY if _is_any(prefs.preferred_location) else str(prefs.preferred_location).strip()
    if preferred != ANY and preferred not in options["preferred_locations"]:
        problems.append(f"'{preferred}' is not a property location in the dataset.")

    ptype = ANY if _is_any(prefs.property_type) else str(prefs.property_type).strip()
    if ptype != ANY and ptype not in options["property_types"]:
        problems.append(f"'{ptype}' is not a property type in the dataset.")

    def _count(value, label):
        if _is_any(value):
            return ANY
        try:
            if isinstance(value, bool):  # bool would otherwise be accepted as 1/0
                raise ValueError
            n = int(value)
            # Reject fractions such as 2.5 instead of silently truncating them.
            if n < 0 or n != float(value):
                raise ValueError
            return n
        except (TypeError, ValueError):
            problems.append(f"{label} must be a whole number (0 or more) or 'Any'.")
            return ANY

    beds = _count(prefs.min_bedrooms, "Bedrooms")
    baths = _count(prefs.min_bathrooms, "Bathrooms")

    furnished = ANY if _is_any(prefs.furnished) else str(prefs.furnished).strip().title()
    if furnished not in {ANY, "Yes", "No"}:
        problems.append("Furnished preference must be Any, Yes or No.")

    if problems:
        raise InvalidPreferencesError(" ".join(problems))
    return Preferences(current, budget, preferred, ptype, beds, baths, furnished)


# --------------------------------------------------------------------------- #
# Filtering
# --------------------------------------------------------------------------- #
def _apply_filters(props: pd.DataFrame, p: Preferences) -> tuple[pd.DataFrame, list[str]]:
    """Apply the renter's stated requirements as hard filters before any scoring.

    Returns the surviving candidates and a readable description of each filter used.
    """
    applied = [f"monthly rent at most KSh {p.max_budget:,.0f}"]
    out = props[props["price_kes"] <= p.max_budget]
    if p.preferred_location != ANY:
        out = out[out["property_location"] == p.preferred_location]
        applied.append(f"location: {p.preferred_location}")
    if p.property_type != ANY:
        out = out[out["property_type"] == p.property_type]
        applied.append(f"type: {p.property_type}")
    if p.min_bedrooms != ANY:
        out = out[out["bedrooms"] >= p.min_bedrooms]
        applied.append(f"at least {p.min_bedrooms} bedroom(s)")
    if p.min_bathrooms != ANY:
        out = out[out["bathrooms"] >= p.min_bathrooms]
        applied.append(f"at least {p.min_bathrooms} bathroom(s)")
    if p.furnished != ANY:
        out = out[out["furnished"] == p.furnished]
        applied.append("furnished" if p.furnished == "Yes" else "unfurnished")
    return out, applied


def _no_match_message(props: pd.DataFrame, p: Preferences) -> str:
    """Explain which requirement is the blocker, using only real dataset numbers."""
    msg = "No properties in the dataset match all of your requirements."
    pool = props
    if p.preferred_location != ANY:
        pool = pool[pool["property_location"] == p.preferred_location]
        if pool.empty:
            return msg + f" There are no properties in {p.preferred_location}."
    if pool["price_kes"].min() > p.max_budget:
        where = f" in {p.preferred_location}" if p.preferred_location != ANY else ""
        return (msg + f" The cheapest property{where} is KSh {pool['price_kes'].min():,.0f} per month, "
                f"above your KSh {p.max_budget:,.0f} budget. Try raising the budget.")
    return msg + (" Try raising the budget, choosing 'Any' for location, furnished status or "
                  "property type, or lowering the number of bedrooms or bathrooms.")


# --------------------------------------------------------------------------- #
# Model input
# --------------------------------------------------------------------------- #
def renter_columns(p: Preferences) -> dict:
    """Map validated preferences onto the dataset's renter columns.

    Uses the same encoding as the training data: "Any" for no preference and 0
    for no minimum.
    """
    return {
        "user_location": p.current_location,
        "max_budget_kes": p.max_budget,
        "preferred_location": p.preferred_location,
        "preferred_property_type": p.property_type,
        "min_bedrooms": 0 if p.min_bedrooms == ANY else p.min_bedrooms,
        "min_bathrooms": 0 if p.min_bathrooms == ANY else p.min_bathrooms,
        "furnished_preference": p.furnished,
    }


def build_model_input(candidates: pd.DataFrame, p: Preferences) -> pd.DataFrame:
    """Pair each candidate property with the current renter and engineer features.

    The renter columns stored with each dataset record are replaced by this
    renter's preferences, and `add_features` is the same function used in
    training, so inference features are computed exactly as the model learned them.
    """
    return add_features(candidates.assign(**renter_columns(p)))


# --------------------------------------------------------------------------- #
# Explanations
# --------------------------------------------------------------------------- #
def score_label(score: float) -> str:
    """Plain-language band for the score. The cut-offs are a presentation choice, not a statistic."""
    if score >= 0.75:
        return "High"
    if score >= 0.5:
        return "Medium"
    return "Low"


def explain_match(row: pd.Series, p: Preferences) -> list[str]:
    """Reasons built only from real attributes of the property and the renter's inputs."""
    reasons = []
    loc = row["property_location"]
    if p.preferred_location != ANY:
        reasons.append(f"Located in {loc}, your preferred area.")
    else:
        reasons.append(f"Located in {loc}.")
    if loc == p.current_location:
        reasons.append(f"It is in the same area as your current location ({p.current_location}).")
    elif pd.notna(row.get("distance_km")):
        reasons.append(f"About {row['distance_km']:.0f} km from {p.current_location} "
                       "(straight line between area centres).")

    price = int(row["price_kes"])
    gap = p.max_budget - price
    if gap > 0:
        reasons.append(f"Rent of KSh {price:,} is KSh {gap:,.0f} ({gap / p.max_budget:.0%}) under your budget.")
    else:
        reasons.append(f"Rent of KSh {price:,} is exactly your budget.")

    beds, baths = int(row["bedrooms"]), int(row["bathrooms"])
    rooms = "Studio" if beds == 0 else f"{beds} bedroom(s)"
    if p.min_bedrooms != ANY:
        reasons.append(f"{rooms}, meeting your minimum of {p.min_bedrooms}.")
    else:
        reasons.append(f"{rooms}.")
    if p.min_bathrooms != ANY:
        reasons.append(f"{baths} bathroom(s), meeting your minimum of {p.min_bathrooms}.")
    else:
        reasons.append(f"{baths} bathroom(s).")

    if p.property_type != ANY:
        reasons.append(f"Property type matches your choice: {row['property_type']}.")
    if p.furnished != ANY:
        reasons.append("Furnished, as you wanted." if row["furnished"] == "Yes"
                       else "Unfurnished, as you wanted.")
    else:
        reasons.append("Furnished." if row["furnished"] == "Yes" else "Not furnished.")

    reasons.append(
        f"The trained model gives this combination a suitability score of {row['suitability_score']:.0%} "
        "(a ranking signal, not a guarantee)."
    )
    return reasons


# --------------------------------------------------------------------------- #
# Main entry point
# --------------------------------------------------------------------------- #
def recommend(model, properties: pd.DataFrame, prefs: Preferences, top_n: int | None = None) -> RecommendationResult:
    """Filter candidates, score each with the model, rank best-first and explain.

    Hard filters remove properties that break a stated requirement. Each remaining
    property is paired with the renter's location and preferences, and
    `predict_proba` gives the estimated probability of the "suitable" class, which
    is used as the ranking score. Ties are broken by lower rent.

    Args:
        model: A fitted classifier pipeline with `predict_proba`.
        properties: Model-ready records from `prepare_data`.
        prefs: The renter's search criteria (validated here).
        top_n: Maximum number of results; None returns every match.

    Raises:
        InvalidPreferencesError: If the preferences are invalid.
        ValueError: If `top_n` is not None or a whole number of 1 or more.
    """
    if top_n is not None and (isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1):
        raise ValueError(f"top_n must be None or a whole number of 1 or more, not {top_n!r}.")
    options = get_options(properties)
    p = validate_preferences(prefs, options)

    # A property can appear in several records (one per renter); score each property once.
    props = properties.drop_duplicates("property_id")
    candidates, applied = _apply_filters(props, p)
    if candidates.empty:
        return RecommendationResult(pd.DataFrame(), _no_match_message(props, p), 0, applied)

    model_input = build_model_input(candidates, p)
    scores = model.predict_proba(model_input[FEATURE_COLUMNS])[:, 1]

    ranked = model_input.copy()
    ranked["suitability_score"] = scores
    ranked = ranked.sort_values(["suitability_score", "price_kes"], ascending=[False, True])
    if top_n is not None:
        ranked = ranked.head(top_n)
    ranked = ranked.reset_index(drop=True)
    ranked.insert(0, "rank", ranked.index + 1)
    ranked["score_label"] = ranked["suitability_score"].map(score_label)
    ranked["reasons"] = ranked.apply(lambda r: explain_match(r, p), axis=1)

    keep = ["rank", "property_id", "property_location", "property_type", "bedrooms", "bathrooms",
            "price_kes", "furnished", "distance_km", "suitability_score", "score_label", "reasons"]
    return RecommendationResult(ranked[keep], "", int(len(candidates)), applied)
