"""Generate the synthetic rental dataset written to data/raw/properties.csv.

    python -m src.generate_data

Every record is computer-generated: none of them is a real listing or a real
renter. Price levels are the author's rough assumptions about relative rents
across Nairobi areas, not figures taken from a listings source.

How a record is made
1. A pool of properties is generated. Each area has an assumed typical rent for
   an unfurnished 2-bedroom apartment; type, bedroom count and furnishing
   multiply it, and random noise (typically within about 12 %) is applied.
2. Each record is one synthetic renter (current area + stated preferences)
   looking at one property from the pool, usually in or near an area they want
   and roughly within their means, the way a real shortlist would be.
3. The `suitable` label is drawn from `suitability_probability` below, which
   combines budget, location, bedrooms, bathrooms, type and furnishing.
   The label is random (a coin flip with that probability), so identical-looking
   records can disagree, as real renters do.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import AREA_COORDINATES, RANDOM_STATE, RAW_DATA_PATH
from src.data_pipeline import ANY, REQUIRED_COLUMNS, distance_km

N_PROPERTIES = 900
N_RECORDS = 1500

AREAS = list(AREA_COORDINATES)
TYPES = ["Apartment", "Maisonette", "Townhouse", "Bungalow"]

# Assumed typical monthly rent (KSh) for an unfurnished 2-bedroom apartment.
TYPICAL_2BR_RENT = {
    "Lavington": 110_000, "Westlands": 110_000, "Karen": 100_000, "Kileleshwa": 90_000,
    "Kilimani": 85_000, "Parklands": 75_000, "Ngong Road": 60_000, "Lang'ata": 55_000,
    "South C": 50_000, "South B": 42_000, "Ruaka": 40_000, "Syokimau": 35_000,
    "Kasarani": 32_000, "Thika Road": 32_000, "Roysambu": 28_000, "Donholm": 28_000,
    "Embakasi": 25_000, "Ruiru": 22_000, "Rongai": 22_000, "Kitengela": 20_000,
}
LEAFY = {"Karen", "Lavington"}                                       # many stand-alone houses
OUTER = {"Rongai", "Kitengela", "Syokimau", "Ruiru", "Lang'ata"}     # apartments + family homes
TYPE_WEIGHTS = {  # Apartment, Maisonette, Townhouse, Bungalow
    "leafy": [0.40, 0.15, 0.25, 0.20],
    "outer": [0.55, 0.25, 0.08, 0.12],
    "inner": [0.90, 0.05, 0.05, 0.00],
}
BEDROOM_WEIGHTS = {  # bedrooms -> probability; 0 = studio
    "Apartment": {0: 0.12, 1: 0.25, 2: 0.35, 3: 0.23, 4: 0.05},
    "Maisonette": {3: 0.45, 4: 0.40, 5: 0.15},
    "Townhouse": {3: 0.35, 4: 0.45, 5: 0.20},
    "Bungalow": {2: 0.15, 3: 0.45, 4: 0.30, 5: 0.10},
}
BEDROOM_MULTIPLIER = {0: 0.40, 1: 0.65, 2: 1.00, 3: 1.45, 4: 1.95, 5: 2.50}
TYPE_MULTIPLIER = {"Apartment": 1.00, "Maisonette": 1.25, "Townhouse": 1.40, "Bungalow": 1.35}
FURNISHED_PREMIUM = 1.30


def _round_rent(value: float) -> int:
    """Round to KSh 500 below KSh 20,000 and to KSh 1,000 above, as listings usually are."""
    step = 500 if value < 20_000 else 1_000
    return int(round(value / step) * step)


def _area_group(area: str) -> str:
    """Housing-stock group of an area, which sets its mix of property types."""
    return "leafy" if area in LEAFY else ("outer" if area in OUTER else "inner")


def generate_properties(rng: np.random.Generator, n: int = N_PROPERTIES) -> pd.DataFrame:
    """Create the pool of properties that renters are later paired with."""
    rows = []
    for pid in range(1, n + 1):
        area = AREAS[rng.integers(len(AREAS))]
        ptype = rng.choice(TYPES, p=TYPE_WEIGHTS[_area_group(area)])
        beds_p = BEDROOM_WEIGHTS[ptype]
        beds = int(rng.choice(list(beds_p), p=list(beds_p.values())))
        # Studios and 1-bed apartments have one bathroom; larger apartments have
        # bedrooms-1 or bedrooms. Houses vary by one either way, with at least one.
        if ptype == "Apartment":
            baths = {0: 1, 1: 1}.get(beds) or int(beds - 1 + rng.integers(2))
        else:
            baths = max(1, beds + int(rng.choice([-1, 0, 1], p=[0.3, 0.5, 0.2])))
        typical = TYPICAL_2BR_RENT[area]
        furnished_share = 0.25 if typical >= 80_000 else (0.12 if typical >= 40_000 else 0.06)
        furnished = rng.random() < furnished_share
        price = (typical * BEDROOM_MULTIPLIER[beds] * TYPE_MULTIPLIER[ptype]
                 * (FURNISHED_PREMIUM if furnished else 1.0) * np.exp(rng.normal(0, 0.12)))
        rows.append({"property_id": pid, "property_location": area, "property_type": ptype,
                     "bedrooms": beds, "bathrooms": baths, "price_kes": _round_rent(price),
                     "furnished": "Yes" if furnished else "No"})
    return pd.DataFrame(rows)


def generate_renter(rng: np.random.Generator) -> dict:
    """Create one synthetic renter: current area plus the six stated preferences."""
    home = AREAS[rng.integers(len(AREAS))]
    min_beds = int(rng.choice([0, 1, 2, 3, 4], p=[0.25, 0.20, 0.30, 0.18, 0.07]))
    min_baths = 0 if rng.random() < 0.55 else max(1, min_beds - int(rng.integers(2)))
    # Budget follows what homes of the needed size cost in the renter's current area.
    budget = (TYPICAL_2BR_RENT[home] * BEDROOM_MULTIPLIER[max(min_beds, 1)]
              * np.exp(rng.normal(0.15, 0.40)))
    if rng.random() < 0.45:
        preferred = ANY
    elif rng.random() < 0.75:  # most renters who name an area pick one of the 5 nearest to home
        near = distance_km(pd.Series([home] * len(AREAS)), pd.Series(AREAS)).to_numpy()
        preferred = AREAS[int(rng.choice(np.argsort(near)[:5]))]
    else:
        preferred = AREAS[rng.integers(len(AREAS))]
    return {
        "user_location": home,
        "max_budget_kes": max(10_000, int(round(budget / 5_000) * 5_000)),
        "preferred_location": preferred,
        "preferred_property_type": rng.choice([ANY] + TYPES, p=[0.50, 0.30, 0.08, 0.06, 0.06]),
        "min_bedrooms": min_beds,
        "min_bathrooms": min_baths,
        "furnished_preference": rng.choice([ANY, "No", "Yes"], p=[0.60, 0.28, 0.12]),
    }


def pick_property(rng: np.random.Generator, renter: dict, pool: pd.DataFrame) -> pd.Series:
    """The property this renter looks at: usually in their preferred or a nearby area,
    with enough bedrooms and not far beyond their budget (as a search would show)."""
    if renter["preferred_location"] != ANY and rng.random() < 0.8:
        area = renter["preferred_location"]
    else:
        d = distance_km(pd.Series([renter["user_location"]] * len(AREAS)), pd.Series(AREAS)).to_numpy()
        w = np.exp(-d / 10)
        area = AREAS[int(rng.choice(len(AREAS), p=w / w.sum()))]
    options = pool[pool["property_location"] == area]
    fits = options[(options["price_kes"] <= 1.1 * renter["max_budget_kes"])
                   & (options["bedrooms"] >= renter["min_bedrooms"])]
    if not fits.empty and rng.random() < 0.75:
        options = fits
    return options.iloc[int(rng.integers(len(options)))]


def suitability_probability(r: dict) -> float:
    """Probability that the renter would call this property suitable.

    Deal-breakers (rent above budget, not the preferred area, too few bedrooms)
    -> 0.03. Otherwise the number of "negotiable" misses (type, bathrooms,
    furnishing) sets the base: 0 misses -> 0.90, 1 miss -> 0.25, 2+ -> 0.05.
    The base is then lowered if the rent uses more than 90 % of the budget
    (x0.75), and, when the renter has no preferred area, if the property is far
    from where they live (10-20 km: x0.70, over 20 km: x0.30).
    """
    if (r["price_kes"] > r["max_budget_kes"]
            or (r["preferred_location"] != ANY and r["preferred_location"] != r["property_location"])
            or r["bedrooms"] < r["min_bedrooms"]):
        return 0.03
    misses = (
        int(r["preferred_property_type"] not in (ANY, r["property_type"]))
        + int(r["bathrooms"] < r["min_bathrooms"])
        + int(r["furnished_preference"] not in (ANY, r["furnished"]))
    )
    p = {0: 0.90, 1: 0.25}.get(misses, 0.05)
    if r["price_kes"] > 0.9 * r["max_budget_kes"]:
        p *= 0.75
    if r["preferred_location"] == ANY:
        km = distance_km(pd.Series([r["user_location"]]), pd.Series([r["property_location"]])).iloc[0]
        p *= 1.0 if km <= 10 else (0.70 if km <= 20 else 0.30)
    return p


def generate_dataset(seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Build the full labelled dataset. The same seed always gives the same data."""
    rng = np.random.default_rng(seed)
    pool = generate_properties(rng)
    records = []
    for _ in range(N_RECORDS):
        renter = generate_renter(rng)
        record = {**pick_property(rng, renter, pool).to_dict(), **renter}
        record["suitable"] = "Yes" if rng.random() < suitability_probability(record) else "No"
        records.append(record)
    df = pd.DataFrame(records)[REQUIRED_COLUMNS].drop_duplicates()
    return df.sort_values("property_id", kind="stable").reset_index(drop=True)


def main() -> int:
    df = generate_dataset()
    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Wrote {len(df)} synthetic records ({df['property_id'].nunique()} properties) "
          f"-> {RAW_DATA_PATH}")
    print(df["suitable"].value_counts(normalize=True).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
