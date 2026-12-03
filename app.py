"""Rental Property Match Assistant - Streamlit interface.

All data, model and ranking logic lives in `src/`. This file only handles layout,
user input and presentation.
"""
from __future__ import annotations

import html
import json

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import visualise as viz
from src.config import METRICS_PATH
from src.data_pipeline import REQUIRED_COLUMNS, DataValidationError, prepare_data
from src.recommender import (
    ANY,
    InvalidPreferencesError,
    ModelLoadError,
    Preferences,
    get_options,
    load_model,
    recommend,
)

st.set_page_config(page_title="Rental Property Match Assistant", page_icon="🏠", layout="wide")
MAX_CARDS = 10  # cards rendered at once; sorting and filtering still cover every match

CSS = """
<style>
.block-container {padding-top: 3.5rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg, #0f766e 0%, #115e59 55%, #134e4a 100%);
       color: #fff; padding: 2rem 2.2rem; border-radius: 18px; margin-bottom: 1.2rem;}
.hero h1 {margin: 0 0 .4rem 0; font-size: 2.1rem; color: #fff;}
.hero p {margin: 0; font-size: 1.05rem; opacity: .92; max-width: 760px;}
.step {background: #f1f5f4; border-radius: 12px; padding: .9rem 1rem; height: 100%;}
.step b {color: #0f766e;}
.card {border: 1px solid #dbe5e3; border-radius: 16px; padding: 1.1rem 1.2rem; margin-bottom: 1rem;
       background: #fff; box-shadow: 0 1px 3px rgba(15,60,55,.07);}
.card-top {display: flex; justify-content: space-between; align-items: flex-start; gap: .8rem;}
.card h3 {margin: 0; font-size: 1.15rem; color: #16302b;}
.muted {color: #5b6f6a; font-size: .85rem;}
.price {font-size: 1.35rem; font-weight: 700; color: #0f766e; margin: .5rem 0;}
.badge {display: inline-block; padding: .18rem .6rem; border-radius: 999px; font-size: .78rem;
        font-weight: 600; background: #e6f4f1; color: #0f766e; margin: 0 .3rem .3rem 0;}
.score {text-align: right; min-width: 92px;}
.score .num {font-size: 1.5rem; font-weight: 700; line-height: 1;}
.High {color: #0f766e;} .Medium {color: #b45309;} .Low {color: #b91c1c;}
.bar {height: 6px; background: #e5ecea; border-radius: 4px; margin-top: .35rem; overflow: hidden;}
.bar > div {height: 100%; background: #0f766e;}
details {margin-top: .5rem;} summary {cursor: pointer; font-weight: 600; color: #0f766e; font-size: .9rem;}
details ul {margin: .4rem 0 0 0; padding-left: 1.1rem; font-size: .88rem; color: #2f4743;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached loaders: data and model load once per server process, not on every rerun
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_properties() -> pd.DataFrame:
    """Cleaned, feature-engineered records used for options, scoring and charts."""
    df, _ = prepare_data()
    return df


@st.cache_resource(show_spinner="Loading model ...")
def get_model():
    """Return (model, note). If the saved model is unusable (for example, saved by a
    different scikit-learn version than the host's), retrain it once from the
    bundled dataset; `note` then explains this to the user, otherwise it is None."""
    try:
        return load_model(), None
    except ModelLoadError as exc:
        from src.train import train_and_save
        train_and_save(verbose=False, save_figures=False, save_data=False)
        return load_model(), f"The saved model could not be loaded ({exc}) so it was retrained from the bundled data."


@st.cache_data(show_spinner=False)
def load_metrics() -> dict | None:
    """Saved evaluation metrics, or None if missing or unreadable (the tab shows a notice)."""
    if not METRICS_PATH.exists():
        return None
    try:
        return json.loads(METRICS_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return None


try:
    properties = load_properties()
    model, model_note = get_model()
except (DataValidationError, ModelLoadError) as err:
    st.error(f"The app could not start: {err}")
    st.stop()
except Exception:  # last-resort guard: never show a raw traceback to the visitor
    st.error("Something went wrong while starting the app. Please try again later.")
    st.stop()

options = get_options(properties)
metrics = load_metrics()
if model_note:
    st.info(model_note)


def card_html(row: pd.Series) -> str:
    """HTML for one recommendation card.

    The markup is rendered with unsafe_allow_html, so every text value from the
    data is HTML-escaped; numbers are formatted from int/float values.
    """
    e = html.escape
    pct = int(round(row["suitability_score"] * 100))
    reasons = "".join(f"<li>{e(r)}</li>" for r in row["reasons"])
    return f"""
    <div class="card">
      <div class="card-top">
        <div>
          <h3>#{int(row['rank'])} &middot; {e(str(row['property_location']))} {e(str(row['property_type']))}</h3>
          <div class="muted">Property ID {int(row['property_id'])}</div>
        </div>
        <div class="score">
          <div class="num {e(row['score_label'])}">{pct}%</div>
          <div class="muted">{e(row['score_label'])} match score</div>
          <div class="bar"><div style="width:{pct}%"></div></div>
        </div>
      </div>
      <div class="price">KSh {int(row['price_kes']):,} <span class="muted">/ month</span></div>
      <span class="badge">{'Studio' if int(row['bedrooms']) == 0 else f"{int(row['bedrooms'])} bed"}</span>
      <span class="badge">{int(row['bathrooms'])} bath</span>
      <span class="badge">{'Furnished' if row['furnished'] == 'Yes' else 'Unfurnished'}</span>
      <span class="badge">{e(str(row['property_type']))}</span>
      <details><summary>Why this match?</summary><ul>{reasons}</ul></details>
    </div>"""


def show_fig(fig):
    """Display a matplotlib figure, then close it so figures do not accumulate across reruns."""
    st.pyplot(fig, width="stretch")
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Home
# --------------------------------------------------------------------------- #
st.markdown(
    """<div class="hero"><h1>🏠 Rental Property Match Assistant</h1>
    <p>Tell us where you live, where you want to rent and what you can afford. A trained machine
    learning model scores every matching property and ranks the best ones first.</p></div>""",
    unsafe_allow_html=True,
)
st.caption("Demo data: every listing in this app is **synthetic** (computer-generated to resemble the "
           "Nairobi rental market). They are not real properties and cannot be rented.")
c1, c2, c3 = st.columns(3)
c1.markdown('<div class="step"><b>1. Enter preferences</b><br>Choose your current location, preferred area, '
            'property details and maximum monthly rent.</div>', unsafe_allow_html=True)
c2.markdown('<div class="step"><b>2. Get ranked matches</b><br>Properties that pass your budget and '
            'filters are scored by the model and sorted best-first.</div>', unsafe_allow_html=True)
c3.markdown('<div class="step"><b>3. Review and refine</b><br>Open "Why this match?" on a card, then sort '
            'or filter the results.</div>', unsafe_allow_html=True)
st.write("")

tab_find, tab_model, tab_data = st.tabs(["🔎 Find a rental", "🤖 Model information", "📊 Data insights"])

# --------------------------------------------------------------------------- #
# Search + recommendations
# --------------------------------------------------------------------------- #
with tab_find:
    with st.form("search"):
        st.subheader("Your preferences")
        a, b, c = st.columns(3)
        current = a.selectbox("Current location", options["locations"], index=None,
                              placeholder="Choose where you live now")
        preferred = b.selectbox("Preferred property location", [ANY] + options["preferred_locations"])
        ptype = c.selectbox("Property type", [ANY] + options["property_types"])
        d, e_, f, g = st.columns(4)
        beds = d.selectbox("Bedrooms (at least)", [ANY] + [b for b in options["bedrooms"] if b > 0])
        baths = e_.selectbox("Bathrooms (at least)", [ANY] + options["bathrooms"])
        budget = f.number_input("Maximum monthly rent (KSh)", min_value=0, max_value=1_000_000,
                                value=100_000, step=5_000)
        furnished = g.selectbox("Furnished", [ANY, "Yes", "No"])
        submitted = st.form_submit_button("Find matching properties", type="primary", width="stretch")

    # Results live in session_state because changing the sort and filter widgets below
    # reruns the script; without it, the results would disappear on every interaction.
    if submitted:
        prefs = Preferences(current, budget, preferred, ptype, beds, baths, furnished)
        try:
            st.session_state["result"] = recommend(model, properties, prefs)
            st.session_state["prefs_error"] = None
        except InvalidPreferencesError as exc:
            st.session_state["result"] = None
            st.session_state["prefs_error"] = str(exc)
        except Exception:  # unexpected failure: show a friendly message, never a traceback
            st.session_state["result"] = None
            st.session_state["prefs_error"] = "Sorry, we could not generate recommendations. Please adjust your inputs and try again."

    if st.session_state.get("prefs_error"):
        st.warning(st.session_state["prefs_error"])

    result = st.session_state.get("result")
    if result is not None:
        if result.recommendations.empty:
            st.info(result.message)
        else:
            recs = result.recommendations
            # Placeholder: the heading is written after filtering so it counts what is shown.
            heading = st.empty()
            st.caption("Applied filters: " + "; ".join(result.filters_applied))

            f1, f2, f3, f4 = st.columns([1.2, 1.2, 1.4, 1.4])
            sort_by = f1.selectbox("Sort by", ["Suitability score (high to low)", "Rent (low to high)",
                                               "Rent (high to low)"])
            min_score = f2.slider("Minimum score", 0, 100, 0, step=5, format="%d%%")
            types_sel = f3.multiselect("Property type", sorted(recs["property_type"].unique()),
                                       default=sorted(recs["property_type"].unique()))
            locs_sel = f4.multiselect("Location", sorted(recs["property_location"].unique()),
                                      default=sorted(recs["property_location"].unique()))

            shown = recs[(recs["suitability_score"] * 100 >= min_score)
                         & recs["property_type"].isin(types_sel)
                         & recs["property_location"].isin(locs_sel)]
            if sort_by.startswith("Rent (low"):
                shown = shown.sort_values(["price_kes", "suitability_score"], ascending=[True, False])
            elif sort_by.startswith("Rent (high"):
                shown = shown.sort_values(["price_kes", "suitability_score"], ascending=[False, False])
            else:
                shown = shown.sort_values(["suitability_score", "price_kes"], ascending=[False, True])

            if len(shown) > MAX_CARDS:
                heading.subheader(f"Top {MAX_CARDS} of {len(shown)} matching properties")
            else:
                n = len(shown)
                heading.subheader(f"{n} recommended propert{'y' if n == 1 else 'ies'}")

            if shown.empty:
                st.info("None of the matches pass the filters above. Lower the minimum score or "
                        "select more property types or locations.")
            else:
                if len(shown) > MAX_CARDS:
                    st.caption("Narrow your search, change the sort order or raise the minimum score "
                               "to see other matches.")
                left, right = st.columns(2)
                for i, (_, row) in enumerate(shown.head(MAX_CARDS).iterrows()):
                    (left if i % 2 == 0 else right).markdown(card_html(row), unsafe_allow_html=True)
            st.caption("The score is the model's estimated probability that a property is 'suitable', "
                       "used as a ranking signal. It is not a guarantee about real-life suitability. "
                       "Only details present in the dataset are shown.")

# --------------------------------------------------------------------------- #
# Model information
# --------------------------------------------------------------------------- #
with tab_model:
    st.subheader("Model information")
    if metrics is None:
        st.info("Evaluation metrics are not available. Run `python -m src.train` to generate them.")
    else:
        ds = metrics["dataset"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Model", metrics["primary_model"])
        m2.metric("Records used", ds["n_records"])
        m3.metric("Hold-out test set", f"{ds['n_test_holdout']} properties")

        st.markdown("#### Evaluation metrics")
        cv = metrics["cross_validation"]
        cv_table = pd.DataFrame({
            name: {k.capitalize() if k != "f1" else "F1": f"{res[k]['mean']:.2f} ± {res[k]['std']:.2f}"
                   for k in ["accuracy", "precision", "recall", "f1"]}
            for name, res in cv.items()
        }).T
        st.caption(f"Repeated 5-fold cross-validation grouped by property "
                   f"({cv[metrics['primary_model']]['n_runs']} runs per model); mean ± standard deviation.")
        st.dataframe(cv_table, width="stretch")

        ho = metrics["holdout"][metrics["primary_model"]]
        st.caption(f"Single hold-out split ({ho['n_test']} unseen properties) - Random Forest:")
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("Accuracy", f"{ho['accuracy']:.2f}")
        h2.metric("Precision", f"{ho['precision']:.2f}")
        h3.metric("Recall", f"{ho['recall']:.2f}")
        h4.metric("F1", f"{ho['f1']:.2f}")
        with st.expander("Classification report (hold-out)"):
            st.code(ho["classification_report"])

        g1, g2 = st.columns(2)
        with g1:
            show_fig(viz.plot_confusion_matrix(ho["confusion_matrix"], "Random Forest - hold-out confusion matrix"))
        with g2:
            show_fig(viz.plot_feature_importance(metrics["feature_importance"]))
        show_fig(viz.plot_model_comparison(cv))

    st.markdown("#### How the model works")
    st.markdown(
        "- Each record pairs a synthetic renter (current area, budget and preferences) with a property and a "
        "label saying whether that renter found it **suitable**.\n"
        "- A Random Forest (many decision trees voting together) learns from the property's location, type, "
        "bedrooms, bathrooms, rent and furnishing, plus how well it fits the renter: rent as a share of the "
        "budget, distance from the renter's area, and whether location, type, bedrooms, bathrooms and "
        "furnishing match what they asked for.\n"
        "- At search time, every property that passes your filters is paired with **your** location and "
        "preferences and scored. Properties are ranked by that score."
    )
    st.markdown("#### Important limitations")
    st.warning(
        "- The data is **synthetic**. Labels come from a written rule plus randomness, so the metrics show how "
        "well the model recovers that rule, **not** how well it would serve real renters.\n"
        "- Real-world use would need real listings and real renter feedback to train and validate on.\n"
        "- Prices are rough assumptions about relative area rents, not market data.\n"
        "- Distances are straight lines between approximate area centres, not travel times.\n"
        "- Scores are ranking signals, not guarantees. Listings are not live and availability is unknown."
    )

# --------------------------------------------------------------------------- #
# Data insights
# --------------------------------------------------------------------------- #
with tab_data:
    st.subheader("Data insights")
    unique_props = properties.drop_duplicates("property_id")
    k0, k1, k2, k3, k4 = st.columns(5)
    k0.metric("Records", f"{len(properties):,}")
    k1.metric("Properties", f"{len(unique_props):,}")
    k2.metric("Median rent", f"KSh {int(unique_props['price_kes'].median()):,}")
    k3.metric("Locations", unique_props["property_location"].nunique())
    k4.metric("Labelled suitable", f"{(properties['suitable'] == 'Yes').mean():.0%}")
    st.caption("Synthetic data generated by `src/generate_data.py`. Each record is one renter "
               "considering one property, so a property can appear in several records.")
    r1, r2 = st.columns(2)
    with r1:
        show_fig(viz.plot_price_distribution(properties))
    with r2:
        show_fig(viz.plot_location_counts(properties))
    r3, r4 = st.columns(2)
    with r3:
        show_fig(viz.plot_property_types(properties))
    with r4:
        show_fig(viz.plot_target_distribution(properties))
    r5, r6 = st.columns(2)
    with r5:
        show_fig(viz.plot_rent_by_location(properties))
    with r6:
        show_fig(viz.plot_price_by_suitability(properties))
    with st.expander("View the cleaned dataset"):
        st.dataframe(properties[REQUIRED_COLUMNS], width="stretch", hide_index=True)
