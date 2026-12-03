# Rental Property Match Assistant

House hunting in Nairobi usually means scrolling through dozens of listings that are over budget, in the wrong area or too small. I built this app to shorten that process. You enter where you live, where you'd like to rent, your budget and what you need in a home, and it returns a ranked shortlist of properties with a short explanation of why each one fits.

Behind the ranking is a Random Forest classifier I trained to estimate how suitable a property is for a particular renter.

**Live App:** https://nairobi-rental-match.streamlit.app/

**Demo Video:** https://youtu.be/lwRMvhp24ak

## Key Features

- Search by current location, preferred area, property type, minimum bedrooms and bathrooms, maximum rent in KSh and furnishing. Everything except your current location and budget can be left as "Any".
- Get the top 10 matches ranked by a suitability score, with rent, size and furnishing on each card.
- Open "Why this match?" on any card to see plain-language reasons, such as how far under budget it is and how far it is from where you live.
- Re-sort by score or rent, set a minimum score, or narrow results by type and location.
- When nothing matches, the app says why, using real numbers from the data (for example, the cheapest rent in the area you chose).
- Browse the model's evaluation results and charts of the dataset in two extra tabs.

## Technology Stack

| Area | Tools |
|---|---|
| Language | Python 3.12+ |
| Data and machine learning | pandas, NumPy, scikit-learn |
| Charts | matplotlib |
| Interface | Streamlit |
| Testing | pytest |

It needs no databases, paid services or API keys, and it is hosted on Streamlit Community Cloud.

## Dataset

The dataset is **synthetic**. I generated it with a script in this repository (`src/generate_data.py`), so none of the records are real listings or real renters, and the rents are my own estimates of how prices compare across areas, not market data.

It has 1,500 records covering 674 properties across 20 Nairobi-area locations, from Kilimani and Westlands to Rongai and Kitengela. Each record pairs one renter with one property. The property side covers location, type (apartment, maisonette, townhouse or bungalow), bedrooms (studio to 5), bathrooms, monthly rent and furnishing. The renter side covers their current area, budget, preferred area and type, minimum bedrooms and bathrooms, and furnishing preference.

The `suitable` label comes from a rule I wrote. Going over budget, being outside the preferred area or having too few bedrooms almost always makes a property unsuitable. A wrong type, too few bathrooms or the wrong furnishing lowers the chance, as do using more than 90% of the budget and being far from home. The label is then drawn at random from that probability, so similar renters don't always agree. About 29% of records are labelled suitable.

The project originally used a 50-record dataset in which rent alone almost decided the label. I replaced it so that suitability depends on several of the renter's requirements. The original file is kept in `data/raw/properties_original_50.csv` for reference.

## Machine Learning Approach

I compared three models: a majority-class baseline that always predicts the most common answer, Logistic Regression, and a Random Forest. All three share the same preprocessing pipeline, so the comparison only reflects the model itself.

Alongside the raw attributes, I added features that describe how well a property fits the renter. These include rent as a share of their budget, distance from their current area, and whether the location, type, bedrooms, bathrooms and furnishing match what they asked for. The same feature code runs during training and in the app, so the model sees identical inputs in both.

Because one property can appear in several records, I split the data by property. This means the model is never tested on a property it has already seen, which would inflate the scores.

### Why Random Forest

Suitability here doesn't change smoothly. A property goes from fine to unsuitable the moment the rent passes the budget, and distance only matters when the renter hasn't named an area. Logistic Regression can only add up weighted features, so it struggles with sudden cut-offs and with factors that only matter in combination. A Random Forest learns these as simple splits ("rent above budget?", "more than 20 km away?"), works directly with a mix of categories and numbers, and shows which features it relies on most. It beat Logistic Regression in all 15 test runs. I kept its settings simple and didn't tune them, so the results aren't tailored to this particular test data.

### How a recommendation is made

The app first applies your requirements as filters. It then pairs each remaining property with your location and preferences, scores it with the model, and ranks the results. All of this logic lives in `src/recommender.py`, separate from the Streamlit interface, so it can also be used directly:

```python
from src.data_pipeline import prepare_data
from src.recommender import Preferences, load_model, recommend

properties, _ = prepare_data()
model = load_model()

prefs = Preferences(current_location="Kasarani", max_budget=100_000, preferred_location="Kilimani")
result = recommend(model, properties, prefs, top_n=3)
```

`result.recommendations` holds the ranked properties with their scores and reasons. For this search, the top three are:

```text
#1 Kilimani Apartment, KSh 29,000, score 77%
#2 Kilimani Apartment, KSh 35,000, score 67%
#3 Kilimani Apartment, KSh 53,000, score 67%
```

## Architecture

```mermaid
flowchart LR
    GEN[generate_data.py<br/>synthetic data] --> CSV[(properties.csv)]
    CSV --> PIPE[data_pipeline.py<br/>clean + features]
    PIPE --> TRAIN[train.py<br/>train + evaluate]
    TRAIN --> MODEL[(Random Forest<br/>model + metrics)]
    PIPE --> REC[recommender.py<br/>filter, score, rank]
    MODEL --> REC
    REC --> APP[app.py<br/>Streamlit UI]
    USER([Renter]) <--> APP
```

Data generation and training run offline. At runtime, the app only loads the saved model and the CSV, so it starts quickly and needs no network access.

## Model Performance

Results are averaged over 15 runs of 5-fold cross-validation:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Majority-class baseline | 0.71 | 0.00 | 0.00 | 0.00 |
| Logistic Regression | 0.78 | 0.59 | 0.86 | 0.70 |
| Random Forest | 0.88 | 0.76 | 0.85 | 0.80 |

![Cross-validated metrics for the three models](outputs/visualisations/model_comparison_cv.png)

On a separate hold-out set of 367 records, the Random Forest scored almost the same (accuracy 0.87, F1 0.80).

What the numbers mean for a renter:

- **Accuracy alone is misleading.** The baseline is right 71% of the time without ever predicting "suitable", simply because most records are unsuitable. That's why I focus on precision, recall and F1.
- **Recall of 0.85:** the Random Forest finds about 85% of the properties that are genuinely suitable, so few good options are missed.
- **Precision of 0.76:** about three in four properties it calls suitable really are. The rest are false alarms, which is the main weakness.
- **Logistic Regression** finds slightly more suitable properties (recall 0.86), but only 59% of its picks are right, so it would show renters many more poor matches.

These scores measure how well the model recovers my labelling rule on synthetic data. They don't show how well it would serve real renters. Because the labels include randomness, even the rule itself only reaches an F1 of 0.83 on this data, so the Random Forest is close to the best achievable result here.

## Screenshots

Ranked recommendations for a renter in Kasarani looking in Kilimani:

![Recommendations](docs/screenshots/01-recommendations.jpeg)

Model evaluation tab:

![Model information](docs/screenshots/02-model-information.jpeg)

Dataset overview tab:

![Data insights](docs/screenshots/03-data-insights.jpeg)

## Getting Started

You'll need Python 3.12 or newer. Clone this repository, open a terminal in its folder, and run:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

Start the app:

```bash
streamlit run app.py
```

It opens at http://localhost:8501. The trained model is included, so there is no need to train it first.

Run the tests:

```bash
python -m pytest -q
```

To regenerate the dataset and retrain the model, run `python -m src.generate_data` and then `python -m src.train`.

## What I Learned

- **Accuracy can be misleading.** My baseline scored 71% accuracy without ever predicting a single suitable property, because most records are unsuitable. Precision, recall and F1 told me far more.
- **How you split the data matters.** Because the same property appears in several records, I had to split by property rather than by row. Otherwise the model would be tested on homes it had already seen, and the scores would look better than they really are.
- **Synthetic data has limits.** Generating my own data let me build and test the whole pipeline, but it can only show that the system works. Whether the recommendations actually help people would need real listings and real renter feedback.

## Limitations

- **Synthetic data.** The listings, prices and labels are generated, so the results only show that the pipeline works. To know whether the recommendations actually help people, I would need real listings and real renter feedback, such as which properties people viewed, shortlisted or rented.
- **Rough geography.** Distances are straight lines between approximate area centres, not travel times.
- **Limited coverage.** There are 20 areas and only a few stand-alone houses (22 bungalows and 33 townhouses), so some searches, such as a 4-bedroom bungalow in Karen, return nothing.
- **Basic listings.** There are no photos, addresses, amenities or live availability, and the app doesn't invent them.

Cases where the recommendations are likely to be less accurate:

- **Priorities the data doesn't capture.** The model only knows budget, location, size, type and furnishing. A renter who cares most about security, parking, schools or a specific commute route may disagree with the ranking.
- **Commutes.** A property that is close in a straight line can still be a long trip in traffic, and the model can't tell the difference.
- **Rare property types.** With few bungalows and townhouses to learn from, scores for them are less reliable than for apartments.
- **A narrow ranking signal.** Properties that break your requirements are filtered out before scoring. Among the rest, the score mostly reflects how comfortably the rent fits your budget and, if you didn't pick an area, how far the property is from home.
- **Optimistic scores.** The app recommends from the same properties the model was trained on, so its scores for them are likely more confident than they would be for new listings.
- **Scores as probabilities.** The score is a ranking signal. A 70% score doesn't mean a 70% chance that a real renter would take the property.

## Copyright

**Copyright © 2026. All rights reserved.** The source code and associated materials in this repository may not be copied, modified, distributed, or used commercially without prior written permission from the author.
