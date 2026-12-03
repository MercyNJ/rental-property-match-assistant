"""Shared pytest fixtures: the prepared dataset and a model trained on it."""
import sys
from pathlib import Path

import pytest

# Make the `src` package importable however pytest is launched.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_pipeline import FEATURE_COLUMNS, get_target, prepare_data  # noqa: E402
from src.train import PRIMARY_MODEL, build_models  # noqa: E402


@pytest.fixture(scope="session")
def properties():
    df, _ = prepare_data()
    return df


@pytest.fixture(scope="session")
def model(properties):
    """A freshly trained model, so recommender tests don't depend on the saved file."""
    return build_models()[PRIMARY_MODEL].fit(properties[FEATURE_COLUMNS], get_target(properties))
