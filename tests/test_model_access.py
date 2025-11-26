# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from paname.estimator.scikitlearn import ScikitLearnEstimator


@pytest.fixture(name="synthetic_data_and_model")
def fixture_synthetic_data_and_model():
    # Create a simple classification dataset
    X, y = make_classification(
        n_samples=200, n_features=10, n_informative=5, n_redundant=2, n_classes=3, random_state=42
    )
    # Split into train and test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5, random_state=42)
    # Train a model
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    # Wrap the model
    wrapped_model = ScikitLearnEstimator(model)
    # Return all objects for use in tests
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "model": model,
        "wrapped_model": wrapped_model,
    }


def test_scikit_learn_access_1_sample(synthetic_data_and_model):
    data = synthetic_data_and_model

    # Test the model access methods on a few samples
    sample_idx = 0

    proba = data["wrapped_model"].get_probabilities(data["X_train"][sample_idx])
    print(f"Sample {sample_idx} probabilities: {proba}")

    logits = data["wrapped_model"].get_logits(data["X_train"][sample_idx])
    print(f"Sample {sample_idx} logits: {logits}")

    loss = data["wrapped_model"].get_loss(data["X_train"][sample_idx], data["y_train"][sample_idx])
    print(f"Sample {sample_idx} loss: {loss}")


def test_scikit_learn_access_N_sample(synthetic_data_and_model):
    data = synthetic_data_and_model

    # Test the model access methods on a few samples
    sample_idx = [0, 1, 2]

    proba = data["wrapped_model"].get_probabilities(data["X_train"][sample_idx])
    print(f"Sample {sample_idx} probabilities: {proba}")

    logits = data["wrapped_model"].get_logits(data["X_train"][sample_idx])
    print(f"Sample {sample_idx} logits: {logits}")

    loss = data["wrapped_model"].get_loss(data["X_train"][sample_idx], data["y_train"][sample_idx])
    print(f"Sample {sample_idx} loss: {loss}")
