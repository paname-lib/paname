# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import logging
from typing import Any, Sequence

import numpy as np
import torch
from datasets import Dataset as ArrowDataset
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from paname.attacks.mia.shadow_mia import ShadowMIA
from paname.attacks.mia.shadow_training import ShadowTraining
from paname.estimator.base import LossEstimator
from paname.io.dataset import MIADataset


# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("shadow_mia_script")

# --- Types and Wrappers ---

ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchLoss = Sequence[float]


class ScikitLearnRegressionLossEstimator(LossEstimator[ScikitBatch, BatchLoss]):
    def __init__(self, model: RandomForestRegressor) -> None:
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> BatchLoss:
        x, y = batch
        y_hat = self.model.predict(x)
        # return squared error as loss
        return list((y - y_hat) ** 2)


# --- Helpers ---


def get_dataloader(dataset: MIADataset, batch_size: int = 32) -> DataLoader:
    def data_collate(batch: Any) -> ScikitBatch:
        x_batch = torch.stack([item["x"] for item in batch]).numpy()
        y_batch = torch.stack([item["y"] for item in batch]).numpy()
        return x_batch, y_batch

    arrow_dataset = dataset.dataset
    arrow_dataset = arrow_dataset.with_format("torch")
    return DataLoader(arrow_dataset, batch_size=batch_size, collate_fn=data_collate)


# --- Callbacks for Shadow Training ---


def model_factory() -> ScikitLearnRegressionLossEstimator:
    # Create a fresh model wrapper with an untrained sklearn model
    model = RandomForestRegressor(max_depth=5, random_state=None)
    return ScikitLearnRegressionLossEstimator(model)


def shadow_trainer(
    estimator: ScikitLearnRegressionLossEstimator, dataset: MIADataset
) -> ScikitLearnRegressionLossEstimator:
    # Convert dataset to numpy for sklearn
    # Note: In a real scenario with large data, we wouldn't load everything into memory like this
    # but for this script and sklearn it's fine.
    # We use a large batch size to get all data
    loader = get_dataloader(dataset, batch_size=len(dataset))
    X, y = next(iter(loader))

    estimator.model.fit(X, y)
    return estimator


# --- Callbacks for Attack Model ---


def attack_trainer(attack_model: RandomForestClassifier, dataset: MIADataset) -> RandomForestClassifier:
    signals = [x["signal"] for x in dataset.dataset]
    labels = [x["membership"] for x in dataset.dataset]

    X = np.array(signals).reshape(-1, 1)
    y = np.array(labels)

    attack_model.fit(X, y)
    logger.info(f"Attack model trained. Classes: {attack_model.classes_}")
    return attack_model


def attack_scorer(attack_model: RandomForestClassifier, dataset: MIADataset) -> Sequence[float]:
    signals = [x["signal"] for x in dataset.dataset]
    X = np.array(signals).reshape(-1, 1)

    # Predict probability of member class (1)
    probs = attack_model.predict_proba(X)
    # Assume binary classification
    return probs[:, 1].tolist()


if __name__ == "__main__":
    logger.info("Generating data...")
    X, y = make_regression(n_samples=1000, n_features=20, noise=0.1, random_state=42)

    # Create a target dataset (simulating available data for attacker)
    # In shadow MIA, the attacker typically has access to a reference dataset
    # from the same distribution to train shadow models.
    # We'll use the whole generated data as the "available population"
    ds = ArrowDataset.from_dict({"x": X, "y": y})
    # Add dummy membership column required by MIADataset
    ds = ds.map(lambda x: {"membership": 0})
    mia_dataset = MIADataset(ds)

    logger.info("Initializing Target Model...")
    # Train a target model on a subset (half of the data)
    # This simulates the "real" target model we want to attack
    indices = list(range(len(ds)))
    target_train_indices = indices[:500]
    target_test_indices = indices[500:]

    target_dataset = mia_dataset.select(target_train_indices)
    target_model_wrapper = model_factory()  # Fresh untrained
    target_model_wrapper = shadow_trainer(target_model_wrapper, target_dataset)  # Train it

    logger.info("Target model trained.")

    # Now setup Shadow MIA
    # The attacker allows shadow training on the reference dataset `mia_dataset`.
    # Ideally, `mia_dataset` should be disjoint from `target_dataset` if we want to simulate
    # strictly "shadow" data, OR it can overlap if valid assumptions allow.
    # Standard Shadow MIA uses a dataset from same distribution.
    # We will use the *same* `mia_dataset` (population) for shadow training.

    shadow_training = ShadowTraining(
        model_factory=model_factory, trainer=shadow_trainer, split_ratio=0.5  # Shadow models trained on 50% splits
    )

    attack_model = RandomForestClassifier(max_depth=2, random_state=42)

    shadow_mia = ShadowMIA(
        estimator=target_model_wrapper,
        shadow_training=shadow_training,
        attack_model=attack_model,
        attack_trainer=attack_trainer,
        attack_scorer=attack_scorer,
        n_shadow_models=5,  # Keep it small for demo
    )

    logger.info("Running Shadow MIA Attack...")
    # We "fit" the attack: this trains shadow models and then the attack model
    shadow_mia.fit_mia(mia_dataset, get_dataloader)

    logger.info("Attack trained. Computing scores on target members vs non-members...")

    # We test on the original split used for Target Model
    # Members: 0-499, Non-Members: 500-999
    # We reconstruct a dataset with correct ground truth labels for verification

    def add_ground_truth(sample, idx):
        sample["membership"] = 1 if idx < 500 else 0
        return sample

    eval_ds = ds.map(add_ground_truth, with_indices=True)
    eval_mia_ds = MIADataset(eval_ds)

    scores = shadow_mia.compute_mia_score(eval_mia_ds, get_dataloader)

    # Analyze results
    member_scores = scores[:500]
    non_member_scores = scores[500:]

    logger.info(f"Mean Score Members: {np.mean(member_scores):.4f}")
    logger.info(f"Mean Score Non-Members: {np.mean(non_member_scores):.4f}")

    from sklearn.metrics import roc_auc_score

    ground_truth = [1] * 500 + [0] * 500
    auc = roc_auc_score(ground_truth, scores)
    logger.info(f"Attack AUC: {auc:.4f}")
