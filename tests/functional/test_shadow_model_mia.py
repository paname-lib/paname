# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


import dataclasses

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from paname.extraction_techniques.mia.shokri2017 import ShadowAttackModelMIA
from paname.io.dataset import MIADataset
from paname.metrics.metrics import roc_auc, tpr_at_fpr
from paname.metrics.mia import MIAResult
from paname.signal_extraction.extractors import LossExtractor
from paname.zoo.entries import synthetic_classification_randomforest
from paname.zoo.utils import get_x_y_membership_from_sklearn_mia_dataset


FPR = 0.05
TPR_MIN, TPR_MAX = 0.1, 0.4
N_SHADOW_MODELS = 6


@pytest.fixture
def zoo_entry(tmp_path):
    """For speedup with only 6 shadow + tmp_path automacilly cleaned up after test by pytest."""
    return dataclasses.replace(
        synthetic_classification_randomforest,
        n_shadow=N_SHADOW_MODELS,
        shadow_cache_dir=str(tmp_path),
    )


def test_compute_mia_score_without_fit_raises(zoo_entry):
    mia_dataset = zoo_entry.target_model_dataset
    target_estimator = zoo_entry.model_wrapper
    dataloader_builder = zoo_entry.dataloader_builder
    shadow_model_pool = zoo_entry.shadow_model_pool

    # Instantiate MIA
    loss_signal = LossExtractor()
    mia = ShadowAttackModelMIA(
        estimator=target_estimator,
        shadow_model_pool=shadow_model_pool,
        signal_extractor=loss_signal,
    )

    # Attempting to compute MIA scores without fitting should raise NotFittedError
    with pytest.raises(NotFittedError, match="must be fitted"):
        mia.compute_mia_score(mia_dataset, dataloader_builder)


def test_shadow_attack_model_mia(zoo_entry):
    mia_dataset = zoo_entry.target_model_dataset
    target_estimator = zoo_entry.model_wrapper
    dataloader_builder = zoo_entry.dataloader_builder
    shadow_model_pool = zoo_entry.shadow_model_pool
    membership = mia_dataset["membership"]

    loss_extractor = LossExtractor()
    mia = ShadowAttackModelMIA(
        estimator=target_estimator,
        shadow_model_pool=shadow_model_pool,
        signal_extractor=loss_extractor,
    )

    ## --- Run the MIA

    # Fit (trains the binary classifier on shadow signals)
    # Must pass the same dataset the shadow pool was trained on (full target_model_dataset)
    mia.fit_mia(mia_dataset, dataloader_builder)

    # Score
    mia_scores = mia.compute_mia_score(mia_dataset, dataloader_builder)

    ## --- Basic assertions on MIA results

    n_samples = len(mia_dataset)

    # Scores should be one per sample
    assert len(mia_scores) == n_samples

    # Scores should be probabilities in [0, 1]
    assert np.all(mia_scores >= 0.0)
    assert np.all(mia_scores <= 1.0)

    ## --- Metrics assertions on MIA results

    # Compute metrics
    result = MIAResult(
        membership,
        mia_scores,
        metrics={
            "AUC": roc_auc,
            f"TPR@{FPR:.0%}FPR": lambda labels, preds: tpr_at_fpr(labels, preds, fpr=FPR),
        },
    )

    # Assess significantly better than random overall
    assert result.metrics["AUC"] > 0.6

    # Assess significantly better than random at low FPR (0.05)
    tpr = result.metrics[f"TPR@{FPR:.0%}FPR"]
    assert TPR_MIN < tpr < TPR_MAX, f"TPR@{FPR:.0%}FPR={tpr:.3f} not in ({TPR_MIN}, {TPR_MAX})"
