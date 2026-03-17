# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


import numpy as np

from paname.extraction_techniques.mia.loss import LossMIA
from paname.metrics.metrics import roc_auc, tpr_at_fpr
from paname.metrics.mia import MIAResult
from paname.signal_extraction.estimators.base import LossEstimator
from paname.zoo.entries.synthetic_classification_rf import synthetic_classification_randomforest
from paname.zoo.utils import build_scikit_dataloader


FPR = 0.05
TPR_MIN, TPR_MAX = 0.1, 0.3


def test_run_loss_mia():
    """Test LossMIA end-to-end with a classification model."""

    mia_dataset = synthetic_classification_randomforest.target_model_dataset
    estimator: LossEstimator = synthetic_classification_randomforest.model_wrapper  # type: ignore
    membership = mia_dataset["membership"]

    ## --- Run the MIA
    loss_mia = LossMIA(estimator)
    loss_mia.fit_mia(mia_dataset, build_scikit_dataloader)
    mia_scores = loss_mia.compute_mia_score(mia_dataset, build_scikit_dataloader)

    ## --- Basic assertions on MIA results
    assert len(mia_scores) == len(mia_dataset)
    assert np.all(np.isfinite(mia_scores))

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
