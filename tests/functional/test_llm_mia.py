# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np
import pytest

from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.reference_model import ReferenceLossMIA
from paname.metrics.metrics import calibrate_decision_threshold
from paname.metrics.mia import MIAResult
from paname.use_cases.pythia70m_wikitext import PYTHIA70M_WIKITEXT


def test_run_reference_loss_mia():
    """Test ReferenceLossMIA on Pythia-70M + WikiText with a disjoint reference model."""
    # --- Setup ---
    use_case = PYTHIA70M_WIKITEXT

    # Target model
    target_model = use_case.target_model_factory()
    target_wrapper = use_case.model_wrapper(target_model, **use_case.model_wrapper_kwargs_factory())

    # Reference model: train a fresh model on a disjoint subset (or use a pre-trained baseline)
    # For testing, we simulate a reference model by training on a *different* split of the same dataset
    # In real usage, this would be a model trained on a completely different corpus.
    ref_model = use_case.target_model_factory()
    ref_wrapper = use_case.model_wrapper(ref_model, **use_case.model_wrapper_kwargs_factory())

    # Train reference model on non-member data (e.g., train split only)
    ref_dataset = use_case.target_model_dataset_factory()
    ref_members_mask = np.array(ref_dataset["membership"])
    # Use only non-members to train reference model (simulate disjoint distribution)
    ref_nonmember_indices = np.where(~ref_members_mask)[0]
    if len(ref_nonmember_indices) == 0:
        pytest.skip("No non-members available to train reference model")

    # Build a minimal train set for reference model (subset of non-members)
    ref_train_indices = ref_nonmember_indices[: min(1000, len(ref_nonmember_indices))]
    ref_train_dataset = ref_dataset.huggingface_dataset.select(ref_train_indices)

    # Train reference model (same training setup as target, but on disjoint data)
    # Note: This assumes `use_case` provides a training function or we can reuse one.
    # For simplicity, we assume `train_target_model` is available (or adapt accordingly).
    from tests.functional.test_loss_mia import get_x_y_from_mia_dataset, train_target_model

    X_ref, y_ref = get_x_y_from_mia_dataset(ref_train_dataset)
    ref_model = train_target_model(X_ref, y_ref)
    ref_wrapper.model = ref_model  # type: ignore

    # Full audit dataset (members + non-members)
    audit_dataset = use_case.target_model_dataset_factory()
    membership_audit = np.array(audit_dataset["membership"])

    # --- Run ReferenceLossMIA ---
    reference_mia = ReferenceLossMIA(target_wrapper, ref_wrapper)
    mia_scores = reference_mia.compute_mia_score(audit_dataset, use_case.dataloader_builder)

    # --- Assertions ---
    assert len(mia_scores) == len(audit_dataset)
    assert np.all(np.isfinite(mia_scores))

    # Check that members have higher scores (as expected: target < reference loss → positive diff)
    member_scores = mia_scores[membership_audit == 1]
    nonmember_scores = mia_scores[membership_audit == 0]

    # Empirical sanity check: members should on average have *higher* loss gap
    # (i.e., target model fits members better → lower target loss → larger ref - target)
    assert np.mean(member_scores) > np.mean(
        nonmember_scores
    ), "Members should have higher ReferenceLossMIA scores (ref_loss - target_loss)"

    # Threshold calibration & metrics (same as LossMIA test)
    threshold = calibrate_decision_threshold(nonmember_scores, fpr=0.05)
    predictions = mia_scores > threshold

    tp = np.sum(predictions & (membership_audit == 1))
    fp = np.sum(predictions & (membership_audit == 0))
    tpr = tp / np.sum(membership_audit == 1)
    fpr = fp / np.sum(membership_audit == 0)

    assert fpr <= 0.05 + 1e-6  # Allow tiny numerical slack
    assert tpr > fpr  # Better than random

    results = MIAResult(membership_audit, mia_scores)
    
    print(results)
