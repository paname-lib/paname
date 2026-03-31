# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

from paname.extraction_techniques.mia.reference_model import ReferenceLossMIA
from paname.metrics.metrics import calibrate_decision_threshold
from paname.metrics.mia import MIAResult
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceLanguageModelingWrapper
from paname.use_cases.pythia70m_wikitext import PYTHIA70M_WIKITEXT


def test_run_reference_loss_mia():
    """Test ReferenceLossMIA on Pythia-70M + WikiText with a pretrained reference model.

    Uses the same pretrained model as both target and reference to verify
    the pipeline mechanics (scores should be near zero when both models are identical).
    """
    use_case = PYTHIA70M_WIKITEXT

    # Target model
    target_model = use_case.target_model_factory()
    target_wrapper = use_case.model_wrapper(target_model, **use_case.model_wrapper_kwargs_factory())

    # Reference model (same architecture, loaded independently)
    ref_model = use_case.target_model_factory()
    ref_wrapper = use_case.model_wrapper(ref_model, **use_case.model_wrapper_kwargs_factory())

    # Audit dataset
    audit_dataset = use_case.target_model_dataset_factory()

    # Run ReferenceLossMIA
    reference_mia = ReferenceLossMIA(target_wrapper, ref_wrapper)
    mia_scores = reference_mia.compute_mia_score(audit_dataset, use_case.dataloader_builder)

    # Assertions
    assert len(mia_scores) == len(audit_dataset)
    assert np.all(np.isfinite(mia_scores))

    # With identical models, scores (ref_loss - target_loss) should be near zero
    assert np.allclose(mia_scores, 0.0, atol=1e-5), (
        f"Identical models should yield near-zero scores, got max abs: {np.max(np.abs(mia_scores))}"
    )


REFERENCE_MODEL_NAME = "EleutherAI/pythia-70m-deduped"
MAX_LENGTH = 512


def test_run_reference_loss_mia_with_distinct_reference():
    """Test ReferenceLossMIA with a genuinely different reference model.

    Target: pythia-70m (trained on The Pile)
    Reference: pythia-70m-deduped (trained on deduplicated Pile)

    These are distinct models with different weights, making this a realistic
    reference-based MIA scenario.
    """
    use_case = PYTHIA70M_WIKITEXT

    # Target model (pythia-70m)
    target_model = use_case.target_model_factory()
    target_wrapper = use_case.model_wrapper(target_model, **use_case.model_wrapper_kwargs_factory())

    # Reference model (pythia-70m-deduped — different training data)
    ref_model = AutoModelForCausalLM.from_pretrained(REFERENCE_MODEL_NAME)
    ref_tokenizer = AutoTokenizer.from_pretrained(REFERENCE_MODEL_NAME, model_max_length=MAX_LENGTH)
    if ref_tokenizer.pad_token is None:
        ref_tokenizer.pad_token = ref_tokenizer.eos_token
        ref_model.config.pad_token_id = ref_model.config.eos_token_id
    ref_wrapper = HuggingfaceLanguageModelingWrapper(ref_model, ref_tokenizer, mlm=False)

    # Audit dataset
    audit_dataset = use_case.target_model_dataset_factory()
    membership = np.array(audit_dataset["membership"])

    # Run ReferenceLossMIA
    reference_mia = ReferenceLossMIA(target_wrapper, ref_wrapper)
    mia_scores = reference_mia.compute_mia_score(audit_dataset, use_case.dataloader_builder)

    # Basic validity
    assert len(mia_scores) == len(audit_dataset)
    assert np.all(np.isfinite(mia_scores))

    # With distinct models, scores should NOT all be zero
    assert not np.allclose(mia_scores, 0.0, atol=1e-5), "Distinct models should yield non-zero scores"

    # Metrics
    nonmember_scores = mia_scores[membership == 0]
    threshold = calibrate_decision_threshold(nonmember_scores, fpr=0.05)
    predictions = mia_scores > threshold

    tp = np.sum(predictions & (membership == 1))
    fp = np.sum(predictions & (membership == 0))
    tpr = tp / np.sum(membership == 1)
    fpr = fp / np.sum(membership == 0)

    assert fpr <= 0.05 + 1e-6

    results = MIAResult(membership, mia_scores)
    print(results)
