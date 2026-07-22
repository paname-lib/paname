# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Tests for scoring MIAs from precomputed signals (compute_mia_score_from_signals)."""

import inspect

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from paname.extraction_techniques.mia.lira import LiRA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.rmia import RMIA, RMIAState
from paname.extraction_techniques.mia.shokri2017 import DirectAttackModelMIA, LearnedMIAState
from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.signal_extraction.extractors import LossExtractor
from paname.utils.modality_specific import get_zlib_entropy


def test_loss_mia_score_from_signals():
    loss = np.array([0.1, 2.5, 0.0])

    scores = LossMIA.compute_mia_score_from_signals(loss)

    np.testing.assert_array_equal(scores, -loss)


def test_perplexity_mia_score_from_signals():
    causal_logprobs = [np.array([-0.5, -1.5]), np.array([-2.0])]

    scores = PerplexityMIA.compute_mia_score_from_signals(causal_logprobs)

    expected = -np.exp(-np.array([-1.0, -2.0]))
    np.testing.assert_allclose(scores, expected)


def test_min_k_prob_mia_score_from_signals():
    causal_logprobs = [np.array([-3.0, -1.0, -2.0, -4.0])]

    mia = MinKProbMIA(model_wrapper=None, k=50)  # type: ignore[arg-type]
    scores = mia.compute_mia_score_from_signals(causal_logprobs)

    # 50% least likely tokens: [-4.0, -3.0]
    np.testing.assert_allclose(scores, [-3.5])
    # Precomputed (possibly cached) signals must not be mutated by scoring
    np.testing.assert_array_equal(causal_logprobs[0], [-3.0, -1.0, -2.0, -4.0])


def test_zlib_mia_score_from_signals():
    causal_logprobs = [np.array([-1.0, -3.0])]
    text = ["some sample text"]

    scores = ZlibMIA.compute_mia_score_from_signals(causal_logprobs, text)

    expected = -np.exp(2.0) / get_zlib_entropy(text)
    np.testing.assert_allclose(scores, expected)


def test_reference_based_mia_score_from_signals():
    target_loss = np.array([0.5, 2.0])
    reference_loss = np.array([1.5, 1.0])

    scores = ReferenceBasedMIA.compute_mia_score_from_signals(target_loss, reference_loss)

    np.testing.assert_array_equal(scores, [1.0, -1.0])


def test_neighborhood_mia_score_from_signals():
    original_loss = np.array([1.0, 2.0])
    neighbor_losses = np.array([[2.0, 4.0], [1.0, 3.0]])

    scores = NeighborhoodMIA.compute_mia_score_from_signals(original_loss, neighbor_losses)

    np.testing.assert_array_equal(scores, [2.0, 0.0])


def test_noise_label_only_mia_score_from_signals():
    true_labels = np.array([0, 1])
    perturbed_predicted_labels = np.array([[0, 1], [0, 0], [1, 0], [0, 1]])  # (n_queries=4, n_samples=2)

    scores = NoiseLabelOnlyMIA.compute_mia_score_from_signals(true_labels, perturbed_predicted_labels)

    np.testing.assert_array_equal(scores, [0.75, 0.5])


def test_lira_score_from_signals_offline():
    """Offline LiRA: for the same shadow distribution, a target favouring the true
    class more strongly must yield a higher (less extreme vs OUT distribution) score."""

    lira = LiRA(model_wrapper=None, shadow_model_pool=None, online=False)  # type: ignore[arg-type]

    rng = np.random.default_rng(0)
    labels = np.array([0, 0])
    # Same shadow logits distribution for both samples: (n_shadow=8, n_samples=2, n_classes=2)
    shadow_sample_logits = rng.normal(loc=0.0, scale=1.0, size=(8, 1, 2))
    shadow_logits = np.repeat(shadow_sample_logits, repeats=2, axis=1)
    # Sample 1 favours its true class much more strongly than sample 0
    target_logits = np.array([[-1.0, 0.0], [2.0, 0.0]])

    scores = lira.compute_mia_score_from_signals(target_logits, shadow_logits, labels)

    assert scores.shape == (2,)
    assert scores[1] > scores[0]


def test_rmia_score_from_signals_offline():
    """Offline RMIA: for the same shadow distribution, a target favouring the true
    class more strongly must yield a higher score against the fitted ratio_z."""

    rmia = RMIA(model_wrapper=None, shadow_model_pool=None, online=False)  # type: ignore[arg-type]
    rmia._state = RMIAState(shadow_model_pool=None, ratio_z=np.array([0.5, 1.0, 2.0]))  # type: ignore[arg-type]

    labels = np.array([0, 0])
    # Same shadow logits distribution for both samples: (n_shadow=4, n_samples=2, n_classes=2)
    rng = np.random.default_rng(0)
    shadow_sample_logits = rng.normal(loc=0.0, scale=1.0, size=(4, 1, 2))
    shadow_logits = np.repeat(shadow_sample_logits, repeats=2, axis=1)
    # Sample 1 favours its true class much more strongly than sample 0
    target_logits = np.array([[-2.0, 2.0], [4.0, -4.0]])

    scores = rmia.compute_mia_score_from_signals(target_logits, shadow_logits, labels)

    assert scores.shape == (2,)
    assert scores[1] > scores[0]


def test_direct_attack_model_mia_score_from_signals():
    """Scoring from precomputed signals must match the fitted binary classifier's probabilities."""

    signal_extractor = LossExtractor()
    mia = DirectAttackModelMIA(model_wrapper=None, signal_extractor=signal_extractor)  # type: ignore[arg-type]

    binary_classifier = RandomForestClassifier(n_estimators=5, random_state=0)
    binary_classifier.fit(np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([0, 0, 1, 1]))
    mia._state = LearnedMIAState(binary_classifier=binary_classifier, signal_extractor=signal_extractor)

    target_signals = np.array([[0.5], [2.5]])
    scores = mia.compute_mia_score_from_signals(target_signals)

    np.testing.assert_array_equal(scores, binary_classifier.predict_proba(target_signals)[:, 1])


def _required_signal_parameters(from_signals_method) -> set[str]:
    """Parameter names of compute_mia_score_from_signals that must be fed with signals
    (excludes self and defaulted parameters such as non-signal metadata)."""
    signature = inspect.signature(from_signals_method)
    return {
        name
        for name, parameter in signature.parameters.items()
        if name != "self" and parameter.default is inspect.Parameter.empty
    }


def test_signal_requirements_match_from_signals_parameters():
    """The keys of signal_requirements must match the required parameter names of
    compute_mia_score_from_signals, so a runner can call
    mia.compute_mia_score_from_signals(**signals)."""

    mia_classes = (
        LossMIA,
        PerplexityMIA,
        MinKProbMIA,
        ZlibMIA,
        ReferenceBasedMIA,
        LiRA,
        RMIA,
        NeighborhoodMIA,
        NoiseLabelOnlyMIA,
    )
    for mia_class in mia_classes:
        required = _required_signal_parameters(mia_class.compute_mia_score_from_signals)
        assert set(mia_class.signal_requirements) == required, mia_class.__name__

    # Attack-model MIAs declare their requirements per instance (extractor chosen at construction)
    direct_mia = DirectAttackModelMIA(model_wrapper=None, signal_extractor=LossExtractor())  # type: ignore[arg-type]
    required = _required_signal_parameters(direct_mia.compute_mia_score_from_signals)
    assert set(direct_mia.signal_requirements) == required
