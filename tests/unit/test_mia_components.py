# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Attack coordination through public methods, using batches and doubles only."""

from typing import Self
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from scipy.stats import norm
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from torch.utils.data import DataLoader

from paname.config import EPSILON
from paname.extraction_techniques.mia.attack_model import DirectAttackModelMIA
from paname.extraction_techniques.mia.gradient import GradientMIA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.extraction_techniques.mia.min_k_prob import MinKProbMIA
from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.extraction_techniques.mia.noise_label_only import NoiseLabelOnlyMIA
from paname.extraction_techniques.mia.perplexity import PerplexityMIA
from paname.extraction_techniques.mia.reference_based import ReferenceBasedMIA
from paname.extraction_techniques.mia.shadow_models.attacks.attack_model import AttackModelWithShadowModelsMIA
from paname.extraction_techniques.mia.shadow_models.attacks.lira import LiRA
from paname.extraction_techniques.mia.shadow_models.attacks.rmia import RMIA
from paname.extraction_techniques.mia.shadow_models.pools.local_model import LocalModelShadowModelPool
from paname.io.dataset import MIADataset
from paname.perturbators.base import PerturbationResult
from paname.signal_extraction.extractors import LogitsExtractor
from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    LogitsAndTrueLabelModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
    TrueAndPredictedLabelModelWrapper,
)


class RecordingClassifier(BaseEstimator):
    """Sklearn-compatible double: record fit inputs, return fixed probabilities."""

    features_: np.ndarray
    membership_: np.ndarray

    def fit(self, X: np.ndarray, y: np.ndarray) -> Self:
        self.features_ = X.copy()
        self.membership_ = y.copy()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack((1 - X[:, 0] / 10, X[:, 0] / 10))


@pytest.mark.parametrize("attack_type", [LossMIA, ReferenceBasedMIA])
def test_loss_acquisition_preserves_batch_order_and_reference_selection(attack_type):
    target = Mock(spec=LossModelWrapper)
    target.get_loss.side_effect = [np.array([1.0, 2.0]), np.array([3.0])]
    dataset = Mock(spec=MIADataset)
    batches = [Mock(name="first_batch"), Mock(name="last_batch")]
    builder = Mock(return_value=batches)
    reference = None
    if attack_type is ReferenceBasedMIA:
        reference = Mock(spec=LossModelWrapper)
        reference.get_loss.side_effect = [np.array([4.0, 6.0]), np.array([2.0])]
        attack = attack_type(target, reference)
        expected = [3.0, 4.0, -1.0]
    else:
        attack = attack_type(target)
        expected = [-1.0, -2.0, -3.0]

    assert attack.requires_fitting is False
    attack.fit_mia(dataset, builder)
    target.get_loss.assert_not_called()
    builder.assert_not_called()
    np.testing.assert_array_equal(attack.compute_mia_score(dataset, builder), expected)
    assert [call.args[0] for call in target.get_loss.call_args_list] == batches
    if attack_type is ReferenceBasedMIA:
        assert reference is not None
        assert [call.args[0] for call in reference.get_loss.call_args_list] == batches


def test_gradient_acquisition_flattens_each_sample_before_l2_norm():
    wrapper = Mock(spec=LossGradientModelWrapper)
    wrapper.get_loss_gradient_wrt_last_layer.side_effect = [
        np.array([[[3.0, 4.0]], [[0.0, 0.0]]]),
        np.array([[[5.0, 12.0]]]),
    ]
    builder = Mock(return_value=[Mock(), Mock()])

    scores = GradientMIA(wrapper).compute_mia_score(Mock(spec=MIADataset), builder)

    np.testing.assert_array_equal(scores, [-5.0, 0.0, -13.0])


@pytest.mark.parametrize("k, expected", [(25, [-4.0, -8.0]), (100, [-2.5, -6.0])])
def test_min_k_forwards_instance_parameter_and_preserves_ragged_batches(k, expected):
    wrapper = Mock(spec=ActualCausalLogProbsWrapper)
    wrapper.get_causal_logprobs.side_effect = [
        [np.array([-1.0, -4.0, -2.0, -3.0])],
        [np.array([-4.0, -8.0])],
    ]
    attack = MinKProbMIA(wrapper, k=k)

    scores = attack.compute_mia_score(Mock(spec=MIADataset), Mock(return_value=[Mock(), Mock()]))

    np.testing.assert_array_equal(scores, expected)


def test_perplexity_acquisition_keeps_ragged_sequences_in_sample_order():
    wrapper = Mock(spec=ActualCausalLogProbsWrapper)
    wrapper.get_causal_logprobs.side_effect = [
        [np.log(np.array([0.5])), np.log(np.array([0.25, 0.25]))],
        [np.log(np.array([0.125]))],
    ]

    scores = PerplexityMIA(wrapper).compute_mia_score(
        Mock(spec=MIADataset),
        Mock(return_value=[Mock(), Mock()]),
    )

    np.testing.assert_allclose(scores, [-2.0, -4.0, -8.0])


@pytest.mark.parametrize("neighbors_batch_size", [1, 3, 10])
def test_neighborhood_batches_and_masks_keep_neighbors_aligned(neighbors_batch_size):
    losses = {"a": 1.0, "b": 2.0, "c": 3.0, "a1": 4.0, "b1": 6.0, "c1": 8.0, "a2": 6.0, "c2": 10.0, "": 100.0}
    wrapper = Mock(spec=LossModelWrapper)
    wrapper.get_loss.side_effect = lambda batch: np.array([losses[text] for text in batch["text"]])
    perturbator = Mock()
    perturbator.perturbate.side_effect = [
        PerturbationResult(
            ({"text": ["a1", "b1"]}, {"text": ["a2", ""]}),
            (np.array([True, True]), np.array([True, False])),
        ),
        PerturbationResult(
            ({"text": ["c1"]}, {"text": ["c2"]}),
            (np.array([True]), np.array([True])),
        ),
    ]
    batches = [{"text": ["a", "b"]}, {"text": ["c"]}]
    attack = NeighborhoodMIA(
        wrapper, num_neighbor=2, custom_neighbor_perturbator=perturbator, neighbors_batch_size=neighbors_batch_size
    )

    scores = attack.compute_mia_score(Mock(spec=MIADataset), Mock(return_value=batches))

    np.testing.assert_array_equal(scores, [4.0, 4.0, 6.0])
    assert [call.args[0] for call in perturbator.perturbate.call_args_list] == batches
    assert all(call.kwargs == {"num_perturb": 2} for call in perturbator.perturbate.call_args_list)


def test_noise_label_acquisition_keeps_perturbations_aligned_across_batches():
    wrapper = Mock(spec=TrueAndPredictedLabelModelWrapper)
    wrapper.get_true_labels.side_effect = [np.array([0, 1]), np.array([0])]
    wrapper.get_predicted_labels.side_effect = [np.array([0, 1]), np.array([1, 1]), np.array([1]), np.array([1])]
    perturbator = Mock()
    perturbator.perturbate.side_effect = [PerturbationResult((Mock(), Mock())), PerturbationResult((Mock(), Mock()))]
    attack = NoiseLabelOnlyMIA(wrapper, perturbator=perturbator, num_perturb=2)

    scores = attack.compute_mia_score(Mock(spec=MIADataset), Mock(return_value=[Mock(), Mock()]))

    np.testing.assert_array_equal(scores, [0.5, 1.0, 0.0])


@pytest.mark.parametrize("shadow", [False, True], ids=["direct", "shadow"])
def test_learned_attack_fits_clone_with_aligned_features_and_membership(shadow):
    wrapper = Mock(spec=LogitsModelWrapper)
    wrapper.get_logits.side_effect = [np.array([[2.0, 3.0], [7.0, 8.0]])] * 2
    dataset = Mock(spec=MIADataset)
    dataset.membership = np.array([True, False])
    builder = Mock(return_value=[Mock()])
    blueprint = RecordingClassifier()
    pool = None
    if shadow:
        pool = Mock(spec=LocalModelShadowModelPool)
        pool.resampling_details = Mock(membership_masks_array=np.array([[True, False], [False, True]]))
        pool.get_signals.return_value = (np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[5.0, 6.0], [7.0, 8.0]]))
        attack = AttackModelWithShadowModelsMIA(wrapper, pool, LogitsExtractor(), blueprint)
        expected_features, expected_labels = [[1, 2], [3, 4], [5, 6], [7, 8]], [1, 0, 0, 1]
    else:
        attack = DirectAttackModelMIA(wrapper, LogitsExtractor(), blueprint)
        expected_features, expected_labels = [[2, 3], [7, 8]], [True, False]

    assert attack.is_fitted is False
    with pytest.raises(NotFittedError):
        attack.compute_mia_score(dataset, builder)
    builder.assert_not_called()

    attack.fit_mia(dataset, builder)

    assert attack.is_fitted is True
    classifier = attack.state.binary_classifier
    assert isinstance(classifier, RecordingClassifier)
    assert classifier is not blueprint
    assert not hasattr(blueprint, "features_")
    np.testing.assert_array_equal(classifier.features_, expected_features)
    np.testing.assert_array_equal(classifier.membership_, expected_labels)
    np.testing.assert_array_equal(attack.compute_mia_score(dataset, builder), [0.2, 0.7])
    if shadow:
        assert pool is not None
        pool.assert_same_training_dataset_size.assert_called_once_with(dataset)


@pytest.mark.parametrize("attack_type", [LiRA, RMIA])
def test_likelihood_attack_rejects_scoring_before_fit(attack_type):
    builder = Mock()
    attack = attack_type(Mock(spec=LogitsAndTrueLabelModelWrapper), Mock(spec=LocalModelShadowModelPool))

    with pytest.raises(NotFittedError):
        attack.compute_mia_score(Mock(spec=MIADataset), builder)

    assert attack.is_fitted is False
    builder.assert_not_called()


@pytest.fixture(name="likelihood_inputs")
def fixture_likelihood_inputs():
    wrapper = Mock(spec=LogitsAndTrueLabelModelWrapper)
    logits = np.log([[0.25, 0.75], [0.75, 0.25]])
    wrapper.get_logits.side_effect = lambda indices: logits[indices.numpy()]
    wrapper.get_true_labels.side_effect = lambda indices: np.zeros(len(indices), dtype=int)
    pool = Mock(spec=LocalModelShadowModelPool)
    pool.n_shadow = 2
    pool.resampling_details = Mock(membership_masks_array=np.array([[True, False], [False, True]]))
    pool.get_signals.return_value = (np.log([[0.25, 0.75], [0.5, 0.5]]), np.log([[0.75, 0.25], [0.25, 0.75]]))
    dataset = MagicMock(spec=MIADataset)
    dataset.__len__.return_value = 2
    indices = MagicMock(spec=range)
    indices.__len__.return_value = 2
    indices.__getitem__.side_effect = lambda index: index
    builder = Mock(side_effect=lambda _: DataLoader(indices, batch_size=1, shuffle=False))
    return wrapper, pool, dataset, builder


@pytest.mark.parametrize("online", [False, True])
def test_rmia_transductive_fit_uses_shadow_masks_and_records_reference_ratios(online, likelihood_inputs):
    wrapper, pool, dataset, builder = likelihood_inputs
    attack = RMIA(
        wrapper, pool, online=online, temperature=1.0, offline_a=0.0, gamma=1.0, epsilon=EPSILON, z_sample_fraction=1.0
    )

    scores = attack.fit_compute_mia_score(dataset, builder)

    assert attack.is_fitted is True
    np.testing.assert_allclose(attack.state.ratio_z, [0.5, 2.0] if online else [2 / 7, 1.0])
    np.testing.assert_array_equal(scores, [0.0, 0.5])
    pool.assert_same_training_dataset_size.assert_called_once_with(dataset)


@pytest.mark.parametrize("attack_type", [LiRA, RMIA])
def test_likelihood_fit_then_score_uses_separate_audit_inputs(attack_type, likelihood_inputs):
    wrapper, pool, calibration, builder = likelihood_inputs
    audit = Mock(spec=MIADataset)
    if attack_type is RMIA:
        attack = RMIA(wrapper, pool, temperature=1.0, offline_a=0.0, gamma=1.0, epsilon=EPSILON, z_sample_fraction=1.0)
        expected = np.array([0.0, 0.5])
    else:
        attack = LiRA(wrapper, pool)
        a = np.log(3.0)
        # Shadow log-odds [[-a, 0], [a, -a]], with one pooled std.
        expected = norm.logcdf([-a, a], [0.0, -a / 2], a * np.sqrt(11 / 16) + EPSILON)

    attack.fit_mia(calibration, builder)
    scores = attack.compute_mia_score(audit, builder)

    assert attack.is_fitted is True
    np.testing.assert_allclose(scores, expected, atol=1e-12)
    pool.assert_same_training_dataset_size.assert_called_once_with(calibration)
    assert builder.call_args.args == (audit,)
    if isinstance(attack, RMIA):
        np.testing.assert_allclose(attack.state.ratio_z, [1 / 3, 12 / 11])


@pytest.mark.parametrize("online", [False, True])
def test_lira_transductive_scoring_forwards_per_sample_membership_masks(online, likelihood_inputs):
    wrapper, pool, dataset, builder = likelihood_inputs
    logits = np.array([[-1.0, 0.0], [1.0, 0.0]])
    wrapper.get_logits.side_effect = lambda indices: logits[indices.numpy()]
    pool.resampling_details.membership_masks_array = np.array(
        [[True, False], [True, False], [False, True], [False, True]]
    )
    pool.get_signals.return_value = tuple(np.tile([value, 0.0], (2, 1)) for value in (-1.0, 0.0, 0.0, 1.0))
    attack = LiRA(wrapper, pool, online=online)

    scores = attack.fit_compute_mia_score(dataset, builder)

    # OUT means [.5, -.5], IN means [-.5, .5], pooled std .5 in each split.
    expected = [4.0, 4.0] if online else norm.logcdf([-3.0, 3.0])
    np.testing.assert_allclose(scores, expected, atol=1e-12)
    assert attack.is_fitted is True
    pool.assert_same_training_dataset_size.assert_called_once_with(dataset)
