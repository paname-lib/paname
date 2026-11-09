# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Legacy query-based attacks use a perturbator double instead of a model."""

from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from paname.extraction_techniques.mia.hop_skip_jump import MultiTargetHSJA
from paname.io.dataset import MIADataset
from paname.perturbators.base import PerturbationResult
from paname.signal_extraction.model_wrappers.base import PredictedLabelModelWrapper


def test_unfitted_attack_rejects_scoring_before_loading_inputs():
    builder = Mock()
    attack = MultiTargetHSJA(Mock(spec=PredictedLabelModelWrapper), n_classes=2, device="cpu")

    with pytest.raises(NotFittedError, match="must be fitted first"):
        attack.compute_mia_score(Mock(spec=MIADataset), builder)

    builder.assert_not_called()


@pytest.mark.parametrize("norm, expected", [("l2", 5.0), ("linf", 4.0)])
def test_public_fit_and_score_use_target_class_seeds_and_boundary_distance(norm, expected, monkeypatch):
    wrapper = Mock(spec=PredictedLabelModelWrapper)
    wrapper.get_predicted_labels.side_effect = lambda batch: batch[0][:, 0].astype(int)
    samples, labels = np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([0, 1])
    dataset = MagicMock(spec=MIADataset)
    dataset.ds = [Mock(), Mock()]
    builder = Mock(return_value=[(samples, labels)])
    perturbator = Mock()
    perturbator.perturbate.side_effect = lambda batch, **_: PerturbationResult(
        ((batch[0] + np.array([[3.0, 4.0]]), None),)
    )
    factory = Mock(return_value=perturbator)
    monkeypatch.setattr("paname.extraction_techniques.mia.hop_skip_jump.HopSkipJumpPerturbator", factory)
    attack = MultiTargetHSJA(wrapper, n_classes=2, n_iter=1, norm=norm, device="cpu")

    attack.fit_mia(dataset, builder)
    scores = attack.compute_mia_score(dataset, builder)

    assert attack.is_fitted is True
    np.testing.assert_array_equal(scores, [expected, expected])
    calls = perturbator.perturbate.call_args_list
    assert [call.kwargs["target_label"] for call in calls] == [1, 0]
    np.testing.assert_array_equal(calls[0].kwargs["x_seed"], samples[1:2])
    np.testing.assert_array_equal(calls[1].kwargs["x_seed"], samples[0:1])


def test_fit_reports_missing_predicted_classes():
    wrapper = Mock(spec=PredictedLabelModelWrapper)
    wrapper.get_predicted_labels.return_value = np.array([0, 0])
    attack = MultiTargetHSJA(wrapper, n_classes=2, device="cpu")
    builder = Mock(return_value=[(np.zeros((2, 2)), np.zeros(2, dtype=int))])

    with pytest.raises(ValueError, match="Could not find seed examples"):
        attack.fit_mia(Mock(spec=MIADataset), builder)

    assert attack.is_fitted is False
