# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Basic attack-logic tests for :class:`ZlibMIA` on precomputed signals."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from paname.extraction_techniques.mia.zlib import ZlibMIA
from paname.io.dataset import MIADataset


def test_zlib_ratio_exact():
    # Sequence with perplexity 2 and zlib entropy 10 => score = -2/10 = -0.2.
    logprobs = [np.full(2, np.log(0.5))]
    scores = ZlibMIA.compute_mia_score_from_signals(
        target_model_causal_logprobs=logprobs, zlib_entropy=np.array([10.0])
    )

    assert scores.shape == (1,)
    assert scores[0] == pytest.approx(-0.2)


def test_larger_zlib_raises_score():
    # Same perplexity but a larger zlib entropy (more complex text) => the
    # normalized score becomes less negative (higher).
    logprobs = [np.full(2, np.log(0.5)), np.full(2, np.log(0.5))]
    scores = ZlibMIA.compute_mia_score_from_signals(
        target_model_causal_logprobs=logprobs, zlib_entropy=np.array([10.0, 100.0])
    )

    assert scores[1] > scores[0]


def test_more_confident_sequence_scores_higher():
    # Higher log-probabilities (lower perplexity) => higher score.
    logprobs = [np.full(2, np.log(0.5)), np.full(2, np.log(0.05))]
    scores = ZlibMIA.compute_mia_score_from_signals(
        target_model_causal_logprobs=logprobs, zlib_entropy=np.array([10.0, 10.0])
    )

    assert scores[0] > scores[1]


def test_compute_zlib_entropy():
    dataset = MagicMock(spec=MIADataset)
    dataset.__getitem__.return_value = ["", "a", "hello"]

    entropy = ZlibMIA.compute_zlib_entropy(dataset)

    np.testing.assert_array_equal(entropy, [8.0, 9.0, 13.0])
    dataset.__getitem__.assert_called_once_with("text")
