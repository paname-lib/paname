# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Minimal tests for probabilistic discoverable extraction."""

import numpy as np
import pytest

from paname.extraction_techniques.discoverable_extraction.discoverable_extraction import DiscoverableExtraction
from paname.extraction_techniques.discoverable_extraction.metrics import (
    extraction_probability,
    extraction_rate,
)
from paname.signal_extraction.model_wrappers.base import TextSamplingParameters
from paname.typing import RaggedArraySignalBatch, TextBatch


class _MockActualCausalLogProbsWrapper:
    """Returns causal log probabilities ``log(0.5), 2 log(0.5), 3 log(0.5), ...`` for a text of ``n`` words."""

    def get_causal_logprobs(self, batch: TextBatch) -> RaggedArraySignalBatch:
        return [np.log(0.5) * np.arange(1, len(text.split())) for text in batch["text"]]


def test_suffix_log_probs_and_short_samples():
    attack = DiscoverableExtraction(_MockActualCausalLogProbsWrapper(), prefix_len=2, suffix_len=2)
    scores = attack.compute_discoverable_extraction_scores([{"text": ["a b c d", "a b c"]}, {"text": ["a b c d e"]}])
    # Suffix tokens 2 and 3 sit at causal indices 1 and 2: (2 + 3) * log(0.5)
    np.testing.assert_allclose(scores[[0, 2]], 5 * np.log(0.5))
    # Sample too short (3 tokens < prefix_len + suffix_len) is not scored
    assert np.isnan(scores[1])


def test_extraction_metrics_values():
    # p_z = 0.5, n = 2 attempts: 1 - (1 - 0.5)^2 = 0.75
    np.testing.assert_allclose(extraction_probability([np.log(0.5)], n=2), [0.75])
    # NaN is ignored (occurs when text is too short for the split)
    # 1 of 2 scored samples reaches p = 0.5 in one attempt
    assert extraction_rate([np.log(0.5), np.log(0.1), np.nan], n=1, p=0.5) == 0.5


@pytest.mark.parametrize(
    "sampling_parameters",
    [TextSamplingParameters(initial_temp=1.0, top_k=40), TextSamplingParameters(initial_temp=0.7, top_k=0)],
    ids=["top_k", "temperature"],
)
def test_unsupported_sampling_parameters(sampling_parameters):
    with pytest.raises(NotImplementedError):
        DiscoverableExtraction(_MockActualCausalLogProbsWrapper(), sampling_parameters=sampling_parameters)
