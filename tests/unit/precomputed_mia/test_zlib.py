# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Basic attack-logic tests for :class:`ZlibMIA` on precomputed signals."""

import numpy as np
import pytest

from paname.extraction_techniques.mia.zlib import ZlibMIA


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


def test_output_shape():
    logprobs = [np.array([-1.0, -2.0]), np.array([-0.5, -0.25])]
    scores = ZlibMIA.compute_mia_score_from_signals(
        target_model_causal_logprobs=logprobs, zlib_entropy=np.array([4.0, 8.0])
    )

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (2,)


def test_compute_zlib_entropy():
    # The entropy helper is a public static method taking a TextData (dataset
    # exposing a "text" column) and returning a ScalarSignal.
    from datasets import Dataset

    ds = Dataset.from_dict(
        {
            "text": [
                "hello world",
                "This is a much longer and more varied sentence that uses many different words, "
                "punctuation and structure than the short one.",
            ]
        }
    )
    entropy = ZlibMIA.compute_zlib_entropy(ds)  # type: ignore

    assert isinstance(entropy, np.ndarray)
    assert entropy.shape == (2,)
    # More, more varied content => larger compressed size.
    assert entropy[1] > entropy[0]
