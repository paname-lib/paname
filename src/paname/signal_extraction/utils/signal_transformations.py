# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Transforms between the per-token causal log-probabilities and scalar loss signals."""

import numpy as np

from paname.typing import RaggedArraySignal, ScalarSignal


def causal_logprobs_to_loss(causal_logprobs: RaggedArraySignal) -> ScalarSignal:
    """Reduce a ragged array of per-token causal log-probabilities into per-sequence losses.

    The causal log-probabilities extracted by
    :class:`~paname.signal_extraction.extractors.ActualCausalLogProbsExtractor` are ragged: one
    1D array of per-token log-probabilities per sequence. This helper reduces each sequence to the
    corresponding scalar *mean per-token cross-entropy loss*, i.e. the negative of the mean
    per-token log-probability

    Parameters
    ----------
    causal_logprobs : RaggedArraySignal
        Per-token causal log-probabilities of the audited sequences, one 1D array per sequence.

    Returns
    -------
    losses : ScalarSignal
        A 1D array of per-sequence losses, shape ``(n_samples,)``.

    Raises
    ------
    ValueError
        If a sequence holds no tokens (its mean would be undefined).
    """
    if any(logprobs.size == 0 for logprobs in causal_logprobs):
        raise ValueError("Sequence has no tokens; its loss is undefined.")

    return np.fromiter(
        (-logprobs.mean() for logprobs in causal_logprobs),
        dtype=np.float64,
        count=len(causal_logprobs),
    )
