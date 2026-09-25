# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Implement probabilistic discoverable extraction from https://arxiv.org/abs/2410.19482"""

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from paname.signal_extraction.model_wrappers.base import ActualCausalLogProbsWrapper, TextSamplingParameters
from paname.typing import DiscoverableExtractionScore, RaggedArraySignalBatch, TextBatch

PURE_SAMPLING = TextSamplingParameters(initial_temp=1.0, top_k=0)


class DiscoverableExtraction:
    r"""
    Probabilistic discoverable extraction of training suffixes.

    Each sample is split into a prefix of ``prefix_len`` tokens followed by a suffix of ``suffix_len`` tokens.
    The attack scores the probability :math:`p_z` that one generation from the prefix, under the sampling
    policy, reproduces the suffix exactly:

    .. math::
       \log p_z = \sum_{t=1}^{\text{suffix\_len}} \log \pi(z_t \mid \text{prefix}, z_{<t})

    The ``(n, p)`` metrics of :mod:`~paname.extraction_techniques.discoverable_extraction.metrics` are then
    computed from these log-probabilities, without querying the model again.

    .. note::
        **Reference:**
        Hayes, J., et al. (2024).
        *Measuring memorization in language models via probabilistic extraction*.
        `arXiv <https://arxiv.org/abs/2410.19482>`_

    Only pure sampling (temperature 1, no truncation) is supported for now: it is the only policy under which
    :math:`\pi` is the model distribution returned by ``get_causal_logprobs``. Top-k (hence greedy, as top-1)
    requires per-position top log-probabilities from the wrapper, and top-p the full vocabulary distribution.

    Parameters
    ----------
    model_wrapper : ActualCausalLogProbsWrapper
        Wrapper of the causal language model to audit.
    prefix_len : int, default=50
        Number of prefix tokens, counted in the tokenized sequence as the wrapper sees it
        (including a BOS token if its tokenizer adds one).
    suffix_len : int, default=50
        Number of suffix tokens.
    sampling_parameters : TextSamplingParameters, default=PURE_SAMPLING
        Sampling policy under which the suffix probability is computed.

    Raises
    ------
    ValueError
        If ``prefix_len`` or ``suffix_len`` is not strictly positive.
    NotImplementedError
        If ``sampling_parameters`` is not pure sampling.
    """

    def __init__(
        self,
        model_wrapper: ActualCausalLogProbsWrapper[TextBatch],
        prefix_len: int = 50,
        suffix_len: int = 50,
        sampling_parameters: TextSamplingParameters = PURE_SAMPLING,
    ):
        if prefix_len < 1 or suffix_len < 1:
            raise ValueError(f"prefix_len and suffix_len must be >=1, got {prefix_len} and {suffix_len}.")
        if sampling_parameters != PURE_SAMPLING:
            raise NotImplementedError(
                "Only pure sampling (initial_temp=1, top_k=0, no other truncation or penalty) is supported, "
                f"got {sampling_parameters}."
            )
        self.model_wrapper = model_wrapper
        self.prefix_len = prefix_len
        self.suffix_len = suffix_len
        self.sampling_parameters = sampling_parameters

    def _suffix_log_probs(self, causal_logprobs: RaggedArraySignalBatch) -> DiscoverableExtractionScore:
        """Sum the token log-probabilities over the suffix positions of each sample.

        ``causal_logprobs[i]`` is the log-probability of token ``i + 1`` given tokens ``0..i``, so the suffix
        tokens ``prefix_len .. prefix_len + suffix_len - 1`` sit at indices shifted by one.

        Parameters
        ----------
        causal_logprobs : RaggedArraySignalBatch
            Per-sample token log-probabilities, as returned by ``get_causal_logprobs``.

        Returns
        -------
        DiscoverableExtractionScore
            Per-sample suffix log-probability, NaN for samples shorter than ``prefix_len + suffix_len`` tokens.
        """
        start = self.prefix_len - 1
        end = start + self.suffix_len
        return np.array(
            [np.sum(logprobs[start:end]) if len(logprobs) >= end else np.nan for logprobs in causal_logprobs],
            dtype=np.float64,
        )

    def run(self, dataloader: Iterable[TextBatch]) -> npt.NDArray[np.floating]:
        """Compute the suffix log-probability of every sample of the dataloader.

        Parameters
        ----------
        dataloader : Iterable[TextBatch]
            Batches of texts, each at least ``prefix_len + suffix_len`` tokens long to be scored.

        Returns
        -------
        npt.NDArray[np.floating]
            Per-sample suffix log-probability, NaN for samples too short to be scored.
        """
        return np.concatenate(
            [self._suffix_log_probs(self.model_wrapper.get_causal_logprobs(batch)) for batch in dataloader]
        )
