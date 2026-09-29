# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Implement probabilistic discoverable extraction from https://arxiv.org/abs/2410.19482"""

from collections.abc import Iterable

import numpy as np

from paname.signal_extraction.model_wrappers.base import ActualCausalLogProbsWrapper, TextSamplingParameters
from paname.typing import DiscoverableExtractionScore, RaggedArraySignalBatch, TextBatch


PURE_SAMPLING = TextSamplingParameters(initial_temp=1.0, top_k=0)


def _check_sampling_parameters_compatibility(sampling_parameters: TextSamplingParameters) -> None:
    """Check that the sampling policy can be scored from the actual token log probabilities alone.

    Only pure sampling (constant T=1, no truncation, no repetition penalty) is supported: the
    sampling distribution is then the model distribution.
    Note that ``num_samples``, ``max_new_tokens`` and ``seed`` only matter when generating,
    not when scoring probabilities, so they are ignored.

    Parameters
    ----------
    sampling_parameters : TextSamplingParameters
        Sampling policy to score.

    Raises
    ------
    NotImplementedError
        If the sampling policy is not pure sampling, with the reason.
    """

    sp = sampling_parameters
    if sp.repetition_penalty != 1.0:
        raise NotImplementedError(
            f"repetition_penalty={sp.repetition_penalty} is not supported: it depends on the context, "
            "and its scope differs across backends."
        )
    if sp.use_decaying_temp:
        raise NotImplementedError(
            f"Decaying temperature ({sp.initial_temp} -> {sp.resolved_final_temp}) is not supported: "
            "use a constant temperature of 1."
        )
    if not sp.do_sample:
        raise NotImplementedError("Greedy decoding is not supported yet: only pure sampling (T=1, no top-k).")
    if sp.top_k > 0 or sp.top_p != 1.0 or sp.min_p != 0.0 or sp.typical_p != 1.0:
        raise NotImplementedError(
            f"top_k={sp.top_k}, top_p={sp.top_p}, min_p={sp.min_p}, typical_p={sp.typical_p} are not supported "
            "yet: only pure sampling (no truncation)."
        )
    if sp.initial_temp != 1.0:
        raise NotImplementedError(f"initial_temp={sp.initial_temp} is not supported yet: only pure sampling (T=1).")


class DiscoverableExtraction:
    r"""
    Probabilistic discoverable extraction of training suffixes.

    Each sample is split into a prefix of ``prefix_len`` tokens followed by a suffix of ``suffix_len`` tokens.
    The attack scores the probability :math:`p_z` that one generation from the prefix, under pure sampling
    (temperature 1, no truncation), reproduces the suffix exactly:

    .. math::
       \log p_z = \sum_{t=1}^{\text{suffix\_len}} \log p(z_t \mid \text{prefix}, z_{<t})

    Under pure sampling the sampling distribution is the model distribution, so :math:`\log p_z` is read
    directly from ``get_causal_logprobs``. The ``(n, p)`` metrics of
    :mod:`~paname.extraction_techniques.discoverable_extraction.metrics` are then computed from these
    log-probabilities, without querying the model again.

    .. note::
        **Reference:**
        Hayes, J., et al. (2024).
        *Measuring memorization in language models via probabilistic extraction*.
        `arXiv <https://arxiv.org/abs/2410.19482>`_

    Supported sampling parameter sets:

    - Vanilla: pure sampling (constant temperature 1, no truncation, no repetition penalty), scored from
      ``get_causal_logprobs``.

    Other temperatures, top-k / top-p / min-p / typical-p sampling, greedy decoding, repetition penalty and
    decaying temperature need more than the actual token log probabilities and are not supported yet.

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
        Sampling policy under which the suffix probability is computed. Only pure sampling is supported.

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
        _check_sampling_parameters_compatibility(sampling_parameters)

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
            Per-sample actual token log-probabilities.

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

    def compute_discoverable_extraction_scores(self, dataloader: Iterable[TextBatch]) -> DiscoverableExtractionScore:
        """Compute the suffix log-probability of every sample of the dataloader.

        Parameters
        ----------
        dataloader : Iterable[TextBatch]
            Batches of texts, each at least ``prefix_len + suffix_len`` tokens long to be scored.

        Returns
        -------
        DiscoverableExtractionScore
            Per-sample suffix log-probability, NaN for samples too short to be scored.
        """
        return np.concatenate(
            [self._suffix_log_probs(self.model_wrapper.get_causal_logprobs(batch)) for batch in dataloader]
        )
