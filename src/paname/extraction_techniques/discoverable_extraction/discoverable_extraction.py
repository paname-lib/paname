# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Implement probabilistic discoverable extraction from https://arxiv.org/abs/2410.19482"""

from collections.abc import Iterable

import numpy as np
import numpy.typing as npt

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    TextSamplingParameters,
    TopkCausalLogProbsWrapper,
)
from paname.typing import DiscoverableExtractionScore, RaggedArraySignalBatch, TextBatch

VANILLA_SAMPLING = TextSamplingParameters(initial_temp=1.0, top_k=0)


def _get_top_k_if_compatible_with_discoverable_extraction(sampling_parameters: TextSamplingParameters) -> int | None:
    """Number of highest log probabilities needed at each position to score the sampling policy.

    ``num_samples``, ``max_new_tokens`` and ``seed`` only matter when generating, not when scoring a suffix,
    so they are ignored. The rules are checked in order, the first matching one decides.

    Parameters
    ----------
    sampling_parameters : TextSamplingParameters
        Sampling policy to score.

    Returns
    -------
    int | None
        ``1`` for greedy decoding, ``top_k`` for top-k sampling, ``None`` for pure sampling (the actual token
        log probabilities suffice).

    Raises
    ------
    NotImplementedError
        If the sampling policy cannot be scored, with the reason.
    """
    sp = sampling_parameters
    if sp.repetition_penalty != 1.0:
        raise NotImplementedError(
            f"repetition_penalty={sp.repetition_penalty} cannot be scored: it depends on the context, "
            "and its scope differs across backends."
        )
    if sp.use_decaying_temp:
        raise NotImplementedError(
            f"Decaying temperature ({sp.initial_temp} -> {sp.resolved_final_temp}) is not supported: "
            "use a constant temperature."
        )
    if sp.top_p != 1.0 or sp.min_p != 0.0 or sp.typical_p != 1.0:
        raise NotImplementedError(
            f"top_p={sp.top_p}, min_p={sp.min_p}, typical_p={sp.typical_p} are not supported: they need the full "
            "vocabulary distribution. Use top-k sampling."
        )
    if not sp.do_sample:
        return 1
    if sp.top_k > 0:
        return sp.top_k
    if sp.initial_temp == 1.0:
        return None
    raise NotImplementedError(
        f"initial_temp={sp.initial_temp} without top-k is not supported: the normalizer needs the full vocabulary "
        "distribution. Use top-k sampling at the same temperature, or estimate by generation."
    )


def _adjust_logprobs(
    actual_logprobs: npt.NDArray[np.floating],
    topk_logprobs: npt.NDArray[np.floating],
    sampling_parameters: TextSamplingParameters,
) -> npt.NDArray[np.floating]:
    r"""Log probability of each actual token of one sample under top-k sampling at a constant temperature, or
    greedy decoding.

    With :math:`\ell` the model log probabilities, :math:`T` the temperature and :math:`\mathcal{K}` the top-k
    tokens, :math:`\log \pi(z) = \ell_z / T - \log \sum_{j \in \mathcal{K}} e^{\ell_j / T}` if
    :math:`z \in \mathcal{K}`, and :math:`-\infty` otherwise. The full-vocabulary normalizer of :math:`\ell`
    cancels, so the top-k log probabilities suffice. Greedy decoding is top-1: 0 or :math:`-\infty`.

    Parameters
    ----------
    actual_logprobs : npt.NDArray[np.floating]
        Shape ``(L,)``, model log probability of the actual token at each position.
    topk_logprobs : npt.NDArray[np.floating]
        Shape ``(L, k)``, the ``k`` highest model log probabilities at each position, in decreasing order.
    sampling_parameters : TextSamplingParameters
        Sampling policy, top-k at a constant temperature or greedy.

    Returns
    -------
    npt.NDArray[np.floating]
        Shape ``(L,)``, log probability of the actual token adjusted for the sampling policy.
    """

    max_logprobs = topk_logprobs[:, 0]

    # We check if the actual token the argmax ? (NOTE that k=1 when do_sample=False in the greedy case)
    if not sampling_parameters.do_sample:
        actual_token_is_argmax = actual_logprobs >= max_logprobs
        return np.where(actual_token_is_argmax, 0.0, -np.inf)

    # Top-k sampling at T>0
    actual_token_in_top_k = actual_logprobs >= topk_logprobs[:, -1]
    temperature = sampling_parameters.initial_temp
    log_normalizer = max_logprobs / temperature + np.log(
        np.sum(np.exp((topk_logprobs - max_logprobs[:, None]) / temperature), axis=-1)
    )
    return np.where(actual_token_in_top_k, actual_logprobs / temperature - log_normalizer, -np.inf)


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

    Supported sampling parameter sets:

    - Vanilla: pure sampling (temperature 1, no truncation), scored from ``get_causal_logprobs``;
    - top-k sampling at any constant temperature, and greedy decoding (as top-1), scored from
      ``get_causal_topk_logprobs``: the wrapper must implement :class:`TopkCausalLogProbsWrapper`.

    Unsupported sampling parameter sets:

    - Top-p, min-p, typical-p, a temperature other than 1 without top-k (which all need the full vocabulary
      distribution), repetition penalty and decaying temperature.

    Parameters
    ----------
    model_wrapper : ActualCausalLogProbsWrapper or TopkCausalLogProbsWrapper
        Wrapper of the causal language model to audit.
    prefix_len : int, default=50
        Number of prefix tokens, counted in the tokenized sequence as the wrapper sees it
        (including a BOS token if its tokenizer adds one).
    suffix_len : int, default=50
        Number of suffix tokens.
    sampling_parameters : TextSamplingParameters, default=VANILLA_SAMPLING
        Sampling policy under which the suffix probability is computed.

    Raises
    ------
    ValueError
        If ``prefix_len`` or ``suffix_len`` is not strictly positive. The backend limit on ``k`` (vocabulary
        size, vLLM ``max_logprobs``, API caps) is only checked by the wrapper, at the first batch of ``run``.
    NotImplementedError
        If ``sampling_parameters`` is not supported, or if ``model_wrapper`` does not implement the signal it
        requires (``get_causal_logprobs`` for vanilla sampling, ``get_causal_topk_logprobs`` otherwise).
    """

    def __init__(
        self,
        model_wrapper: ActualCausalLogProbsWrapper[TextBatch] | TopkCausalLogProbsWrapper[TextBatch],
        prefix_len: int = 50,
        suffix_len: int = 50,
        sampling_parameters: TextSamplingParameters = VANILLA_SAMPLING,
    ):
        if prefix_len < 1 or suffix_len < 1:
            raise ValueError(f"prefix_len and suffix_len must be >=1, got {prefix_len} and {suffix_len}.")

        self.top_k = _get_top_k_if_compatible_with_discoverable_extraction(sampling_parameters)

        # if self.topk is None we will query ActualCausalLogProbsWrapper
        if self.top_k is None and not isinstance(model_wrapper, ActualCausalLogProbsWrapper):
            raise NotImplementedError(
                f"{type(model_wrapper).__name__} does not implement get_causal_logprobs, "
                "required by vanilla sampling."
            )

        # if self.topk is not None we will query TopkCausalLogProbsWrapper
        if self.top_k is not None and not isinstance(model_wrapper, TopkCausalLogProbsWrapper):
            raise NotImplementedError(
                f"{type(model_wrapper).__name__} does not implement get_causal_topk_logprobs, "
                "required by top-k sampling and greedy decoding."
            )

        self.model_wrapper = model_wrapper
        self.prefix_len = prefix_len
        self.suffix_len = suffix_len
        self.sampling_parameters = sampling_parameters

    def _adjust_causal_logprobs(self, batch: TextBatch) -> RaggedArraySignalBatch:
        """Compute the log probability of each token adjusted for the sampling parameters (top-k, temperature),
        for each sample of the batch.

        The capability required by the sampling parameters is checked in ``__init__``, the ``isinstance`` checks
        below only narrow the type of ``self.model_wrapper``.
        """
        # Vanilla case: (T=1, no top-k)
        if self.top_k is None and isinstance(self.model_wrapper, ActualCausalLogProbsWrapper):
            return self.model_wrapper.get_causal_logprobs(batch)

        # Top-k sampling or greedy decoding: (T>=0, top-k>0)
        if self.top_k is not None and isinstance(self.model_wrapper, TopkCausalLogProbsWrapper):
            actual_logprobs, topk_logprobs = self.model_wrapper.get_causal_topk_logprobs(batch, self.top_k)
            return [
                _adjust_logprobs(actual, topk, self.sampling_parameters)
                for actual, topk in zip(actual_logprobs, topk_logprobs, strict=True)
            ]

        raise TypeError(
            f"{type(self.model_wrapper).__name__} does not provide the signal required by top_k={self.top_k}."
        )

    def _suffix_log_probs(self, causal_logprobs: RaggedArraySignalBatch) -> DiscoverableExtractionScore:
        """Sum the token log-probabilities over the suffix positions of each sample.

        ``causal_logprobs[i]`` is the log-probability of token ``i + 1`` given tokens ``0..i``, so the suffix
        tokens ``prefix_len .. prefix_len + suffix_len - 1`` sit at indices shifted by one.

        Parameters
        ----------
        causal_logprobs : RaggedArraySignalBatch
            Per-sample token log-probabilities under the sampling policy.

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
        return np.concatenate([self._suffix_log_probs(self._adjust_causal_logprobs(batch)) for batch in dataloader])
