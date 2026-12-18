# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Min-K% Prob Membership Inference Attack.

This module provides :class:`MinKProbMIA`, an efficient reference-free MIA for
causal language models that scores membership using the mean log-probability of
the lowest-probability (Min-K%) tokens of each sequence.
"""

from itertools import chain
from typing import Any, NamedTuple

import numpy as np

from paname.extraction_techniques.mia.base import SignalBasedAbstractMIA
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.extractors import ActualCausalLogProbsExtractor
from paname.signal_extraction.model_wrappers.base import ActualCausalLogProbsWrapper
from paname.typing import MIAScore, RaggedArraySignal, TextData


class MinKProbSignals(NamedTuple):
    """Signals extracted by :class:`MinKProbMIA._acquire_signals`."""

    target_model_causal_logprobs: RaggedArraySignal


class MinKProbMIA(SignalBasedAbstractMIA[ActualCausalLogProbsWrapper, TextData]):
    r"""
    Min-K% Prob Membership Inference Attack.

    Min-K% Prob is an efficient, reference-free MIA designed specifically for
    Causal Language Models (LLMs). It is based on the hypothesis that while a
    model might assign high probabilities to many tokens in a sequence,
    memorized training examples are uniquely characterized by having unusually
    high probabilities for their "least likely" (Min-K%) tokens.

    **Overview**

    Instead of averaging the log-likelihood of all tokens in a sequence (which
    can be noisy), Min-K% Prob selects the :math:`k\%` of tokens with the lowest
    probabilities and computes their mean. This focus on the "tail" of the
    distribution makes the extraction technique more robust to naturally high-probability
    sequences (e.g., common phrases) that weren't necessarily in the training set.

    .. note::
        **Reference:**
        Shi, W., et. al. (2023).
        *Detecting Pretraining Data from Large Language Models*.
        `arXiv:2310.16789 <https://arxiv.org/abs/2310.16789>`_

    **Mathematical Principle**

    Given a sequence of tokens :math:`x = (x_1, \dots, x_n)`, let :math:`p_i = P(x_i | x_{<i})`
    be the probability assigned by the model to the i-th token.

    1.  We collect all token probabilities: :math:`\mathcal{P} = \{p_1, p_2, \dots, p_n\}`.
    2.  We identify the subset :math:`\mathcal{P}_{min-k}` containing the :math:`\lceil n \cdot \frac{k}{100} \rceil`
        elements of :math:`\mathcal{P}` with the smallest values.
    3.  The MIA score is the average of these values (typically in log-scale):

    .. math::
       S(x) = \frac{1}{|\mathcal{P}_{min-k}|} \sum_{p \in \mathcal{P}_{min-k}} \log(p)

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Token-level probabilities/logits)          |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Causal Logits / Log-probabilities                     |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | Low (Single forward pass + sorting)                   |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | None (Reference-free)                                 |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : ActualCausalLogProbsWrapper
        The model wrapper capable of extracting causal (next-token) probabilities.
    k : int, default=10
        The percentage of tokens with the lowest probabilities to consider
        (e.g., `k=10` for the Min-10% Prob attack).

    See Also
    --------
    :class:`paname.extraction_techniques.mia.loss_mia.LossMIA`
        A simpler baseline that averages the loss over all tokens.
    """

    requires_fitting: bool = False

    def __init__(self, model_wrapper: ActualCausalLogProbsWrapper, k: int = 10):

        super().__init__(model_wrapper)
        self._actual_causal_logprobs_extractor = ActualCausalLogProbsExtractor()
        self.k = k

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[TextData]) -> None:
        """
        No-op for MinKProbMIA as it is reference-free and requires no calibration.
        """
        ...

    @property
    def _parameters(self) -> dict[str, Any]:
        """Expose the ``k`` tuning knob to :meth:`compute_mia_score_from_signals`.

        The base :meth:`compute_mia_score` forwards these parameters to
        :meth:`compute_mia_score_from_signals` alongside the raw signals, so that the
        ``k`` configured at instantiation is actually honoured.
        """
        return {"k": self.k}

    def _acquire_signals(
        self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[TextData]
    ) -> MinKProbSignals:
        """Acquire the per-token causal log-probabilities of the target model on the audited dataset.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset to compute the membership scores on.
        dataloader_builder : DataloaderBuilder[TextData]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        signals : MinKProbSignals
            A NamedTuple holding:

            - `target_model_causal_logprobs`: per-token causal log-probabilities of the audited
              sequences, as extracted by
              :class:`~paname.signal_extraction.extractors.ActualCausalLogProbsExtractor`.
              One 1D array per sequence.

            Note that the ``k`` parameter is not part of the (cacheable) signals: it is
            a tuning knob forwarded separately through :meth:`_parameters`.
        """
        with self._model_wrapper.eval() as model:
            causal_logprobs = [
                self._actual_causal_logprobs_extractor.extract(model, batch)
                for batch in dataloader_builder(mia_dataset)
            ]

        return MinKProbSignals(target_model_causal_logprobs=list(chain.from_iterable(causal_logprobs)))

    @staticmethod
    def compute_mia_score_from_signals(target_model_causal_logprobs: RaggedArraySignal, k: int = 10) -> MIAScore:  # pylint: disable=arguments-differ
        r"""Compute the Min-K% Prob score from precomputed causal log-probabilities.

        For each sequence, the tokens are sorted by probability, and the mean of
        the $k\%$ least likely tokens is returned.

        Parameters
        ----------
        target_model_causal_logprobs: RaggedArraySignal
            Per-token causal log-probabilities of the audited sequences, as extracted by
            :class:`~paname.signal_extraction.extractors.ActualCausalLogProbsExtractor`.
            One 1D array per sequence.
        k: int
            The percentage of least-likely tokens to consider.

        Returns
        -------
        min_k_probs : np.ndarray
            A 1D array of Min-K% scores. Shape: `(n_samples,)`.
        """
        # Sort ascending: least likely tokens have the most negative log-likelihood.
        # np.sort copies: precomputed signals are caller-owned (possibly cached) and must not be mutated.
        min_k_probs = np.zeros(len(target_model_causal_logprobs))
        for i, logprobs in enumerate(target_model_causal_logprobs):
            sorted_logprobs = np.sort(logprobs)
            n_kept = max(1, int(len(sorted_logprobs) * k / 100))
            min_k_probs[i] = sorted_logprobs[:n_kept].mean()
        return min_k_probs
