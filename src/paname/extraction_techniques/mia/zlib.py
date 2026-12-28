# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Zlib-normalized Perplexity Membership Inference Attack.

This module provides :class:`ZlibMIA`, a reference-free MIA for language models
that normalizes the sequence perplexity by the text's intrinsic (algorithmic)
complexity, estimated through zlib compression, so that naturally simple
sequences do not dominate the membership score.
"""

import zlib
from itertools import chain
from typing import NamedTuple

import numpy as np

from paname.extraction_techniques.mia.base import SignalBasedAbstractMIA
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.extractors import ActualCausalLogProbsExtractor
from paname.signal_extraction.model_wrappers.base import ActualCausalLogProbsWrapper
from paname.typing import MIAScore, RaggedArraySignal, ScalarSignal, TextData


class ZlibSignals(NamedTuple):
    """Signals extracted by :class:`ZlibMIA._acquire_signals`."""

    target_model_causal_logprobs: RaggedArraySignal
    zlib_entropy: ScalarSignal


class ZlibMIA(SignalBasedAbstractMIA[ActualCausalLogProbsWrapper, TextData]):
    r"""
    Zlib-compressed Perplexity Membership Inference Attack.

    This extraction technique improves upon the standard Perplexity MIA by normalizing the
    model's perplexity by the text's intrinsic complexity, as estimated by the
    zlib compression algorithm.

    **Overview**

    A major challenge in MIA for language models is that some sequences have
    naturally low perplexity (e.g., "1, 2, 3, 4..."). These are "easy" for the
    model but do not necessarily indicate membership. To counter this, ZlibMIA
    uses a ratio: it looks for sequences where the model's perplexity is
    unexpectedly low given the sequence's algorithmic complexity (measured by
    zlib compression).

    .. note::
        **Reference:**
        Carlini, N., Tramer, F., Wallace, E., Jagielski, M., Herbert-Voss, A.,
        Lee, K., Roberts, A., Brown, T., Song, D., & Raffel, C. (2021).
        *Extracting Training Data from Large Language Models*.
        `USENIX Security <https://arxiv.org/abs/2012.07805>`_

    **Mathematical Principle**

    Given a sequence :math:`X`, let :math:`PP(X)` be the perplexity (see :class:`.PerplexityMIA`)
    and :math:`Z(X)` be the entropy estimated by the length of the zlib-compressed
    string. The MIA score :math:`S(X)` is defined as:

    .. math::
       S(X) = -\frac{PP(X)}{Z(X)}

    By dividing by :math:`Z(X)`, we penalize sequences that are naturally simple
    and easy to compress, highlighting those that the model has specifically
    memorized despite being complex.

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Token probabilities + Raw text)            |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Normalized Perplexity                                 |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | Low (Single forward pass + zlib compression)          |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | None (Reference-free)                                 |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : ActualCausalLogProbsWrapper
        The model wrapper capable of extracting causal (next-token) log-probabilities.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.perplexity_mia.PerplexityMIA`
        The non-normalized version of this technique.
    :class:`paname.extraction_techniques.mia.min_k_prob_mia.MinKProbMIA`
        An alternative strategy for identifying memorization in generative models.
    """

    requires_fitting: bool = False

    def __init__(self, model_wrapper: ActualCausalLogProbsWrapper):
        super().__init__(model_wrapper)
        self._actual_causal_logprobs_extractor = ActualCausalLogProbsExtractor()

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[TextData]) -> None:
        """No-op: :class:`ZlibMIA` is reference-free and requires no calibration."""

    @staticmethod
    def compute_zlib_entropy(mia_dataset: PanameDataset) -> ScalarSignal:
        """Compute the zlib entropy of each text sequence in a dataset or batch.

        Parameters
        ----------
        text_data : TextData
            A Hugging Face dataset or batch mapping exposing a ``"text"`` column.

        Returns
        -------
        zlib_entropies : ScalarSignal
            The zlib-compression size (entropy) of each sequence, as a float array
            of shape ``(n_samples,)``.
        """

        def compute_entropy(s: str) -> int:
            return len(zlib.compress(s.encode("utf-8")))

        return np.asarray(
            [compute_entropy(text) for text in mia_dataset["text"]],
            dtype=np.float64,
        )

    def _acquire_signals(
        self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[TextData]
    ) -> ZlibSignals:
        """Acquire the causal log-probabilities and zlib entropies on the audited dataset.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset to compute the membership scores on. Its ``"text"`` column is
            used to compute the zlib entropies.
        dataloader_builder : DataloaderBuilder[TextBatch]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        signals : ZlibSignals
            A NamedTuple holding:

            - ``target_model_causal_logprobs``: per-token causal log-probabilities of the audited
              sequences, as extracted by
              :class:`~paname.signal_extraction.extractors.ActualCausalLogProbsExtractor`.
              One 1D array per sequence.
            - ``zlib_entropy``: the zlib-compression size of each audited text sequence.
        """
        with self._model_wrapper.eval() as model:
            causal_logprobs = [
                self._actual_causal_logprobs_extractor.extract(model, batch)
                for batch in dataloader_builder(mia_dataset)
            ]

        return ZlibSignals(
            target_model_causal_logprobs=list(chain.from_iterable(causal_logprobs)),
            zlib_entropy=self.compute_zlib_entropy(mia_dataset),
        )

    @staticmethod
    def compute_mia_score_from_signals(  # pylint: disable=arguments-differ
        target_model_causal_logprobs: RaggedArraySignal, zlib_entropy: ScalarSignal
    ) -> MIAScore:
        """Compute the Zlib MIA score from precomputed causal log-probabilities and zlib entropies.

        The score is computed as :math:`-\\frac{PP(X)}{Z(X)}`, where :math:`PP(X)` is the
        perplexity of the audited sequence and :math:`Z(X)` its zlib-compression size. Higher
        scores (closer to zero) indicate a higher likelihood of membership.

        Parameters
        ----------
        target_model_causal_logprobs : RaggedArraySignal
            Per-token causal log-probabilities of the audited sequences, as extracted by
            :class:`~paname.signal_extraction.extractors.ActualCausalLogProbsExtractor`.
            One 1D array per sequence.
        zlib_entropy : ScalarSignal
            Zlib-compression size of each audited text sequence, one per sample.
            Shape: ``(n_samples,)``. Can be obtained with
            :meth:`ZlibMIA.compute_zlib_entropy` on the raw text.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of Zlib MIA scores (negated, zlib-normalized perplexity).
            Shape: ``(n_samples,)``.
        """
        log_probs = np.array([probs.mean() for probs in target_model_causal_logprobs])
        perplexity = np.exp(-log_probs)

        return -perplexity / zlib_entropy
