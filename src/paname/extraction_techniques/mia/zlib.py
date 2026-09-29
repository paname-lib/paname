# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np
from datasets import Dataset

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.extractors import (
    ActualCausalLogProbsExtractor,
    TextExtractor,
)
from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    RaggedArraySignalBatch,
)
from paname.signal_extraction.signal_spec import SignalSpec
from paname.utils.modality_specific import get_zlib_entropy

MIAScore = np.ndarray
HuggingfaceBatch = Dataset | dict


class ZlibMIA(AbstractMIA[ActualCausalLogProbsWrapper, HuggingfaceBatch]):
    r"""
    Zlib-compressed Perplexity Membership Inference Attack.

    This attack improves upon the standard Perplexity MIA by normalizing the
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
        The non-normalized version of this attack.
    :class:`paname.extraction_techniques.mia.min_k_prob_mia.MinKProbMIA`
        An alternative strategy for identifying memorization in generative models.
    """

    requires_fitting: bool = False

    signal_requirements = {
        "causal_logprobs": SignalSpec(ActualCausalLogProbsExtractor()),
        "text": SignalSpec(TextExtractor(), source="dataset"),
    }

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[HuggingfaceBatch]) -> None: ...

    @staticmethod
    def compute_mia_score_from_signals(causal_logprobs: RaggedArraySignalBatch, text: list[str]) -> MIAScore:
        """Compute the MIA score from precomputed causal log-probabilities and raw text.

        The MIA score per sample is the opposite of the perplexity normalized by the
        zlib entropy of the text (computed here: it is a cheap transform of the raw text).

        Parameters
        ----------
        causal_logprobs : RaggedArraySignalBatch
            Per-token causal log-probabilities of the audited sequences, as extracted by
            :class:`~paname.signal_extraction.extractors.ActualCausalLogProbsExtractor`.
            One 1D array per sequence.
        text : list[str]
            Raw text of the audited sequences (a dataset column, no inference needed).

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores. Shape: ``(n_samples,)``.
        """
        log_probs = np.array([probs.mean() for probs in causal_logprobs])
        perplexity = np.exp(-log_probs)
        zlib_score = get_zlib_entropy(text)
        return -perplexity / zlib_score  # component-wise division

    def compute_batch_mia_score(self, batch: HuggingfaceBatch) -> MIAScore:
        """MIA score per sample is opposite of perplexity normalized by the zlib entropy."""
        logprob_extractor = self.signal_requirements["causal_logprobs"].extractor
        text_extractor = self.signal_requirements["text"].extractor
        causal_logprobs = logprob_extractor.extract(self._model_wrapper, batch)
        text = text_extractor.extract(self._model_wrapper, batch)
        return self.compute_mia_score_from_signals(causal_logprobs, text)
