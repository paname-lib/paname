# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import numpy as np
from datasets import Dataset

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signal_extraction.model_wrappers.base import CausalProbsModelWrapper
from paname.utils.modality_specific import get_zlib_entropy


MIAScore = np.ndarray
HuggingfaceBatch = Dataset | dict


class ZlibMIA(AbstractMIA[CausalProbsModelWrapper, HuggingfaceBatch]):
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
    model_wrapper : CausalProbsModelWrapper
        The model wrapper capable of extracting causal (next-token) log-probabilities.

    See Also
    --------
    :class:`paname.extraction_techniques.mia.perplexity_mia.PerplexityMIA`
        The non-normalized version of this attack.
    :class:`paname.extraction_techniques.mia.min_k_prob_mia.MinKProbMIA`
        An alternative strategy for identifying memorization in generative models.
    """

    requires_fitting: bool = False

    def __init__(self, model_wrapper: CausalProbsModelWrapper):
        super().__init__(model_wrapper)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[HuggingfaceBatch]) -> None:
        pass

    def compute_batch_mia_score(self, batch: HuggingfaceBatch) -> MIAScore:
        """MIA score per sample is opposite of perplexity normalized by the zlib entropy."""
        
        ## Signal acquitision 
        causal_log_probs = self._model_wrapper.get_causal_probs(batch) 
        zlib_scores = np.array(get_zlib_entropy(batch["text"])) #TODO remove conversion ?
        
        ## Attack logic
        return self.compute_mia_score_from_signals(causal_log_probs, zlib_scores)

    @staticmethod
    def compute_mia_score_from_signals(causalprobs_audit_target: list[np.ndarray], zlib_entropy: np.ndarray):
        log_probs = np.array([probs.mean() for probs in causalprobs_audit_target])
        perplexity = np.exp(- log_probs)
        return -perplexity / zlib_entropy  # component-wise division