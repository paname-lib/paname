# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

r"""Reference-free per-batch scoring functions used by :class:`ScoreMIA`.

Each function maps ``(model_wrapper, batch)`` to a 1D ``np.ndarray`` of
per-sample membership scores. By convention, **higher score = more likely
member**.

These are pure functions: no state, no side effects, no model_wrapper
mutation. They are tested in isolation from any MIA orchestration.

References
----------
- Loss / Perplexity: Yeom et al., *Privacy Risk in Machine Learning*, CSF 2018.
- Z-lib: Carlini et al., *Extracting Training Data from Large Language Models*,
  USENIX Security 2021.
- Min-K% Prob: Shi et al., *Detecting Pretraining Data from Large Language
  Models*, arXiv:2310.16789.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from paname.signal_extraction.model_wrappers.base import CausalProbsModelWrapper, LossModelWrapper
from paname.utils.modality_specific import get_zlib_entropy


MIAScore = np.ndarray


def loss(model_wrapper: LossModelWrapper, batch: Any) -> MIAScore:
    r"""Negative loss as membership score.

    .. math::
       S(x, y) = -\mathcal{L}(f(x), y)
    """
    return -model_wrapper.get_loss(batch)


def perplexity(model_wrapper: CausalProbsModelWrapper, batch: Any) -> MIAScore:
    r"""Negative sequence perplexity as membership score.

    .. math::
       S(X) = -\exp\!\left(-\tfrac{1}{n}\sum_{i} \log P(x_i \mid x_{<i})\right)
    """
    mean_log_probs = np.array([probs.mean() for probs in model_wrapper.get_causal_probs(batch)])
    return -np.exp(-mean_log_probs)


def zlib_ratio(model_wrapper: CausalProbsModelWrapper, batch: dict) -> MIAScore:
    r"""Negative perplexity normalised by the zlib entropy of the raw text.

    .. math::
       S(X) = -\frac{PP(X)}{Z(X)}

    Requires ``batch["text"]`` (raw strings) alongside the tokenised input.
    """
    mean_log_probs = np.array([probs.mean() for probs in model_wrapper.get_causal_probs(batch)])
    perplexity_per_sample = np.exp(-mean_log_probs)
    zlib_entropy = get_zlib_entropy(batch["text"])
    return -perplexity_per_sample / zlib_entropy


def min_k_logprob(model_wrapper: CausalProbsModelWrapper, batch: Any, k: int = 10) -> MIAScore:
    r"""Mean log-probability of the bottom-``k%`` tokens per sequence.

    For each sequence, sort per-token log-probs ascending and average the
    lowest ``k%`` — at least one token is always kept.

    .. math::
       S(x) = \frac{1}{|\mathcal{P}_{\min\!-\!k}|}\sum_{p \in \mathcal{P}_{\min\!-\!k}} \log p
    """
    causal_log_probs = model_wrapper.get_causal_probs(batch)
    scores = np.zeros(len(causal_log_probs))
    for i, log_probs in enumerate(causal_log_probs):
        sorted_log_probs = np.sort(log_probs)
        n_kept = max(1, int(len(sorted_log_probs) * k / 100))
        scores[i] = sorted_log_probs[:n_kept].mean()
    return scores
