# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""NumPy transforms of top-k causal logprobs signals driven by sampling parameters.

These transforms re-parameterise the batch returned by
:meth:`~paname.signal_extraction.model_wrappers.base.TopKCausalLogProbsWrapper.get_causal_logprobs_topk`
the way a backend sampler would re-parameterise a next-token distribution before
sampling: temperature scaling and top-p (nucleus) truncation. No sampling is
performed: the returned batch holds the rescaled/truncated logprobs only, with the
token ids passed through unchanged. The two transforms are composable, e.g.
``truncate_logprobs_top_p(scale_logprobs_temperature(batch, params), params)``.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from paname.typing import TopKLogProbsSignalBatch
from .base import MIN_DECAY_TEMPERATURE, TextSamplingParameters


def scale_logprobs_temperature(
    batch: TopKLogProbsSignalBatch, sampling_parameters: TextSamplingParameters
) -> TopKLogProbsSignalBatch:
    """Scale the top-k logprobs of a batch by the sampling temperature.

    Divides each position's logprob row by the temperature in effect at that
    position, the top-k-only counterpart of the backend's logits/T
    re-parameterisation: exact when the top-k spans the full next-token
    distribution, an approximation otherwise. A constant schedule divides every
    position by ``initial_temp``; a decaying schedule follows the linear
    ``initial_temp`` -> ``resolved_final_temp`` progression across the positions,
    clamped to ``MIN_DECAY_TEMPERATURE`` as in
    :class:`~paname.signal_extraction.model_wrappers.huggingface_lm.DecayingTemperatureWarper`.

    Parameters
    ----------
    batch : TopKLogProbsSignalBatch
        ``(token_ids, logprobs)`` pairs from ``get_causal_logprobs_topk``, each of
        shape ``(n_positions, top_k)``.
    sampling_parameters : TextSamplingParameters
        Temperature schedule to apply.

    Returns
    -------
    TopKLogProbsSignalBatch
        A new batch of the same shape; the token ids are passed through unchanged
        and the input arrays are not modified.

    Raises
    ------
    ValueError
        If ``initial_temp`` is 0: greedy decoding has no temperature to divide by.
    """
    if sampling_parameters.initial_temp <= 0:
        raise ValueError(
            "Cannot scale logprobs at temperature 0 (greedy decoding), "
            f"got initial_temp={sampling_parameters.initial_temp}."
        )
    rescaled: TopKLogProbsSignalBatch = []
    for token_ids, logprobs in batch:
        temperatures = _position_temperatures(sampling_parameters, logprobs.shape[0])
        rescaled.append((token_ids, logprobs / temperatures[:, np.newaxis]))
    return rescaled


def truncate_logprobs_top_p(
    batch: TopKLogProbsSignalBatch, sampling_parameters: TextSamplingParameters
) -> TopKLogProbsSignalBatch:
    """Apply top-p (nucleus) truncation to the top-k logprobs of a batch.

    At each position, keeps the smallest prefix of the logprob row (already
    sorted by descending logprob) whose cumulative probability mass reaches
    ``sampling_parameters.top_p``, including the crossing token; every rank past
    the prefix is set to ``-inf``. Rank 0 is always kept. Since only the top-k of
    the next-token distribution is available, a position whose top-k mass is
    below ``top_p`` keeps all k tokens.

    Parameters
    ----------
    batch : TopKLogProbsSignalBatch
        ``(token_ids, logprobs)`` pairs from ``get_causal_logprobs_topk``, each of
        shape ``(n_positions, top_k)``, rows sorted by descending logprob.
    sampling_parameters : TextSamplingParameters
        Source of the ``top_p`` cutoff. ``top_p=1`` disables the truncation.

    Returns
    -------
    TopKLogProbsSignalBatch
        A new batch of the same shape, with excluded ranks set to ``-inf``; the
        token ids are passed through unchanged and the input arrays are not
        modified. For ``top_p=1`` the input batch is returned as is.
    """
    if sampling_parameters.top_p >= 1.0:
        return batch
    truncated: TopKLogProbsSignalBatch = []
    for token_ids, logprobs in batch:
        truncated.append((token_ids, _truncate_rows_top_p(logprobs, sampling_parameters.top_p)))
    return truncated


def log_probs_of_tokens(
    batch: TopKLogProbsSignalBatch,
    token_sequences: Sequence[Sequence[int]],
    start_positions: int | np.integer | Sequence[int] = 0,
) -> list[float]:
    """Read out the log-probability of explicit token sequences from a top-k logprobs signal.

    Scores each token of ``token_sequences[i]`` against the per-position
    next-token distribution of sequence ``i`` of the batch: the ``j``-th token
    is scored at row ``start_positions[i] + j`` (the causal-shift convention of
    :meth:`~paname.signal_extraction.model_wrappers.base.TopKCausalLogProbsWrapper.get_causal_logprobs_topk`:
    row ``i`` is the distribution over token ``i + 1``). Each row is normalized
    over its own mass before the lookup, so the result is the log-probability
    of the token under the distribution the row represents — transformed rows
    included: ranks set to ``-inf`` by :func:`truncate_logprobs_top_p` drop out
    of the normalizing mass, and a token excluded from the nucleus (or simply
    absent from the row's top-k) scores ``-inf``.

    Parameters
    ----------
    batch : TopKLogProbsSignalBatch
        ``(token_ids, logprobs)`` pairs from ``get_causal_logprobs_topk``, each
        of shape ``(n_positions, top_k)``, rows sorted by descending logprob —
        optionally already passed through the other transforms of this module.
    token_sequences : Sequence[Sequence[int]]
        One token sequence per sequence of the batch, scored in order. An empty
        sequence scores ``0.0`` (the log-probability of the empty generation).
    start_positions : int or Sequence[int], default=0
        Row at which each sequence's scoring starts: a single value applies to
        every sequence, otherwise one per sequence.

    Returns
    -------
    list[float]
        One log-probability per sequence, the sum of its per-token
        log-probabilities; ``-inf`` when a token cannot be generated under the
        distribution of one of its rows.

    Raises
    ------
    ValueError
        If ``token_sequences`` has a different length than ``batch``, a start
        position is negative, or a token sequence extends past the last row of
        its sequence.
    """
    if len(token_sequences) != len(batch):
        raise ValueError(
            f"Expected one token sequence per sequence of the batch ({len(batch)}), got {len(token_sequences)}."
        )
    starts = _resolve_start_positions(start_positions, len(batch))
    log_probabilities: list[float] = []
    for (token_ids, logprobs), tokens, start in zip(batch, token_sequences, starts, strict=True):
        tokens_array = np.asarray(tokens)
        if tokens_array.ndim != 1:
            raise ValueError(f"Token sequences must be one-dimensional, got {tokens_array.ndim} dimension(s).")
        if not np.issubdtype(tokens_array.dtype, np.integer) and not np.all(tokens_array == np.trunc(tokens_array)):
            raise ValueError(f"Token sequences must be integers, got {tokens!r}.")
        tokens_array = tokens_array.astype(token_ids.dtype)
        if start + tokens_array.shape[0] > logprobs.shape[0]:
            raise ValueError(
                f"A token sequence of {tokens_array.shape[0]} tokens starting at position {start} "
                f"extends past the {logprobs.shape[0]} rows of the signal."
            )
        if tokens_array.shape[0] == 0:
            log_probabilities.append(0.0)
            continue
        window_ids = token_ids[start : start + tokens_array.shape[0]]
        window_logprobs = np.asarray(logprobs[start : start + tokens_array.shape[0]], dtype=np.float64)
        matches = window_ids == tokens_array[:, np.newaxis]
        found = matches.any(axis=1)
        ranks = np.argmax(matches, axis=1)
        # Per-row normalization over the row's own mass (rows need not sum to 1:
        # a top-k footprint is a truncated distribution).
        row_max = window_logprobs.max(axis=1, keepdims=True)
        row_logsumexp = np.log(np.exp(window_logprobs - row_max).sum(axis=1)) + row_max[:, 0]
        contributions = window_logprobs[np.arange(window_logprobs.shape[0]), ranks] - row_logsumexp
        log_probabilities.append(float(np.where(found, contributions, -np.inf).sum(dtype=np.float64)))
    return log_probabilities


def _position_temperatures(sampling_parameters: TextSamplingParameters, n_positions: int) -> np.ndarray:
    """Per-position temperature for the given number of positions.

    Constant at ``initial_temp`` outside a decaying schedule (and for a single
    position); otherwise linear from ``initial_temp`` on the first position to
    ``resolved_final_temp`` on the last, clamped to ``MIN_DECAY_TEMPERATURE``.
    """
    if not sampling_parameters.use_decaying_temp or n_positions <= 1:
        return np.full(n_positions, sampling_parameters.initial_temp)
    final_temp = sampling_parameters.resolved_final_temp
    progress = np.arange(n_positions, dtype=np.float64) / (n_positions - 1)
    temperatures = sampling_parameters.initial_temp - (sampling_parameters.initial_temp - final_temp) * progress
    return np.maximum(temperatures, MIN_DECAY_TEMPERATURE)


def _resolve_start_positions(start_positions: int | np.integer | Sequence[int], n_sequences: int) -> NDArray[np.int64]:
    """One scoring start row per sequence: a single value applies to all sequences."""
    if isinstance(start_positions, (int, np.integer)):
        starts = np.full(n_sequences, int(start_positions), dtype=np.int64)
    else:
        raw = np.asarray(start_positions)
        if raw.ndim != 1:
            raise ValueError(
                f"Expected one start position per sequence of the batch ({n_sequences}), "
                f"got a {raw.ndim}-dimensional value."
            )
        if raw.shape[0] != n_sequences:
            raise ValueError(
                f"Expected one start position per sequence of the batch ({n_sequences}), got {raw.shape[0]}."
            )
        if not np.issubdtype(raw.dtype, np.integer) and not np.all(raw == np.trunc(raw)):
            raise ValueError(f"Start positions must be integers, got {start_positions!r}.")
        starts = raw.astype(np.int64)
    if (starts < 0).any():
        raise ValueError(f"Start positions must be non-negative, got {start_positions!r}.")
    return starts


def _truncate_rows_top_p(logprobs: NDArray[np.floating], top_p: float) -> NDArray[np.floating]:
    """Top-p truncation of every position of one ``(n_positions, top_k)`` logprob array.

    ``logprobs`` rows are expected sorted by descending logprob. Excluded ranks
    are set to ``-np.inf``; a row whose cumulative top-k mass never reaches
    ``top_p`` is kept as is.
    """
    cumulative_mass = np.cumsum(np.exp(logprobs), axis=1)
    reached = cumulative_mass >= top_p
    # argmax of an all-False row would return 0, so fall back to "keep all k" there.
    cutoff = np.where(reached.any(axis=1), np.argmax(reached, axis=1), logprobs.shape[1] - 1)
    ranks = np.arange(logprobs.shape[1])[np.newaxis, :]
    return np.where(ranks <= cutoff[:, np.newaxis], logprobs, -np.inf)
