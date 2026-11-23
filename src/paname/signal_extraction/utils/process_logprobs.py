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
``truncate_logprobs_top_p(scale_logprobs_temperature(batch, params), params.top_p)``.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from paname.signal_extraction.utils.text_generation import TextSamplingParameters, resolved_temperature_for_step
from paname.typing import TopKLogProbsSignalBatch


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
    :class:`~paname.signal_extraction.utils.text_generation.DecayingTemperatureWarper`.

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


def truncate_logprobs_top_p(batch: TopKLogProbsSignalBatch, top_p: float) -> TopKLogProbsSignalBatch:
    """Apply top-p (nucleus) truncation to the top-k logprobs of a batch.

    At each position, keeps the smallest prefix of the logprob row (already
    sorted by descending logprob) whose cumulative probability mass reaches
    ``top_p``, including the crossing token; every rank past
    the prefix is set to ``-inf``. Rank 0 is always kept. Since only the top-k of
    the next-token distribution is available, a position whose top-k mass is
    below ``top_p`` keeps all k tokens.

    Parameters
    ----------
    batch : TopKLogProbsSignalBatch
        ``(token_ids, logprobs)`` pairs from ``get_causal_logprobs_topk``, each of
        shape ``(n_positions, top_k)``, rows sorted by descending logprob.
    top_p : float
        Nucleus cutoff in (0, 1]. ``top_p=1`` disables the truncation.

    Returns
    -------
    TopKLogProbsSignalBatch
        A new batch of the same shape, with excluded ranks set to ``-inf``; the
        token ids are passed through unchanged and the input arrays are not
        modified. For ``top_p=1`` the input batch is returned as is.

    Raises
    ------
    ValueError
        If ``top_p`` is outside (0, 1].
    """
    if not 0 < top_p <= 1:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}.")
    if top_p >= 1.0:
        return batch
    truncated: TopKLogProbsSignalBatch = []
    for token_ids, logprobs in batch:
        truncated.append((token_ids, _truncate_rows_top_p(logprobs, top_p)))
    return truncated


def log_probs_of_tokens(
    batch: TopKLogProbsSignalBatch,
    token_sequences: Sequence[Sequence[int]],
    start_positions: int | np.integer | Sequence[int] = 0,
) -> list[float]:
    """Return one summed token-sequence log-probability per batch entry.

    Score token ``j`` at row ``start + j``, normalizing over that row's
    remaining top-k mass. Missing or excluded tokens score ``-inf``;
    empty sequences score ``0.0``. Input arrays are not modified.

    Provide one token sequence per batch entry. ``start_positions`` is a
    nonnegative row offset shared by all entries, or one offset per entry.
    Token sequences must be one-dimensional and contain integer IDs.
    Mismatched counts, invalid offsets, or sequences extending beyond the
    signal rows raise ``ValueError``.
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
    return np.fromiter(
        (
            resolved_temperature_for_step(
                pos, sampling_parameters.initial_temp, sampling_parameters.resolved_final_temp, n_positions - 1
            )
            for pos in range(n_positions)
        ),
        dtype=np.float64,
        count=n_positions,
    )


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


@dataclass(frozen=True)
class _ScoringPolicy:
    """Resolved scoring of a sampling policy: the wrapper fetch and the signal transforms."""

    fetch_parameters: TextSamplingParameters
    temper: bool
    decaying: bool
    nucleus: bool

    @staticmethod
    def resolve(sampling_parameters: TextSamplingParameters) -> "_ScoringPolicy":
        """Resolve the sampling policy to a top-k fetch and a transform chain.

        Parameters
        ----------
        sampling_parameters : TextSamplingParameters
            The sampling policy to resolve.

        Returns
        -------
        _ScoringPolicy
            The fetch parameters for the wrapper call and the transforms to
            apply to the returned signal.

        Raises
        ------
        ValueError
            If a parameter has no top-k signal counterpart.
        """
        if sampling_parameters.num_samples > 1:
            raise ValueError(
                f"num_samples must be 1 (the scoring is over a single distribution), "
                f"got {sampling_parameters.num_samples}."
            )
        if sampling_parameters.min_p > 0:
            raise ValueError(f"min_p has no top-k signal counterpart, got {sampling_parameters.min_p}.")
        if sampling_parameters.typical_p < 1.0:
            raise ValueError(f"typical_p has no top-k signal counterpart, got {sampling_parameters.typical_p}.")
        if sampling_parameters.repetition_penalty != 1.0:
            raise ValueError(
                f"repetition_penalty has no top-k signal counterpart, got {sampling_parameters.repetition_penalty}."
            )
        if (not sampling_parameters.do_sample) or sampling_parameters.top_k == 1:
            # Greedy decoding (and the degenerate top-1 distribution) scores the argmax only:
            # one fetched token per position, no transform.
            return _ScoringPolicy(
                fetch_parameters=TextSamplingParameters(top_k=1), temper=False, decaying=False, nucleus=False
            )
        return _ScoringPolicy(
            fetch_parameters=sampling_parameters,
            temper=sampling_parameters.initial_temp != 1.0 or sampling_parameters.use_decaying_temp,
            decaying=sampling_parameters.use_decaying_temp,
            nucleus=sampling_parameters.top_p < 1.0,
        )

    def apply(
        self,
        signal: TopKLogProbsSignalBatch,
        parameters: TextSamplingParameters,
        suffix_windows: Sequence[tuple[int, int]],
    ) -> TopKLogProbsSignalBatch:
        transformed = signal
        if self.temper:
            if self.decaying:
                # The decay steps on generated tokens only: the suffix window, not the whole
                # prefix+suffix signal, spans the initial-to-final temperature schedule.
                transformed = _temper_decaying(transformed, parameters, suffix_windows)
            else:
                transformed = scale_logprobs_temperature(transformed, parameters)
            if self.nucleus:
                # Temperature scaling changes the row mass: the nucleus must cut the
                # softmax-normalized tempered mass to match the backend sampler.
                transformed = normalize_logprobs(transformed)
        if self.nucleus:
            transformed = truncate_logprobs_top_p(transformed, parameters.top_p)
        return transformed


def normalize_logprobs(batch: TopKLogProbsSignalBatch) -> TopKLogProbsSignalBatch:
    """Re-normalize every logprob row over its own mass (the input arrays are not modified)."""
    normalized: TopKLogProbsSignalBatch = []
    for token_ids, logprobs in batch:
        row_max = np.max(logprobs, axis=1, keepdims=True)
        logsumexp = np.log(np.exp(logprobs - row_max).sum(axis=1, keepdims=True)) + row_max
        normalized.append((token_ids, logprobs - np.where(np.isfinite(logsumexp), logsumexp, 0.0)))
    return normalized


def _suffix_window_temperatures(parameters: TextSamplingParameters, length: int) -> np.ndarray:
    """Per-token temperature of a suffix window under a decaying schedule.

    The first generated token (the first suffix token) holds ``initial_temp``;
    the last holds ``resolved_final_temp``; a single token holds the initial
    temperature. Clamped to ``MIN_DECAY_TEMPERATURE`` as in the transform.
    """
    if length <= 1:
        return np.full(length, parameters.initial_temp, dtype=np.float64)
    return np.fromiter(
        (
            resolved_temperature_for_step(idx, parameters.initial_temp, parameters.resolved_final_temp, length - 1)
            for idx in range(length)
        ),
        dtype=np.float64,
        count=length,
    )


def _temper_decaying(
    batch: TopKLogProbsSignalBatch,
    parameters: TextSamplingParameters,
    suffix_windows: Sequence[tuple[int, int]],
) -> TopKLogProbsSignalBatch:
    """Temper a signal with a decaying schedule anchored at the first generated token."""
    tempered: TopKLogProbsSignalBatch = []
    for (token_ids, logprobs), (start, length) in zip(batch, suffix_windows, strict=True):
        temperatures = np.full(logprobs.shape[0], parameters.initial_temp, dtype=np.float64)
        temperatures[start : start + length] = _suffix_window_temperatures(parameters, length)
        tempered.append((token_ids, logprobs / temperatures[:, np.newaxis]))
    return tempered
