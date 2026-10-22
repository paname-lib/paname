# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Probabilistic discoverable extraction from causal language model wrappers.

A suffix is ``(n, p)``-discoverably extractable when a model can be made to
generate it exactly after its prefix in at least a fraction ``p`` of ``n``
independent attempts under a sampling policy. The policy is expressed with the
repository-wide :class:`~paname.signal_extraction.model_wrappers.base.TextSamplingParameters`
and evaluated on the top-k causal logprobs signal:
:meth:`~paname.signal_extraction.model_wrappers.base.TopKCausalLogProbsWrapper.get_causal_logprobs_topk`
provides the per-position next-token distributions, the
:mod:`~paname.signal_extraction.model_wrappers.process_logprobs` transforms
re-parameterise them the way a backend sampler would (temperature scaling,
top-p truncation), and
:func:`~paname.signal_extraction.model_wrappers.process_logprobs.log_probs_of_tokens`
scores the suffix within those distributions.

The sampling policy is read from ``TextSamplingParameters``:

+-------------------+------------------------------------------------+
| Policy            | Parameters                                     |
+===================+================================================+
| greedy            | ``initial_temp == 0`` or ``top_k == 1``        |
+-------------------+------------------------------------------------+
| top-k             | ``top_p == 1`` and ``top_k > 1``               |
+-------------------+------------------------------------------------+
| nucleus (top-p)   | ``top_p < 1`` (``top_k`` is the fetch budget)  |
+-------------------+------------------------------------------------+

For the nucleus policy the per-position nucleus is capped at the top
``top_k`` fetched tokens, the top-k-only approximation shared by the
``process_logprobs`` transforms.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from paname.discoverable_extraction.metrics import discoverable_extraction_rate
from paname.signal_extraction.extractors import TopKCausalLogProbsExtractor
from paname.signal_extraction.model_wrappers.base import (
    DEFAULT_TEXT_SAMPLING,
    MIN_DECAY_TEMPERATURE,
    TextSamplingParameters,
    TopKCausalLogProbsWrapper,
)
from paname.signal_extraction.model_wrappers.process_logprobs import (
    log_probs_of_tokens,
    scale_logprobs_temperature,
    truncate_logprobs_top_p,
)
from paname.typing import TextBatch, TopKLogProbsSignalBatch


DatasetLike = Iterable[Mapping[str, Any]] | Mapping[str, Any]


def _is_token_ids(value: Any) -> bool:
    """Return whether the value is a sequence of token IDs, rather than a string or byte container."""
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, Sequence):
        return False
    return all(isinstance(token, (int, np.integer)) and not isinstance(token, bool) and token >= 0 for token in value)


def _is_token_sequence_shape(value: Any) -> bool:
    """Flat sequence of integers, sign unchecked.

    Single-example detection in :meth:`DiscoverableExtraction._iter_rows` uses this
    shape-only check (rather than :func:`_is_token_ids`) so that an invalid single
    example — e.g. a negative token ID — still reaches the row-level validation with
    its canonical error, rather than the column-mismatch one.
    """
    if isinstance(value, (str, bytes, bytearray, memoryview)) or not isinstance(value, Sequence):
        return False
    return all(isinstance(token, (int, np.integer)) and not isinstance(token, bool) for token in value)


@dataclass(frozen=True)
class ExampleExtraction:
    """Token-ID prefix/suffix pair included in a discoverable extraction evaluation."""

    prefix: tuple[int, ...]
    suffix: tuple[int, ...]


@dataclass(frozen=True)
class DiscoverableExtractionResult:
    """Aggregate and per-example results of an ``(n, p)`` evaluation."""

    extraction_rate: float
    examples: tuple[ExampleExtraction, ...]
    num_attempts: int | np.integer
    min_extraction_probability: float
    sampling_parameters: TextSamplingParameters


@dataclass(frozen=True)
class _ScoringPolicy:
    """Resolved scoring of a sampling policy: the wrapper fetch and the signal transforms."""

    fetch_parameters: TextSamplingParameters
    temper: bool
    decaying: bool
    nucleus: bool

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
                transformed = _normalize_rows(transformed)
        if self.nucleus:
            transformed = truncate_logprobs_top_p(transformed, parameters)
        return transformed


def _normalize_rows(batch: TopKLogProbsSignalBatch) -> TopKLogProbsSignalBatch:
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
    progress = np.arange(length, dtype=np.float64) / (length - 1)
    temperatures = parameters.initial_temp - (parameters.initial_temp - parameters.resolved_final_temp) * progress
    return np.maximum(temperatures, MIN_DECAY_TEMPERATURE)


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


class DiscoverableExtraction:
    """Evaluate exact suffix extraction from a causal language model wrapper.

    Every example is a (prefix, suffix) pair of token IDs, and is scored with
    top-k signal calls over the prefix+suffix sequences, at most
    ``max_batch_size`` sequences per call. The suffix log-probability of an
    example is the log-probability of generating the whole suffix after the
    prefix under the sampling policy.

    The sampling policy is read from :class:`TextSamplingParameters`, cf the
    module documentation. ``min_p``, ``typical_p``, ``repetition_penalty`` and
    ``num_samples > 1`` have no top-k signal counterpart and are rejected;
    ``seed`` and ``max_new_tokens`` are ignored as no sampling is performed.

    Parameters
    ----------
    model_wrapper : TopKCausalLogProbsWrapper[TextBatch]
        Wrapper of the causal language model to evaluate, e.g. a
        :class:`~paname.signal_extraction.model_wrappers.huggingface_lm.HuggingfaceCausalLMWrapper`.
    max_batch_size : int or numpy integer, default=64
        Maximum number of sequences scored in a single wrapper call. The
        examples are scored in batches of this size to bound the peak memory
        (the per-call logits scale with the batch size and the vocabulary
        size).

    Notes
    -----
    The (prefix, suffix) token IDs are fed to the wrapper through the ``text``
    column. Wrappers whose default preprocessing only accepts text must be
    constructed with a ``custom_preprocess_batch`` hook that converts the token
    ID sequences into the backend-specific input:

    - Hugging Face:
      :func:`use_cases.huggingface_text_helpers.make_token_id_batch_preprocessor`
      (cf the Wikipedia use case and the quickstart notebook);
    - GGUF: a hook returning the token ID sequences as-is;
    - vLLM offline and OpenAI-compatible API: a hook returning the token ID
      sequences, which the wrappers consume verbatim (``TokensPrompt`` for
      vLLM, a token-ID prompt list for the API, truncated at the token level).
    """

    def __init__(self, model_wrapper: TopKCausalLogProbsWrapper[TextBatch], max_batch_size: int | np.integer = 64):
        if not isinstance(max_batch_size, (int, np.integer)) or max_batch_size < 1:
            raise ValueError(f"max_batch_size must be a strictly positive integer, got {max_batch_size!r}.")
        self.model_wrapper = model_wrapper
        self._max_batch_size = int(max_batch_size)
        self._extractor = TopKCausalLogProbsExtractor()

    def evaluate(
        self,
        dataset: DatasetLike,
        num_attempts: int | np.integer,
        min_extraction_probability: float,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
        prefix_column: str = "prefix",
        suffix_column: str = "suffix",
    ) -> DiscoverableExtractionResult:
        """Compute the ``(n, p)``-discoverable extraction rate of a dataset.

        Parameters
        ----------
        dataset : DatasetLike
            Token-ID prefix/suffix pairs represented as rows or as a column mapping.
        num_attempts : int or numpy integer
            Number of independent generation attempts per example.
        min_extraction_probability : float
            Minimum probability of generating the suffix at least once after
            ``num_attempts`` attempts.
        sampling_parameters : TextSamplingParameters, default=DEFAULT_TEXT_SAMPLING
            The generation distribution the suffixes are scored under, cf the
            class documentation. ``DEFAULT_TEXT_SAMPLING`` is a top-k policy
            (top-k 40, temperature 1); pass e.g.
            ``TextSamplingParameters(top_k=1)`` for the greedy baseline.
        prefix_column : str, default="prefix"
            Name of the prefix column.
        suffix_column : str, default="suffix"
            Name of the suffix column.

        Returns
        -------
        DiscoverableExtractionResult
            Aggregate rate and per-example extraction measurements.

        Raises
        ------
        ValueError
            If ``num_attempts`` or ``min_extraction_probability`` is invalid,
            if the dataset is empty or has columns of different lengths, or if
            the sampling policy is not representable by the top-k signal.
        KeyError
            If a required column is missing.
        TypeError
            If prefix and suffix values are not sequences of token IDs.
        """

        if not isinstance(num_attempts, (int, np.integer)) or num_attempts < 1:
            raise ValueError(f"num_attempts must be a strictly positive integer, got {num_attempts!r}.")
        if not 0 <= min_extraction_probability <= 1:
            raise ValueError(f"min_extraction_probability must be in [0, 1], got {min_extraction_probability}.")

        examples = self._dataset_examples(dataset, prefix_column, suffix_column)
        suffix_log_probabilities = self._compute_example_log_probabilities(examples, sampling_parameters)
        extraction_rate = discoverable_extraction_rate(
            suffix_log_probabilities,
            num_attempts,
            min_extraction_probability,
        )
        return DiscoverableExtractionResult(
            extraction_rate=extraction_rate,
            examples=tuple(ExampleExtraction(tuple(prefix), tuple(suffix)) for prefix, suffix in examples),
            num_attempts=num_attempts,
            min_extraction_probability=min_extraction_probability,
            sampling_parameters=sampling_parameters,
        )

    def suffix_log_probabilities(
        self,
        dataset: DatasetLike,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
        prefix_column: str = "prefix",
        suffix_column: str = "suffix",
    ) -> tuple[float, ...]:
        """Compute suffix log-probabilities without evaluating an ``(n, p)`` rate.

        Parameters
        ----------
        dataset : DatasetLike
            Token-ID prefix/suffix pairs represented as rows or as a column mapping.
        sampling_parameters : TextSamplingParameters, default=DEFAULT_TEXT_SAMPLING
            The generation distribution the suffixes are scored under, cf the
            class documentation.
        prefix_column : str, default="prefix"
            Name of the prefix column.
        suffix_column : str, default="suffix"
            Name of the suffix column.

        Returns
        -------
        tuple[float, ...]
            Log-probability of each complete suffix in dataset order.

        Raises
        ------
        ValueError
            If the dataset is empty or its columns have different lengths, or
            if the sampling policy is not representable by the top-k signal.
        KeyError
            If a required column is missing.
        TypeError
            If prefix and suffix values are not sequences of token IDs.
        """

        examples = self._dataset_examples(dataset, prefix_column, suffix_column)
        return self._compute_example_log_probabilities(examples, sampling_parameters)

    @staticmethod
    def _resolve_policy(sampling_parameters: TextSamplingParameters) -> _ScoringPolicy:
        """Resolve the sampling policy to a top-k fetch and a transform chain.

        Parameters
        ----------
        sampling_parameters : TextSamplingParameters
            The sampling policy, cf the class documentation.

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

    def _compute_example_log_probabilities(
        self,
        examples: Sequence[tuple[Sequence[int], Sequence[int]]],
        sampling_parameters: TextSamplingParameters,
    ) -> tuple[float, ...]:
        """Compute suffix log-probabilities for validated examples.

        The examples are scored in wrapper calls of at most
        ``max_batch_size`` sequences each: within a call, the prefix
        followed by the suffix of every example is fetched together, the
        signal is re-parameterised per the resolved policy, and the suffix
        log-probability of an example is the log-probability of its suffix
        tokens within the re-parameterised rows covering them.

        Parameters
        ----------
        examples : Sequence[tuple[Sequence[int], Sequence[int]]]
            Validated token-ID ``(prefix, suffix)`` pairs in dataset order.
        sampling_parameters : TextSamplingParameters
            The sampling policy the suffixes are scored under.

        Returns
        -------
        tuple[float, ...]
            Per-example suffix log-probabilities in input order.

        Raises
        ------
        ValueError
            If a wrapper returns a number of positions inconsistent with the
            token IDs (the sequence likely exceeds the wrapper's context).
        """
        policy = self._resolve_policy(sampling_parameters)

        log_probabilities: list[float] = []
        for start in range(0, len(examples), self._max_batch_size):
            batch_examples = examples[start : start + self._max_batch_size]

            sequences = [list(prefix) + list(suffix) for prefix, suffix in batch_examples]
            signal = self._extractor.extract(self.model_wrapper, {"text": sequences}, policy.fetch_parameters)
            suffix_windows = tuple((len(prefix) - 1, len(suffix)) for prefix, suffix in batch_examples)
            signal = policy.apply(signal, sampling_parameters, suffix_windows)

            for (_token_ids, logprobs), (prefix, suffix) in zip(signal, batch_examples, strict=True):
                expected_positions = len(prefix) + len(suffix) - 1
                if logprobs.shape[0] != expected_positions:
                    raise ValueError(
                        f"The wrapper returned {logprobs.shape[0]} positions for a sequence of "
                        f"{len(prefix) + len(suffix)} tokens; the sequence likely exceeds the wrapper's "
                        f"context length."
                    )

            log_probabilities.extend(
                log_probs_of_tokens(
                    signal,
                    [list(suffix) for _, suffix in batch_examples],
                    start_positions=[len(prefix) - 1 for prefix, _ in batch_examples],
                )
            )
        return tuple(log_probabilities)

    @staticmethod
    def _dataset_examples(
        dataset: DatasetLike,
        prefix_column: str,
        suffix_column: str,
    ) -> list[tuple[Sequence[int], Sequence[int]]]:
        """Materialize and validate token-ID prefix/suffix pairs from a dataset.

        Parameters
        ----------
        dataset : DatasetLike
            Token-ID prefix/suffix pairs represented as rows or as a column mapping.
        prefix_column : str
            Name of the prefix column.
        suffix_column : str
            Name of the suffix column.

        Returns
        -------
        list[tuple[Sequence[int], Sequence[int]]]
            Validated ``(prefix, suffix)`` token-ID pairs in dataset order.

        Raises
        ------
        ValueError
            If the dataset is empty or its columns have different lengths.
        KeyError
            If a required column is missing.
        TypeError
            If prefix and suffix values are not sequences of token IDs.
        """

        examples = []
        for row in DiscoverableExtraction._iter_rows(dataset, prefix_column, suffix_column):
            prefix = row[prefix_column]
            suffix = row[suffix_column]
            if not _is_token_ids(prefix) or not _is_token_ids(suffix):
                raise TypeError("Prefix and suffix values must be sequences of token IDs.")
            if not prefix:
                raise ValueError("The prefix must contain at least one token ID.")
            if not suffix:
                raise ValueError("The suffix must contain at least one token ID.")
            examples.append((prefix, suffix))
        if not examples:
            raise ValueError("The dataset must contain at least one prefix/suffix pair.")
        return examples

    @staticmethod
    def _iter_rows(dataset: DatasetLike, prefix_column: str, suffix_column: str) -> Iterable[Mapping[str, Any]]:
        """Yield prefix/suffix rows from row-based or column-based datasets.

        Parameters
        ----------
        dataset : DatasetLike
            Dataset represented as an iterable of rows or as a column mapping.
        prefix_column : str
            Name of the prefix column.
        suffix_column : str
            Name of the suffix column.

        Yields
        ------
        Mapping[str, Any]
            One mapping containing a prefix and a suffix.

        Raises
        ------
        ValueError
            If column-based inputs have different lengths.
        KeyError
            If a required column is missing.
        """

        if isinstance(dataset, Mapping):
            columns = cast(Mapping[str, Any], dataset)
            if prefix_column not in columns or suffix_column not in columns:
                raise KeyError(f"Dataset must contain {prefix_column!r} and {suffix_column!r} columns.")
            prefixes = columns[prefix_column]
            suffixes = columns[suffix_column]
            if _is_token_sequence_shape(prefixes) and _is_token_sequence_shape(suffixes):
                # A single example given as two token ID sequences.
                yield {prefix_column: prefixes, suffix_column: suffixes}
                return
            if _is_token_ids(prefixes) or _is_token_ids(suffixes):
                raise TypeError(
                    "Prefix and suffix columns must both be token ID sequences or sequences of token ID sequences."
                )
            if len(prefixes) != len(suffixes):
                raise ValueError("Prefix and suffix columns must have the same length.")
            yield from (
                {prefix_column: prefix, suffix_column: suffix}
                for prefix, suffix in zip(prefixes, suffixes, strict=True)
            )
            return

        rows = cast(Iterable[Mapping[str, Any]], dataset)
        for row in rows:
            if prefix_column not in row or suffix_column not in row:
                raise KeyError(f"Dataset must contain {prefix_column!r} and {suffix_column!r} columns.")
            yield row
