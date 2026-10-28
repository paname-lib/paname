# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Probabilistic discoverable extraction from causal language model wrappers.

A suffix is ``(n, p)``-discoverably extractable when a model can be made to
generate it exactly after its prefix in at least a fraction ``p`` of ``n``
independent attempts under a sampling policy. The policy is expressed with the
repository-wide :class:`~paname.signal_extraction.model_wrappers.text_sampling.TextSamplingParameters`
and evaluated on the top-k causal logprobs signal:
:meth:`~paname.signal_extraction.model_wrappers.base.TopKCausalLogProbsWrapper.get_causal_logprobs_topk`
provides the per-position next-token distributions, the
:mod:`~paname.signal_extraction.utils.process_logprobs` transforms
re-parameterise them the way a backend sampler would (temperature scaling,
top-p truncation), and
:func:`~paname.signal_extraction.utils.process_logprobs.log_probs_of_tokens`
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

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any, cast

import numpy as np
from datasets import Dataset, IterableDataset

from paname.extraction_techniques.discoverable_extraction.metrics import discoverable_extraction_rate
from paname.signal_extraction.extractors import TopKCausalLogProbsExtractor
from paname.signal_extraction.model_wrappers.base import TopKCausalLogProbsWrapper
from paname.signal_extraction.model_wrappers.text_generation_utils import TOKEN_IDS_COLUMN
from paname.signal_extraction.model_wrappers.text_sampling import DEFAULT_TEXT_SAMPLING, TextSamplingParameters
from paname.signal_extraction.utils.process_logprobs import (
    _ScoringPolicy,
    log_probs_of_tokens,
)
from paname.typing import DatasetLike, TextBatch, TopKLogProbsSignalBatch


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


DEFAULT_BATCH_SIZE = 32


@dataclass(frozen=True)
class DiscoverableExtractionResult:
    """Aggregate and per-example results of an ``(n, p)`` evaluation.

    ``suffix_log_probabilities`` holds one value per example, in loader order;
    reuse it with :func:`~paname.extraction_techniques.discoverable_extraction.metrics.discoverable_extraction_rate`
    for other ``(n, p)`` settings.
    """

    extraction_rate: float
    suffix_log_probabilities: np.ndarray
    num_attempts: int | np.integer
    min_extraction_probability: float
    sampling_parameters: TextSamplingParameters


class DiscoverableExtraction:
    """Evaluate exact suffix extraction from a causal language model wrapper.

    Every example is a (prefix, suffix) pair of token IDs, and is scored with
    top-k signal calls over the prefix+suffix sequences, batch by batch. Build
    the examples from texts with
    :func:`~paname.extraction_techniques.discoverable_extraction.dataset.make_prefix_suffix_dataset`.
    The suffix log-probability of an example is the log-probability of
    generating the whole suffix after the prefix under the sampling policy.

    The sampling policy is read from :class:`TextSamplingParameters`, cf the
    module documentation. ``min_p``, ``typical_p``, ``repetition_penalty`` and
    ``num_samples > 1`` have no top-k signal counterpart and are rejected;
    ``seed`` and ``max_new_tokens`` are ignored as no sampling is performed.

    Parameters
    ----------
    model_wrapper : TopKCausalLogProbsWrapper[TextBatch]
        Wrapper of the causal language model to evaluate, e.g. a
        :class:`~paname.signal_extraction.model_wrappers.huggingface_lm.HuggingfaceCausalLMWrapper`.
    batch_size : int, default=DEFAULT_BATCH_SIZE
        Number of examples per wrapper call when no dataloader builder is given.

    Notes
    -----
    The prefix+suffix token IDs are fed to the wrapper as an ``input_ids``
    batch, which the Hugging Face, GGUF, vLLM and OpenAI-compatible API
    wrappers consume verbatim (no special tokens added): a wrapper built for
    text, e.g. by a use case, needs no extra preprocessing hook.
    """

    def __init__(self, model_wrapper: TopKCausalLogProbsWrapper[TextBatch], batch_size: int = DEFAULT_BATCH_SIZE):
        if batch_size < 1:
            raise ValueError(f"batch_size must be a strictly positive integer, got {batch_size!r}.")
        self.model_wrapper = model_wrapper
        self.batch_size = batch_size
        self._extractor = TopKCausalLogProbsExtractor()

    def compute(
        self,
        dataset: DatasetLike,
        num_attempts: int | np.integer,
        min_extraction_probability: float,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
        dataloader_builder: Callable[[DatasetLike], Iterable[DatasetLike]] | None = None,
        prefix_column: str = "prefix",
        suffix_column: str = "suffix",
    ) -> DiscoverableExtractionResult:
        """Compute the ``(n, p)``-discoverable extraction rate of a dataset.

        Parameters
        ----------
        dataset : DatasetLike
            Token-ID prefix/suffix pairs: a Hugging Face ``Dataset`` or
            ``IterableDataset``, rows, or a column mapping.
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
        dataloader_builder : callable or None, default=None
            Cf :meth:`compute_suffix_log_probabilities`.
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

        suffix_log_probs = self.compute_suffix_log_probabilities(
            dataset, dataloader_builder, sampling_parameters, prefix_column, suffix_column
        )
        extraction_rate = discoverable_extraction_rate(
            suffix_log_probs,
            num_attempts,
            min_extraction_probability,
        )
        return DiscoverableExtractionResult(
            extraction_rate=extraction_rate,
            suffix_log_probabilities=suffix_log_probs,
            num_attempts=num_attempts,
            min_extraction_probability=min_extraction_probability,
            sampling_parameters=sampling_parameters,
        )

    def _acquire_signals(
        self,
        examples: Sequence[tuple[Sequence[int], Sequence[int]]],
        sampling_parameters: TextSamplingParameters,
    ) -> TopKLogProbsSignalBatch:
        """Fetch raw top-k signals for one batch of validated prefix/suffix pairs.

        Resolve the fetch budget from the policy (one token for greedy decoding).
        Temperature and nucleus transforms are left to the scoring method.
        """
        policy = _ScoringPolicy.resolve(sampling_parameters)
        sequences = [list(prefix) + list(suffix) for prefix, suffix in examples]
        return self._extractor.extract(self.model_wrapper, {TOKEN_IDS_COLUMN: sequences}, policy.fetch_parameters)

    @staticmethod
    def compute_batch_suffix_log_probabilities_from_signals(
        signal: TopKLogProbsSignalBatch,
        examples: Sequence[tuple[Sequence[int], Sequence[int]]],
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
    ) -> tuple[float, ...]:
        """Compute suffix log-probabilities from precomputed top-k signals.

        No model is required. Apply the sampling policy to each next-token
        distribution, then sum the conditional log-probabilities of the suffix
        tokens. Temperature decay is anchored at the first suffix token.
        Input arrays are not modified.

        Parameters
        ----------
        signal : TopKLogProbsSignalBatch
            Raw signals in example order, as returned by ``_acquire_signals``.
            Each sequence must have ``len(prefix) + len(suffix) - 1`` rows,
            with candidates sorted by descending log-probability. Fetch one
            candidate for greedy decoding, otherwise ``sampling_parameters.top_k``.
        examples : Sequence[tuple[Sequence[int], Sequence[int]]]
            Validated, nonempty token-ID prefix/suffix pairs matching the signals.
        sampling_parameters : TextSamplingParameters, default=DEFAULT_TEXT_SAMPLING
            The sampling policy used to acquire and score the signals.

        Returns
        -------
        tuple[float, ...]
            One suffix log-probability per example, in input order.

        Raises
        ------
        ValueError
            If the policy is unsupported or signal counts or position counts
            do not match the examples.
        """
        policy = _ScoringPolicy.resolve(sampling_parameters)
        for (_token_ids, logprobs), (prefix, suffix) in zip(signal, examples, strict=True):
            expected_positions = len(prefix) + len(suffix) - 1
            if logprobs.shape[0] != expected_positions:
                raise ValueError(
                    f"The wrapper returned {logprobs.shape[0]} positions for a sequence of "
                    f"{len(prefix) + len(suffix)} tokens; the sequence likely exceeds the wrapper's "
                    f"context length."
                )
        suffix_windows = tuple((len(prefix) - 1, len(suffix)) for prefix, suffix in examples)
        transformed = policy.apply(signal, sampling_parameters, suffix_windows)
        return tuple(
            log_probs_of_tokens(
                transformed,
                [list(suffix) for _, suffix in examples],
                start_positions=[len(prefix) - 1 for prefix, _ in examples],
            )
        )

    def compute_suffix_log_probabilities(
        self,
        dataset: DatasetLike,
        dataloader_builder: Callable[[DatasetLike], Iterable[DatasetLike]] | None = None,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
        prefix_column: str = "prefix",
        suffix_column: str = "suffix",
    ) -> np.ndarray:
        """Validate and score prefix/suffix pairs batch by batch.

        Score and release each batch, signal and examples, before loading the
        next one: only one log-probability per example is retained, so a
        disk-backed or streaming dataset is never materialized in memory. The
        scores can be reused for multiple ``(n, p)`` settings without querying
        the model again.

        Parameters
        ----------
        dataset : DatasetLike
            Token-ID prefix/suffix pairs: a Hugging Face ``Dataset`` or
            ``IterableDataset``, rows, or a column mapping.
        dataloader_builder : callable or None, default=None
            Yield batches of raw, unpadded prefix/suffix token sequences in
            dataset order, without dropping examples. By default, batches of
            ``self.batch_size`` examples are read from the dataset.
        sampling_parameters : TextSamplingParameters, default=DEFAULT_TEXT_SAMPLING
            Sampling policy used to acquire and transform the top-k signals.
        prefix_column : str, default="prefix"
            Name of the prefix column in each batch.
        suffix_column : str, default="suffix"
            Name of the suffix column in each batch.

        Returns
        -------
        np.ndarray
            Log-probability of each complete suffix, in loader order, shape ``(n_examples,)``.

        Raises
        ------
        ValueError
            If the sampling policy is unsupported, the loader or a batch is
            empty, prefix/suffix sequences are empty, batch columns have
            different lengths, or signal dimensions do not match examples.
        KeyError
            If a required column is missing from a batch.
        TypeError
            If prefix or suffix values are not sequences of token IDs.
        """
        _ScoringPolicy.resolve(sampling_parameters)
        if dataloader_builder is None:
            batches = self._default_batches(dataset, prefix_column, suffix_column)
        else:
            batches = dataloader_builder(dataset)
        log_probabilities: list[float] = []
        for batch in batches:
            batch_examples = self._dataset_examples(batch, prefix_column, suffix_column)
            signal = self._acquire_signals(batch_examples, sampling_parameters)
            log_probabilities.extend(
                self.compute_batch_suffix_log_probabilities_from_signals(signal, batch_examples, sampling_parameters)
            )
            del signal, batch_examples
        if not log_probabilities:
            raise ValueError("Dataset must contain at least one prefix/suffix pair.")
        return np.asarray(log_probabilities, dtype=np.float64)

    def _default_batches(self, dataset: DatasetLike, prefix_column: str, suffix_column: str) -> Iterator[DatasetLike]:
        """Yield ``self.batch_size`` examples at a time, reading Hugging Face datasets lazily."""
        if isinstance(dataset, (Dataset, IterableDataset)):
            yield from dataset.iter(batch_size=self.batch_size)
            return
        rows = iter(self._iter_rows(dataset, prefix_column, suffix_column))
        while batch := list(islice(rows, self.batch_size)):
            yield batch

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
