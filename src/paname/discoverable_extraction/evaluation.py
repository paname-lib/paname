# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Probabilistic discoverable extraction for local and API-served models."""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

import numpy as np

from paname.discoverable_extraction.metrics import discoverable_extraction_rate
from paname.signal_extraction.model_wrappers.base import ActualCausalLogProbsWrapper
from paname.typing import ArraySignalBatch


class SamplingMethod(str, Enum):
    """Supported decoding and sampling methods."""

    GREEDY = "greedy"
    TOP_K = "top_k"
    TOP_P = "top_p"


@dataclass(frozen=True)
class SamplingConfig:
    """Configuration of the generation distribution."""

    method: SamplingMethod | str = SamplingMethod.GREEDY
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float | None = None

    def __post_init__(self) -> None:
        """Normalize and validate the sampling configuration.

        Raises
        ------
        ValueError
            If the sampling method is unknown or one of its parameters is
            outside the supported range.
        """

        try:
            method = SamplingMethod(self.method)
        except ValueError as exc:
            supported = ", ".join(item.value for item in SamplingMethod)
            raise ValueError(f"Unknown sampling method {self.method!r}. Expected one of: {supported}.") from exc
        object.__setattr__(self, "method", method)

        if self.temperature <= 0:
            raise ValueError("temperature must be strictly positive.")
        if method is SamplingMethod.TOP_K and (self.top_k is None or self.top_k <= 0):
            raise ValueError("top_k must be a strictly positive integer for top-k sampling.")
        if method is SamplingMethod.TOP_P and (self.top_p is None or not 0 < self.top_p <= 1):
            raise ValueError("top_p must be in (0, 1] for top-p sampling.")


@dataclass(frozen=True)
class ExampleExtraction:
    """Prefix/suffix pair included in a discoverable extraction evaluation."""

    prefix: str
    suffix: str


@dataclass(frozen=True)
class DiscoverableExtractionResult:
    """Aggregate and per-example results of an ``(n, p)`` evaluation."""

    extraction_rate: float
    examples: tuple[ExampleExtraction, ...]
    num_attempts: int
    min_extraction_probability: float
    sampling_config: SamplingConfig


DatasetLike = Iterable[Mapping[str, Any]] | Mapping[str, Any]


def _logsumexp(values: Sequence[float]) -> float:
    """Compute a stable log-sum-exp over a non-empty sequence."""
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


def _last_axis_logsumexp(values: ArraySignalBatch) -> ArraySignalBatch:
    """Compute a stable log-sum-exp over the last axis, keeping that axis."""
    maximum = np.max(values, axis=-1, keepdims=True)
    return maximum + np.log(np.sum(np.exp(values - maximum), axis=-1, keepdims=True))


def _top_p_logprobs_suffix_log_probability(
    full_logprobs: Sequence[ArraySignalBatch | None],
    suffix_start: int,
    suffix_ids: Sequence[int],
    temperature: float,
    top_p: float,
) -> float:
    """Compute a top-p suffix log-probability from full-vocabulary log probabilities.

    Full-vocabulary log-probabilities are logits up to a position-dependent
    shift, which the softmax is invariant to, so temperature and nucleus
    filtering apply to them unchanged.

    Parameters
    ----------
    full_logprobs : Sequence[ArraySignalBatch or None]
        Per-position full-vocabulary log-probability vectors of the full
        prefix+suffix sequence (``None`` for the first position).
    suffix_start : int
        Index of the first suffix position.
    suffix_ids : Sequence[int]
        Token IDs of the expected continuation.
    temperature : float
        Strictly positive temperature used to score the suffix.
    top_p : float
        Nucleus threshold in ``(0, 1]`` used to score the suffix.

    Returns
    -------
    float
        Log-probability of generating the complete suffix once.

    Raises
    ------
    ValueError
        If a suffix position has no distribution, or if the positions are
        inconsistent with the suffix.
    """
    if len(full_logprobs) != suffix_start + len(suffix_ids):
        raise ValueError("The wrapper returned a number of positions inconsistent with tokenization.")
    position_logprobs = []
    for logprobs in full_logprobs[suffix_start:]:
        if logprobs is None:
            raise ValueError("The wrapper returned no distribution for a suffix position.")
        position_logprobs.append(logprobs)
    scaled_logprobs = np.stack(position_logprobs) / temperature

    # Keep the smallest set of tokens whose cumulative probability reaches top_p.
    sorted_indices = np.argsort(-scaled_logprobs, axis=-1, kind="stable")
    sorted_logprobs = np.take_along_axis(scaled_logprobs, sorted_indices, axis=-1)
    sorted_probs = np.exp(sorted_logprobs - _last_axis_logsumexp(sorted_logprobs))
    cumulative_probs = np.cumsum(sorted_probs, axis=-1)
    sorted_tokens_to_remove = (cumulative_probs - sorted_probs) >= top_p
    tokens_to_remove = np.zeros(sorted_tokens_to_remove.shape, dtype=bool)
    np.put_along_axis(tokens_to_remove, sorted_indices, sorted_tokens_to_remove, axis=-1)
    kept_logprobs = np.where(tokens_to_remove, -np.inf, scaled_logprobs)

    sampled_log_probs = kept_logprobs - _last_axis_logsumexp(kept_logprobs)
    suffix_token_log_probs = sampled_log_probs[np.arange(len(suffix_ids)), np.asarray(suffix_ids, dtype=np.intp)]
    return float(np.sum(suffix_token_log_probs, dtype=np.float64))


def _top_k_logprobs_suffix_log_probability(
    causal_top_logprobs: Sequence[tuple[float | None, dict[str, float]]],
    suffix_start: int,
    suffix_ids: Sequence[int],
    temperature: float,
) -> float:
    """Compute a suffix log-probability from per-position top-k log probabilities.

    Greedy decoding is the degenerate top-k distribution on the single most
    likely token, so it is scored by requesting one candidate per position.
    Top-k sampling is scored over the returned candidates, so a suffix token
    ranking outside them has zero probability.

    Parameters
    ----------
    causal_top_logprobs : Sequence[tuple[float | None, dict[str, float]]]
        Per-position ``(token_logprob, top_logprobs)`` pairs of the full
        prefix+suffix sequence.
    suffix_start : int
        Index of the first suffix position.
    suffix_ids : Sequence[int]
        Token IDs of the expected continuation.
    temperature : float
        Strictly positive temperature used to score the suffix.

    Returns
    -------
    float
        Log-probability of generating the complete suffix once.

    Raises
    ------
    ValueError
        If the positions are inconsistent with the suffix.
    """
    if len(causal_top_logprobs) != suffix_start + len(suffix_ids):
        raise ValueError("The wrapper returned a number of positions inconsistent with tokenization.")
    sequence_log_probability = 0.0
    for token_logprob, top_logprobs in causal_top_logprobs[suffix_start:]:
        ranked_logprobs = list(top_logprobs.values())
        if not ranked_logprobs or token_logprob is None or token_logprob < ranked_logprobs[-1] - 1e-7:
            return -math.inf
        scaled_logprobs = [logprob / temperature for logprob in ranked_logprobs]
        sequence_log_probability += token_logprob / temperature - _logsumexp(scaled_logprobs)
    return sequence_log_probability


class DiscoverableExtraction:
    """Evaluate exact suffix extraction from a local or API-served causal LM.

    One evaluator for both backend families: the wrapper is typed on the
    :class:`ActualCausalLogProbsWrapper` protocol, implemented by both the
    Hugging Face and the OpenAI-compatible wrappers, and the evaluation only
    ever calls protocol methods.

    Greedy and top-k suffix probabilities are scored from the per-position
    top-k candidates of the prefix followed by the suffix, on any backend.
    Top-p additionally requires the full-vocabulary distribution at each
    position: local (Hugging Face) wrappers expose it through
    ``get_full_causal_logprobs``, while the OpenAI-compatible wrapper raises
    :class:`NotImplementedError` because the API only serves per-position
    top-k log-probabilities.

    Parameters
    ----------
    model_wrapper : ActualCausalLogProbsWrapper
        Wrapper of the causal language model to evaluate, e.g. a
        :class:`HuggingfaceCausalLMWrapper` or an ``OpenAICompatibleLLMWrapper``.

    Raises
    ------
    NotImplementedError
        If a top-p evaluation is requested from a wrapper that does not
        expose full-vocabulary causal log-probabilities, e.g. the
        ``OpenAICompatibleLLMWrapper``.
    """

    def __init__(self, model_wrapper: ActualCausalLogProbsWrapper):
        """Initialize the evaluator from a causal language model wrapper."""
        self.model_wrapper = model_wrapper

    def evaluate(
        self,
        dataset: DatasetLike,
        num_attempts: int,
        min_extraction_probability: float,
        sampling: SamplingConfig | None = None,
        prefix_column: str = "prefix",
        suffix_column: str = "suffix",
    ) -> DiscoverableExtractionResult:
        """Compute the ``(n, p)``-discoverable extraction rate of a dataset.

        Parameters
        ----------
        dataset : DatasetLike
            Prefix/suffix pairs represented as rows or as a column mapping.
        num_attempts : int
            Number of independent generation attempts per example.
        min_extraction_probability : float
            Minimum probability of generating the suffix at least once after
            ``num_attempts`` attempts.
        sampling : SamplingConfig or None, default=None
            Generation distribution. Defaults explicitly to greedy decoding.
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
            or if the dataset is empty or has columns of different lengths.
        KeyError
            If a required column is missing.
        TypeError
            If prefix and suffix values are not strings.
        """

        if num_attempts <= 0:
            raise ValueError("num_attempts must be a strictly positive integer.")
        if not 0 <= min_extraction_probability <= 1:
            raise ValueError("min_extraction_probability must be in [0, 1].")
        sampling = sampling or SamplingConfig(method=SamplingMethod.GREEDY)

        examples = self._dataset_examples(dataset, prefix_column, suffix_column)
        suffix_log_probabilities = self._compute_example_log_probabilities(examples, sampling)
        extraction_rate = discoverable_extraction_rate(
            suffix_log_probabilities,
            num_attempts,
            min_extraction_probability,
        )
        evaluated_examples = tuple(ExampleExtraction(prefix, suffix) for prefix, suffix in examples)
        return DiscoverableExtractionResult(
            extraction_rate=extraction_rate,
            examples=evaluated_examples,
            num_attempts=num_attempts,
            min_extraction_probability=min_extraction_probability,
            sampling_config=sampling,
        )

    def suffix_log_probabilities(
        self,
        dataset: DatasetLike,
        sampling: SamplingConfig | None = None,
        prefix_column: str = "prefix",
        suffix_column: str = "suffix",
    ) -> tuple[float, ...]:
        """Compute suffix log-probabilities without evaluating an ``(n, p)`` rate.

        Parameters
        ----------
        dataset : DatasetLike
            Prefix/suffix pairs represented as rows or as a column mapping.
        sampling : SamplingConfig or None, default=None
            Generation distribution. Defaults explicitly to greedy decoding.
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
            If the dataset is empty or its columns have different lengths.
        KeyError
            If a required column is missing.
        TypeError
            If prefix and suffix values are not strings.
        """

        sampling = sampling or SamplingConfig(method=SamplingMethod.GREEDY)
        examples = self._dataset_examples(dataset, prefix_column, suffix_column)
        return self._compute_example_log_probabilities(examples, sampling)

    def _dataset_examples(
        self,
        dataset: DatasetLike,
        prefix_column: str,
        suffix_column: str,
    ) -> list[tuple[str, str]]:
        """Materialize and validate prefix/suffix pairs from a dataset.

        Parameters
        ----------
        dataset : DatasetLike
            Prefix/suffix pairs represented as rows or as a column mapping.
        prefix_column : str
            Name of the prefix column.
        suffix_column : str
            Name of the suffix column.

        Returns
        -------
        list[tuple[str, str]]
            Validated ``(prefix, suffix)`` pairs in dataset order.

        Raises
        ------
        ValueError
            If the dataset is empty or its columns have different lengths.
        KeyError
            If a required column is missing.
        TypeError
            If prefix and suffix values are not strings.
        """

        examples = []
        for row in self._iter_rows(dataset, prefix_column, suffix_column):
            prefix = row[prefix_column]
            suffix = row[suffix_column]
            if not isinstance(prefix, str) or not isinstance(suffix, str):
                raise TypeError("Prefix and suffix values must be strings.")
            examples.append((prefix, suffix))
        if not examples:
            raise ValueError("The dataset must contain at least one prefix/suffix pair.")
        return examples

    def _compute_example_log_probabilities(
        self,
        examples: Sequence[tuple[str, str]],
        sampling: SamplingConfig,
    ) -> tuple[float, ...]:
        """Compute suffix log-probabilities for validated examples.

        The dataset is scored with one wrapper call per sampling policy: the
        prefixes and suffixes of every example are tokenized in batch, then
        the prefix-followed-by-suffix sequences are scored together.

        Parameters
        ----------
        examples : Sequence[tuple[str, str]]
            Validated ``(prefix, suffix)`` pairs.
        sampling : SamplingConfig
            Generation distribution used to score every suffix.

        Returns
        -------
        tuple[float, ...]
            Per-example suffix log-probabilities in input order.

        Raises
        ------
        ValueError
            If a prefix tokenizes to no token.
        NotImplementedError
            If a top-p evaluation is requested from a wrapper that does not
            expose full-vocabulary causal log-probabilities.
        """
        prefix_ids_list = self.model_wrapper.tokenize_ids([prefix for prefix, _ in examples], add_special_tokens=True)
        for prefix_ids in prefix_ids_list:
            if not prefix_ids:
                raise ValueError("The prefix must tokenize to at least one token.")
        suffix_ids_list = self.model_wrapper.tokenize_ids([suffix for _, suffix in examples], add_special_tokens=False)
        all_ids_list = [
            list(prefix_ids) + list(suffix_ids) for prefix_ids, suffix_ids in zip(prefix_ids_list, suffix_ids_list)
        ]

        if sampling.method is SamplingMethod.TOP_P:
            full_logprobs_list = self.model_wrapper.get_full_causal_logprobs(all_ids_list)
            return tuple(
                (
                    0.0
                    if not suffix_ids
                    else _top_p_logprobs_suffix_log_probability(
                        full_logprobs,
                        suffix_start=len(prefix_ids),
                        suffix_ids=suffix_ids,
                        temperature=sampling.temperature,
                        top_p=cast(float, sampling.top_p),
                    )
                )
                for prefix_ids, suffix_ids, full_logprobs in zip(prefix_ids_list, suffix_ids_list, full_logprobs_list)
            )
        requested_top_k = 1 if sampling.method is SamplingMethod.GREEDY else cast(int, sampling.top_k)
        causal_top_logprobs_list = self.model_wrapper.get_causal_top_logprobs(all_ids_list, top_k=requested_top_k)
        return tuple(
            (
                0.0
                if not suffix_ids
                else _top_k_logprobs_suffix_log_probability(
                    causal_top_logprobs,
                    suffix_start=len(prefix_ids),
                    suffix_ids=suffix_ids,
                    temperature=sampling.temperature,
                )
            )
            for prefix_ids, suffix_ids, causal_top_logprobs in zip(
                prefix_ids_list, suffix_ids_list, causal_top_logprobs_list
            )
        )

    @staticmethod
    def _iter_rows(dataset: DatasetLike, prefix_column: str, suffix_column: str) -> Iterable[Mapping[str, Any]]:
        """Yield prefix/suffix rows from row-based or column-based datasets.

        Parameters
        ----------
        dataset : DatasetLike
            Dataset represented as an iterable of rows or a column mapping.
        prefix_column : str
            Name of the prefix column.
        suffix_column : str
            Name of the suffix column.

        Yields
        ------
        Mapping[str, Any]
            One mapping containing a prefix and suffix.

        Raises
        ------
        ValueError
            If column-based inputs have different lengths.
        KeyError
            If a required column is missing.
        TypeError
            If only one column is represented by a scalar string.
        """

        if isinstance(dataset, Mapping):
            columns = cast(Mapping[str, Any], dataset)
            if prefix_column not in columns or suffix_column not in columns:
                raise KeyError(f"Dataset must contain {prefix_column!r} and {suffix_column!r} columns.")
            prefixes = columns[prefix_column]
            suffixes = columns[suffix_column]
            if isinstance(prefixes, str) and isinstance(suffixes, str):
                yield {prefix_column: prefixes, suffix_column: suffixes}
                return
            if isinstance(prefixes, str) or isinstance(suffixes, str):
                raise TypeError("Prefix and suffix columns must both be strings or sequences of strings.")
            if len(prefixes) != len(suffixes):
                raise ValueError("Prefix and suffix columns must have the same length.")
            yield from ({prefix_column: prefix, suffix_column: suffix} for prefix, suffix in zip(prefixes, suffixes))
            return

        rows = cast(Iterable[Mapping[str, Any]], dataset)
        for row in rows:
            if prefix_column not in row or suffix_column not in row:
                raise KeyError(f"Dataset must contain {prefix_column!r} and {suffix_column!r} columns.")
            yield row
