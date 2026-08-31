# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Probabilistic discoverable extraction for local and API-served models."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, cast

import numpy as np

from paname.discoverable_extraction.metrics import discoverable_extraction_rate
from paname.signal_extraction.model_wrappers.base import ActualCausalLogProbsWrapper


class SamplingMethod(str, Enum):
    """Supported decoding and sampling methods."""

    GREEDY = "greedy"
    TOP_K = "top_k"
    TOP_P = "top_p"


@dataclass(frozen=True)
class SamplingConfig:
    """Configuration of the generation distribution."""

    method: SamplingMethod = SamplingMethod.GREEDY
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
    """Token-ID prefix/suffix pair included in a discoverable extraction evaluation."""

    prefix: Sequence[int]
    suffix: Sequence[int]


@dataclass(frozen=True)
class DiscoverableExtractionResult:
    """Aggregate and per-example results of an ``(n, p)`` evaluation."""

    extraction_rate: float
    examples: tuple[ExampleExtraction, ...]
    num_attempts: int
    min_extraction_probability: float
    sampling_config: SamplingConfig


DatasetLike = Iterable[Mapping[str, Any]] | Mapping[str, Any]


def _is_token_ids(value: Any) -> bool:
    """Return whether the value is a sequence of token IDs, rather than a string."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        return False
    return all(isinstance(token, int) and not isinstance(token, bool) for token in value)


class DiscoverableExtraction:
    """Evaluate exact suffix extraction from a local or API-served causal LM.

    One evaluator for both backend families: the wrapper is typed on the
    :class:`ActualCausalLogProbsWrapper` protocol, implemented by both the
    Hugging Face and the OpenAI-compatible wrappers, and the evaluation only
    ever calls protocol methods.

    Every example is scored with a single call to the wrapper's
    ``get_causal_logprobs`` under the sampling policy: the prefix followed
    by the suffix is scored as one sequence, and the suffix
    log-probability is the sum of the token log-probabilities of the suffix
    positions. Greedy decoding is the degenerate top-1 distribution. Top-p
    requires the backend to score the full-vocabulary distribution at each
    position: the Hugging Face wrapper supports it, while the
    OpenAI-compatible wrapper raises :class:`NotImplementedError` because
    the API only serves per-position top-k log-probabilities.

    Parameters
    ----------
    model_wrapper : ActualCausalLogProbsWrapper
        Wrapper of the causal language model to evaluate, e.g. a
        :class:`HuggingfaceCausalLMWrapper` or an ``OpenAICompatibleLLMWrapper``.

    Raises
    ------
    NotImplementedError
        If a sampling policy is not supported by the backend, e.g. top-p on
        the ``OpenAICompatibleLLMWrapper``.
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
            Token-ID prefix/suffix pairs represented as rows or as a column mapping.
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
            If prefix and suffix values are not sequences of token IDs.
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
            Token-ID prefix/suffix pairs represented as rows or as a column mapping.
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
            If prefix and suffix values are not sequences of token IDs.
        """

        sampling = sampling or SamplingConfig(method=SamplingMethod.GREEDY)
        examples = self._dataset_examples(dataset, prefix_column, suffix_column)
        return self._compute_example_log_probabilities(examples, sampling)

    def _dataset_examples(
        self,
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
        for row in self._iter_rows(dataset, prefix_column, suffix_column):
            prefix = row[prefix_column]
            suffix = row[suffix_column]
            if not _is_token_ids(prefix) or not _is_token_ids(suffix):
                raise TypeError("Prefix and suffix values must be sequences of token IDs.")
            if not prefix:
                raise ValueError("The prefix must contain at least one token ID.")
            examples.append((prefix, suffix))
        if not examples:
            raise ValueError("The dataset must contain at least one prefix/suffix pair.")
        return examples

    def _compute_example_log_probabilities(
        self,
        examples: Sequence[tuple[Sequence[int], Sequence[int]]],
        sampling: SamplingConfig,
    ) -> tuple[float, ...]:
        """Compute suffix log-probabilities for validated examples.

        The dataset is scored with a single wrapper call: the prefix
        followed by the suffix of every example is scored together under
        the sampling policy, and the suffix log-probability is the sum of
        the token log-probabilities of the suffix positions, which are the
        last ``len(suffix)`` positions of the returned signal.

        Parameters
        ----------
        examples : Sequence[tuple[Sequence[int], Sequence[int]]]
            Validated token-ID ``(prefix, suffix)`` pairs.
        sampling : SamplingConfig
            Generation distribution used to score every suffix.

        Returns
        -------
        tuple[float, ...]
            Per-example suffix log-probabilities in input order.

        Raises
        ------
        ValueError
            If a wrapper returns a number of positions inconsistent with
            the token IDs.
        NotImplementedError
            If the sampling policy is not supported by the backend, e.g.
            top-p on the OpenAI-compatible wrapper.
        """
        prefix_ids_list = [list(prefix_ids) for prefix_ids, _ in examples]
        suffix_ids_list = [list(suffix_ids) for _, suffix_ids in examples]
        all_ids_list = [
            list(prefix_ids) + list(suffix_ids) for prefix_ids, suffix_ids in zip(prefix_ids_list, suffix_ids_list)
        ]

        if sampling.method is SamplingMethod.GREEDY:
            top_k: int | None = 1
            top_p: float | None = None
        elif sampling.method is SamplingMethod.TOP_K:
            top_k, top_p = cast(int, sampling.top_k), None
        else:
            top_k, top_p = None, cast(float, sampling.top_p)

        causal_logprobs_list = self.model_wrapper.get_causal_logprobs(
            {"text": all_ids_list},
            temperature=sampling.temperature,
            top_k=top_k,
            top_p=top_p,
        )

        suffix_log_probabilities = []
        for prefix_ids, suffix_ids, causal_logprobs in zip(prefix_ids_list, suffix_ids_list, causal_logprobs_list):
            if len(causal_logprobs) != len(prefix_ids) + len(suffix_ids) - 1:
                raise ValueError("The wrapper returned a number of positions inconsistent with the token IDs.")
            if not suffix_ids:
                suffix_log_probabilities.append(0.0)
            else:
                suffix_log_probabilities.append(float(np.sum(causal_logprobs[-len(suffix_ids) :], dtype=np.float64)))
        return tuple(suffix_log_probabilities)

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
            if _is_token_ids(prefixes) and _is_token_ids(suffixes):
                yield {prefix_column: prefixes, suffix_column: suffixes}
                return
            if _is_token_ids(prefixes) or _is_token_ids(suffixes):
                raise TypeError(
                    "Prefix and suffix columns must both be token ID sequences or sequences of token ID sequences."
                )
            if len(prefixes) != len(suffixes):
                raise ValueError("Prefix and suffix columns must have the same length.")
            yield from ({prefix_column: prefix, suffix_column: suffix} for prefix, suffix in zip(prefixes, suffixes))
            return

        rows = cast(Iterable[Mapping[str, Any]], dataset)
        for row in rows:
            if prefix_column not in row or suffix_column not in row:
                raise KeyError(f"Dataset must contain {prefix_column!r} and {suffix_column!r} columns.")
            yield row
