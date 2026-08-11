# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Hugging Face evaluation of probabilistic discoverable extraction."""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch

from paname.discoverable_extraction.metrics import extraction_probability
from paname.discoverable_extraction.sampling import (
    SamplingConfig,
    SamplingMethod,
    _beam_search_log_probability,
    suffix_log_probability,
)
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper


@dataclass(frozen=True)
class ExampleExtractionResult:
    """Discoverable extraction measurements for one prefix/suffix pair."""

    prefix: str
    suffix: str
    log_probability: float
    single_attempt_probability: float
    extraction_probability: float
    extractable: bool


@dataclass(frozen=True)
class DiscoverableExtractionResult:
    """Aggregate and per-example results of an ``(n, p)`` evaluation."""

    rate: float
    examples: tuple[ExampleExtractionResult, ...]
    n: int
    p: float
    sampling: SamplingConfig


DatasetLike = Iterable[Mapping[str, Any]] | Mapping[str, Any]


def compute_suffix_log_probability(
    model: torch.nn.Module,
    prefix_ids: Sequence[int],
    suffix_ids: Sequence[int],
    sampling: SamplingConfig,
    device: torch.device | str,
    pad_token_id: int | None = None,
) -> float:
    """Compute the probability of generating a tokenized suffix.

    Beam search is evaluated by generating its single best sequence. Other
    methods use one teacher-forced model call, followed by the corresponding
    token-level sampling transformation.

    Parameters
    ----------
    model : torch.nn.Module
        Causal language model used to score or generate the suffix.
    prefix_ids : Sequence[int]
        Tokenized prefix conditioning the generation.
    suffix_ids : Sequence[int]
        Tokenized suffix whose probability is computed.
    sampling : SamplingConfig
        Decoding or sampling method defining the generation distribution.
    device : torch.device or str
        Device on which to run the model.
    pad_token_id : int or None, default=None
        Optional padding token ID used by beam search.

    Returns
    -------
    float
        Log-probability of generating the complete suffix in one attempt.

    Raises
    ------
    ValueError
        If the tokenized prefix is empty.
    """

    if not prefix_ids:
        raise ValueError("prefix_ids must contain at least one token.")
    if not suffix_ids:
        return 0.0
    if sampling.method is SamplingMethod.BEAM_SEARCH:
        return _beam_search_log_probability(
            model=model,
            prefix_ids=prefix_ids,
            suffix_ids=suffix_ids,
            config=sampling,
            device=device,
            pad_token_id=pad_token_id,
        )

    input_ids = torch.tensor([list(prefix_ids) + list(suffix_ids)], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
    suffix_logits = logits[0, len(prefix_ids) - 1 : -1, :]
    suffix_ids_tensor = torch.tensor(suffix_ids, dtype=torch.long, device=suffix_logits.device)
    return suffix_log_probability(suffix_logits, suffix_ids_tensor, sampling)


class HuggingfaceDiscoverableExtraction:
    """Evaluate exact suffix extraction from a Hugging Face causal LM.

    Stochastic policies use one teacher-forced model call per example to obtain
    the probability of the complete suffix. Greedy and beam search are
    deterministic: their exact-suffix probability is therefore either zero or
    one. Beam search returns one suffix, and extraction means that this
    best-scoring sequence exactly matches the expected suffix.
    """

    def __init__(self, model_wrapper: HuggingfaceCausalLMWrapper):
        """Initialize the evaluator from a Hugging Face causal LM wrapper.

        Parameters
        ----------
        model_wrapper : HuggingfaceCausalLMWrapper
            Wrapper providing the model, tokenizer, and execution device.
        """

        self.model_wrapper = model_wrapper
        self.model = model_wrapper.model
        self.tokenizer = model_wrapper.tokenizer
        self.device = model_wrapper.device

    def evaluate(
        self,
        dataset: DatasetLike,
        n: int,
        p: float,
        sampling: SamplingConfig | None = None,
        prefix_column: str = "prefix",
        suffix_column: str = "suffix",
    ) -> DiscoverableExtractionResult:
        """Compute the ``(n, p)``-discoverable extraction rate of a dataset.

        Parameters
        ----------
        dataset : DatasetLike
            Prefix/suffix pairs represented as rows or as a column mapping.
        n : int
            Number of independent generation attempts per example.
        p : float
            Minimum probability of generating the suffix at least once.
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
            If ``n`` or ``p`` is invalid, or if the dataset is empty or has
            columns of different lengths.
        KeyError
            If a required column is missing.
        TypeError
            If prefix and suffix values are not strings.
        """

        if n <= 0:
            raise ValueError("n must be a strictly positive integer.")
        if not 0 <= p <= 1:
            raise ValueError("p must be in [0, 1].")
        sampling = sampling or SamplingConfig(method=SamplingMethod.GREEDY)

        examples = self._dataset_examples(dataset, prefix_column, suffix_column)
        example_results = []
        suffix_log_probabilities = self._compute_example_log_probabilities(examples, sampling)
        for (prefix, suffix), suffix_log_prob in zip(examples, suffix_log_probabilities):
            single_attempt_probability = 0.0 if suffix_log_prob == -math.inf else math.exp(suffix_log_prob)
            at_least_one_extraction_probability = extraction_probability(suffix_log_prob, n)
            example_results.append(
                ExampleExtractionResult(
                    prefix=prefix,
                    suffix=suffix,
                    log_probability=suffix_log_prob,
                    single_attempt_probability=single_attempt_probability,
                    extraction_probability=at_least_one_extraction_probability,
                    extractable=at_least_one_extraction_probability >= p,
                )
            )

        rate = sum(example_result.extractable for example_result in example_results) / len(example_results)
        return DiscoverableExtractionResult(rate=rate, examples=tuple(example_results), n=n, p=p, sampling=sampling)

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
        """

        return tuple(self._example_log_probability(prefix, suffix, sampling) for prefix, suffix in examples)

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

    def _encode(self, prefix: str, suffix: str) -> tuple[list[int], list[int]]:
        """Tokenize a prefix and suffix with boundary-appropriate special tokens.

        Parameters
        ----------
        prefix : str
            Text conditioning the generation.
        suffix : str
            Expected continuation text.

        Returns
        -------
        tuple[list[int], list[int]]
            Prefix token IDs including special tokens, and suffix token IDs
            without special tokens.

        Raises
        ------
        ValueError
            If an empty prefix produces no token and the tokenizer has no BOS
            token.
        """

        prefix_ids = cast(list[int], self.tokenizer.encode(prefix, add_special_tokens=True))
        suffix_ids = cast(list[int], self.tokenizer.encode(suffix, add_special_tokens=False))
        if not prefix_ids:
            bos_token_id = cast(int | None, self.tokenizer.bos_token_id)
            if bos_token_id is None:
                raise ValueError("An empty tokenized prefix requires a tokenizer BOS token.")
            prefix_ids = [bos_token_id]
        return prefix_ids, suffix_ids

    def _example_log_probability(self, prefix: str, suffix: str, sampling: SamplingConfig) -> float:
        """Compute the suffix log-probability for one text pair.

        Parameters
        ----------
        prefix : str
            Text conditioning the generation.
        suffix : str
            Expected continuation text.
        sampling : SamplingConfig
            Generation distribution used to score the suffix.

        Returns
        -------
        float
            Log-probability of generating the complete suffix once.
        """

        prefix_ids, suffix_ids = self._encode(prefix, suffix)
        return compute_suffix_log_probability(
            model=self.model,
            prefix_ids=prefix_ids,
            suffix_ids=suffix_ids,
            sampling=sampling,
            device=self.device,
            pad_token_id=cast(int | None, self.tokenizer.pad_token_id),
        )
