# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Probabilistic discoverable extraction for local and API-served models."""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import torch
from tqdm.auto import tqdm

from paname.discoverable_extraction.metrics import discoverable_extraction_rate
from paname.discoverable_extraction.sampling import (
    SamplingConfig,
    SamplingMethod,
    _beam_search_log_probability,
    sampling_log_probs,
)
from paname.signal_extraction.model_wrappers.base import CausalTopLogProbsWrapper
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper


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


def _torch_suffix_log_probability(
    model: torch.nn.Module,
    prefix_ids: Sequence[int],
    suffix_ids: Sequence[int],
    sampling: SamplingConfig,
    device: torch.device | str,
    pad_token_id: int | None = None,
) -> float:
    """Compute a tokenized suffix log-probability with a PyTorch causal language model.

    Stochastic policies use one teacher-forced model call per example to
    obtain the probability of the complete suffix over the full vocabulary.
    Beam search is sequence-level and is delegated to the model ``generate``
    method.

    Parameters
    ----------
    model : torch.nn.Module
        Causal language model producing one vocabulary distribution per token.
    prefix_ids : Sequence[int]
        Token IDs conditioning the generation.
    suffix_ids : Sequence[int]
        Token IDs of the expected continuation.
    sampling : SamplingConfig
        Generation distribution used to score the suffix.
    device : torch.device or str
        Device on which to create the input tensors.
    pad_token_id : int or None, default=None
        Optional padding token ID forwarded to ``generate`` for beam search.

    Returns
    -------
    float
        Log-probability of generating the complete suffix once.

    Raises
    ------
    ValueError
        If the prefix is empty, or if the model logits or suffix tokens are
        inconsistent with the model vocabulary.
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

    if suffix_logits.ndim != 2 or suffix_logits.shape[0] != suffix_ids_tensor.shape[0]:
        raise ValueError("Model logits must provide one vocabulary distribution per suffix token.")
    if torch.any(suffix_ids_tensor < 0) or torch.any(suffix_ids_tensor >= suffix_logits.shape[-1]):
        raise ValueError("suffix_ids contains an id outside the model vocabulary.")

    sampled_log_probs = sampling_log_probs(suffix_logits, sampling)
    suffix_token_log_probs = sampled_log_probs.gather(-1, suffix_ids_tensor.unsqueeze(-1)).squeeze(-1)
    return float(suffix_token_log_probs.double().sum().item())


def _top_logprobs_suffix_log_probability(
    causal_top_logprobs: Sequence[tuple[float | None, dict[str, float]]],
    suffix_start: int,
    suffix_ids: Sequence[int],
    sampling: SamplingConfig,
) -> float:
    """Compute a suffix log-probability from per-position top-k log probabilities.

    Greedy decoding is the degenerate distribution on the most likely token.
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
    sampling : SamplingConfig
        Generation distribution used to score the suffix (greedy or top-k).

    Returns
    -------
    float
        Log-probability of generating the complete suffix once.

    Raises
    ------
    ValueError
        If the sampling method has no token-level distribution from top-k
        candidates, or if the positions are inconsistent with the suffix.
    """
    if sampling.method not in (SamplingMethod.GREEDY, SamplingMethod.TOP_K):
        raise ValueError("Only greedy and top-k sampling can be scored from top-k log probabilities.")
    if len(causal_top_logprobs) != suffix_start + len(suffix_ids):
        raise ValueError("The wrapper returned a number of positions inconsistent with tokenization.")
    sequence_log_probability = 0.0
    for token_logprob, top_logprobs in causal_top_logprobs[suffix_start:]:
        ranked_logprobs = list(top_logprobs.values())
        if not ranked_logprobs or token_logprob is None or token_logprob < ranked_logprobs[-1] - 1e-7:
            return -math.inf
        scaled_logprobs = [logprob / sampling.temperature for logprob in ranked_logprobs]
        sequence_log_probability += token_logprob / sampling.temperature - _logsumexp(scaled_logprobs)
    return sequence_log_probability


class DiscoverableExtraction:
    """Evaluate exact suffix extraction from a local or API-served causal LM.

    One evaluator for both backend families: the wrapper is typed on the
    :class:`CausalTopLogProbsWrapper` protocol, implemented by both the
    Hugging Face and the OpenAI-compatible wrappers, so the evaluation is
    backend-agnostic.

    Greedy and top-k suffix probabilities are computed exactly from the
    per-position top-k candidates of the prefix followed by the suffix.
    Greedy and beam search are deterministic: their exact-suffix probability
    is therefore either zero or one. Beam search returns one suffix, and
    extraction means that this best-scoring sequence exactly matches the
    expected suffix.

    Top-p and beam search additionally require the full vocabulary
    distribution or sequence generation, which only a local Hugging Face
    model exposes: these sampling methods are consequently only supported for
    :class:`HuggingfaceCausalLMWrapper` wrappers.

    Parameters
    ----------
    model_wrapper : CausalTopLogProbsWrapper
        Wrapper of the causal language model to evaluate, e.g. a
        :class:`HuggingfaceCausalLMWrapper` or an ``OpenAICompatibleLLMWrapper``.

    Raises
    ------
    NotImplementedError
        If a top-p or beam-search evaluation is requested from a wrapper that
        is not a :class:`HuggingfaceCausalLMWrapper`.
    """

    def __init__(self, model_wrapper: CausalTopLogProbsWrapper):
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

        progress = tqdm(
            examples,
            desc=f"Computing {sampling.method.value} suffix log-probabilities",
            unit="example",
        )
        return tuple(self._example_log_probability(prefix, suffix, sampling) for prefix, suffix in progress)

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

        Raises
        ------
        ValueError
            If the prefix tokenizes to no token.
        NotImplementedError
            If a top-p or beam-search evaluation is requested from a wrapper
            that is not a :class:`HuggingfaceCausalLMWrapper`.
        """
        prefix_ids = self.model_wrapper.tokenize_ids(prefix, add_special_tokens=True)
        if not prefix_ids:
            raise ValueError("The prefix must tokenize to at least one token.")
        suffix_ids = self.model_wrapper.tokenize_ids(suffix, add_special_tokens=False)
        if not suffix_ids:
            return 0.0
        if sampling.method in (SamplingMethod.TOP_P, SamplingMethod.BEAM_SEARCH):
            if not isinstance(self.model_wrapper, HuggingfaceCausalLMWrapper):
                raise NotImplementedError(
                    "OpenAI-compatible discoverable extraction supports only greedy and top-k sampling."
                )
            return _torch_suffix_log_probability(
                model=self.model_wrapper.model,
                prefix_ids=prefix_ids,
                suffix_ids=suffix_ids,
                sampling=sampling,
                device=self.model_wrapper.device,
                pad_token_id=cast(int | None, self.model_wrapper.tokenizer.pad_token_id),
            )
        requested_top_k = 1 if sampling.method is SamplingMethod.GREEDY else cast(int, sampling.top_k)
        causal_top_logprobs = self.model_wrapper.get_causal_top_logprobs(
            list(prefix_ids) + list(suffix_ids), top_k=requested_top_k
        )
        return _top_logprobs_suffix_log_probability(
            causal_top_logprobs, suffix_start=len(prefix_ids), suffix_ids=suffix_ids, sampling=sampling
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
