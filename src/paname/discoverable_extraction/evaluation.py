# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Probabilistic discoverable extraction for local and API-served models."""

import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import requests
import torch
from tqdm.auto import tqdm

from paname.discoverable_extraction.metrics import extraction_probability
from paname.discoverable_extraction.sampling import (
    SamplingConfig,
    SamplingMethod,
    _beam_search_log_probability,
    sampling_log_probs,
)
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper
from paname.signal_extraction.model_wrappers.online_api_lm import OpenAICompatibleLLMWrapper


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

    if suffix_logits.ndim != 2 or suffix_logits.shape[0] != suffix_ids_tensor.shape[0]:
        raise ValueError("Model logits must provide one vocabulary distribution per suffix token.")
    if torch.any(suffix_ids_tensor < 0) or torch.any(suffix_ids_tensor >= suffix_logits.shape[-1]):
        raise ValueError("suffix_ids contains an id outside the model vocabulary.")

    sampled_log_probs = sampling_log_probs(suffix_logits, sampling)
    suffix_token_log_probs = sampled_log_probs.gather(-1, suffix_ids_tensor.unsqueeze(-1)).squeeze(-1)
    return float(suffix_token_log_probs.double().sum().item())


class _DiscoverableExtractionBase(ABC):
    """Shared dataset handling and aggregation for extraction evaluators."""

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

        progress = tqdm(
            examples,
            desc=f"Computing {sampling.method.value} suffix log-probabilities",
            unit="example",
        )
        return tuple(self._example_log_probability(prefix, suffix, sampling) for prefix, suffix in progress)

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

    @abstractmethod
    def _example_log_probability(self, prefix: str, suffix: str, sampling: SamplingConfig) -> float:
        """Compute the single-attempt suffix log-probability for one example."""


class HuggingfaceDiscoverableExtraction(_DiscoverableExtractionBase):
    """Evaluate exact suffix extraction from a Hugging Face causal LM.

    Stochastic policies use one teacher-forced model call per example to obtain
    the probability of the complete suffix. Greedy and beam search are
    deterministic: their exact-suffix probability is therefore either zero or
    one. Beam search returns one suffix, and extraction means that this
    best-scoring sequence exactly matches the expected suffix.
    """

    def __init__(self, model_wrapper: HuggingfaceCausalLMWrapper):
        """Initialize the evaluator from a Hugging Face causal LM wrapper."""
        self.model_wrapper = model_wrapper
        self.model = model_wrapper.model
        self.tokenizer = model_wrapper.tokenizer
        self.device = model_wrapper.device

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


class OpenAICompatibleDiscoverableExtraction(_DiscoverableExtractionBase):
    """Evaluate suffix extraction through an OpenAI-compatible Completions API.

    The server must implement the legacy Completions prompt-scoring behavior
    used by vLLM: token-ID prompts, ``echo=True``, ``max_tokens=0``, and prompt
    ``top_logprobs``. It must also expose vLLM-compatible ``/tokenize`` and
    ``/detokenize`` endpoints. Greedy and top-k policies are supported; top-p
    and beam search require information that this API contract does not expose.
    """

    def __init__(self, model_wrapper: OpenAICompatibleLLMWrapper):
        """Initialize the evaluator from an API-backed language-model wrapper."""
        self.model_wrapper = model_wrapper
        self._req_session = requests.Session()

    def tokenize(self, prompt: str, add_special_tokens: bool = True) -> list[int]:
        """Tokenize text through the vLLM-compatible tokenizer endpoint."""
        payload = {
            "model": self.model_wrapper.model,
            "prompt": prompt,
            "add_special_tokens": add_special_tokens,
        }
        try:
            response = self._req_session.post(
                f"{self.model_wrapper.base_url}/tokenize",
                json=payload,
                timeout=5,
            )
            response.raise_for_status()
            tokens = response.json()["tokens"]
        except (requests.RequestException, KeyError, TypeError, ValueError) as error:
            raise ConnectionError("Issue tokenizing text with the model API.") from error
        return cast(list[int], tokens)

    def detokenize(self, tokens: list[int]) -> str:
        """Detokenize token IDs through the vLLM-compatible endpoint."""
        payload = {"model": self.model_wrapper.model, "tokens": tokens}
        try:
            response = self._req_session.post(
                f"{self.model_wrapper.base_url}/detokenize",
                json=payload,
                timeout=5,
            )
            response.raise_for_status()
            prompt = response.json()["prompt"]
        except (requests.RequestException, KeyError, TypeError, ValueError) as error:
            raise ConnectionError("Issue detokenizing tokens with the model API.") from error
        if not isinstance(prompt, str):
            raise ConnectionError("The model API returned an invalid detokenization response.")
        return prompt

    @staticmethod
    def _logsumexp(values: Sequence[float]) -> float:
        """Compute a stable log-sum-exp over a non-empty sequence."""
        maximum = max(values)
        return maximum + math.log(sum(math.exp(value - maximum) for value in values))

    def _tokenize_example(self, prefix: str, suffix: str) -> tuple[list[int], list[int]]:
        """Tokenize prefix and suffix separately using the served tokenizer."""
        prefix_ids = self.tokenize(prefix, add_special_tokens=True)
        suffix_ids = self.tokenize(suffix, add_special_tokens=False)
        if not prefix_ids:
            raise ValueError("The API tokenizer returned an empty prefix; provide a non-empty tokenized prefix.")
        return prefix_ids, suffix_ids

    def _prompt_logprobs(self, token_ids: list[int], requested_top_logprobs: int) -> Any:
        """Score a token-ID prompt and return its echoed log-probability payload."""
        response = self.model_wrapper.client.completions.create(
            model=self.model_wrapper.model,
            prompt=token_ids,
            logprobs=requested_top_logprobs,
            max_tokens=0,
            echo=True,
        )
        if len(response.choices) != 1 or response.choices[0].logprobs is None:
            raise ValueError("The API must return exactly one completion choice with prompt log-probabilities.")
        return response.choices[0].logprobs

    def _example_log_probability(self, prefix: str, suffix: str, sampling: SamplingConfig) -> float:
        """Compute one suffix probability from echoed API prompt log-probabilities."""
        if sampling.method not in {SamplingMethod.GREEDY, SamplingMethod.TOP_K}:
            raise NotImplementedError(
                "OpenAI-compatible discoverable extraction supports only greedy and top-k sampling."
            )

        prefix_ids, suffix_ids = self._tokenize_example(prefix, suffix)
        if not suffix_ids:
            return 0.0

        requested_top_logprobs = 1 if sampling.method is SamplingMethod.GREEDY else cast(int, sampling.top_k)
        prompt_logprobs = self._prompt_logprobs(prefix_ids + suffix_ids, requested_top_logprobs)
        tokens = prompt_logprobs.tokens
        token_logprobs = prompt_logprobs.token_logprobs
        top_logprobs = prompt_logprobs.top_logprobs
        if tokens is None or token_logprobs is None or top_logprobs is None:
            raise ValueError("The API response must include tokens, token_logprobs, and top_logprobs.")
        if (
            len(tokens) != len(prefix_ids) + len(suffix_ids)
            or len(token_logprobs) != len(tokens)
            or len(top_logprobs) != len(tokens)
        ):
            raise ValueError("The API returned a number of prompt log-probabilities inconsistent with tokenization.")

        suffix_tokens = tokens[len(prefix_ids) :]
        suffix_token_logprobs = token_logprobs[len(prefix_ids) :]
        suffix_top_logprobs = top_logprobs[len(prefix_ids) :]
        sequence_log_probability = 0.0
        for token, token_logprob, token_top_logprobs in zip(
            suffix_tokens,
            suffix_token_logprobs,
            suffix_top_logprobs,
        ):
            if token_logprob is None or not token_top_logprobs:
                raise ValueError("The API omitted a suffix token log-probability or its top_logprobs candidates.")
            if len(token_top_logprobs) < requested_top_logprobs:
                raise ValueError("The API returned fewer top_logprobs candidates than requested.")

            ranked_logprobs = sorted(token_top_logprobs.values(), reverse=True)[:requested_top_logprobs]
            if sampling.method is SamplingMethod.GREEDY:
                if token not in token_top_logprobs:
                    return -math.inf
                continue

            top_k_threshold = ranked_logprobs[-1]
            if token_logprob < top_k_threshold - 1e-7:
                return -math.inf

            scaled_logprobs = [logprob / sampling.temperature for logprob in ranked_logprobs]
            sequence_log_probability += token_logprob / sampling.temperature - self._logsumexp(scaled_logprobs)

        return sequence_log_probability
