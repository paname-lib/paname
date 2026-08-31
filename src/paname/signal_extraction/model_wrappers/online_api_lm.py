# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal Extraction for LLM exposed over OpenAI-compatible API."""

import logging
import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, cast

import numpy as np
import requests
from openai import OpenAI

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    LossModelWrapper,
)
from paname.typing import ArraySignalBatch, RaggedArraySignalBatch, ScalarSignalBatch, TextBatch


logger = logging.getLogger(name="paname")


def _logsumexp(values: Sequence[float]) -> float:
    """Compute a numerically stable log-sum-exp over a non-empty sequence."""
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


class OpenAICompatibleLLMWrapper(
    LossModelWrapper[TextBatch],
    ActualCausalLogProbsWrapper[TextBatch],
):
    """
    OpenAI-compatible interface for LLM APIs, tested with vLLM and designed to work with any API fully compliant
    with the OpenAI specification.

    Best if implement also a tokenize API like vllm's (if no fallback to heuristic based approach for token count):
        <https://docs.vllm.ai/en/latest/serving/openai_compatible_server/#tokenizer-api<
    **Not compatible with llama.cpp OpenAI API** due to uncompliance with OpenAI's specs for logprobs
        see <https://github.com/ggml-org/llama.cpp/blob/master/tools/server/server-common.cpp>, line 1121

    Parameters
    ----------

    model : str
        Name of the model served on the API.
    url : str
        Base URL of the API.
    backend : Literal["vllm", "other"]
        Backend type for the API.
        - If "vllm", assumes full OpenAI compatibility.
        - If "other", the API must support:
            - Full logprobs output.
            - The `echo` parameter to process prompts.
            - `max_tokens=0` (only prompt processing).
            - (Optional) A tokenizer endpoint.
    port : int, optional
        Port of the API server (useful for localhost).
    api_key : str, optional
        API key for authentication.
    model_max_length : int, optional
        Maximum number of tokens the model can process.
        If None, no length check is performed, which may cause errors for long inputs.
    handling_long_prompts: Literal["truncation_w_tokenizer", "truncation_w_heuristic", "no_handling"]
        How to handle prompts that are longer than the context window either :
            - trunction with the model tokenizer, default and fallback to heuristic if no tokenizer available
            - trunction with heuristic, splits the prompts based on an approximate of char per token (pseudo_token_size)
            - no_handling that may lead to error if model hasn't a long context window
    pseudo_token_size: int
        Heuristic for the number of char per token if necesary (useles if tokenize API),
        3 by default if not tokenize API
    """

    def __init__(
        self,
        model: str,
        backend: Literal["vllm", "other"] | str,
        url: str,
        port: int | None = None,
        api_key: str | None = None,
        model_max_length: int | None = None,
        handling_long_prompts: Literal[
            "truncation_w_tokenizer", "truncation_w_heuristic", "no_handling"
        ] = "truncation_w_tokenizer",
        pseudo_token_size: int | None = 3,
    ):

        self.model = model
        self.model_max_length = model_max_length
        self.backend = backend

        if handling_long_prompts in ["truncation_w_tokenizer", "truncation_w_heuristic", "no_handling"]:
            self.handling_long_prompts = handling_long_prompts
        else:
            raise ValueError(
                "Handling long prompts can only be `truncation_w_tokenizer`, `truncation_w_heuristic` or `no_handling`"
            )

        # port handling
        if port is not None:
            if ":" in url.split("/")[-1]:
                logger.warning("URL '%s' already contains a port. Ignoring port argument.", url)
                self.base_url = url
            else:
                self.base_url = f"{url}:{port}"
        else:
            self.base_url = url

        self.client = OpenAI(base_url=f"{self.base_url}/v1", api_key=api_key or "")

        # Initialize a persistent session for custom API routes
        self._req_session = requests.Session()

        # check if model available
        try:
            models = self.client.models.list()
        except Exception as e:
            raise ConnectionError(f"Connection failed: {e}") from e
        else:
            if not hasattr(models, "data") or not models.data:
                raise ValueError("API returned no models or invalid response structure.")
            model_ids = [m.id for m in models.data]
            if self.model not in model_ids:
                raise ValueError(f"Model '{self.model}' not available on API")

        # backend check
        if self.backend == "llama.cpp":
            logger.error(
                (
                    "llama.cpp doesn't implement full compatibility with OpenAI specs regarding logprobs and echo "
                    "using it should lead to errors, try to use vllm backend (CPU version exists if no CUDA device)"
                )
            )
        elif self.backend != "vllm":
            logger.warning(
                (
                    "The given backend '%s' hasn't been tested, "
                    "check if logprobs and `echo` param is implemented according to the spec"
                ),
                self.backend,
            )

        if not model_max_length:
            logger.warning(
                (
                    "No token max len given, can lead to errors if tokens in prompts over model max len. "
                    "Important for older models with short context length. Check API or model config to know. "
                    "Falling back to no handling of long prompts."
                )
            )
            self.handling_long_prompts = "no_handling"

        if self.handling_long_prompts == "truncation_w_tokenizer":
            # check if tokenize API, wich is not standard in the openAI spec
            try:
                r = requests.post(f"{self.base_url}/tokenize", json={"model": self.model, "prompt": "test"}, timeout=2)
            except requests.exceptions.RequestException:
                self.handling_long_prompts = "truncation_w_heuristic"
                logger.warning(
                    "No tokenize API available so fallback to heuristic based appraoch to count input tokens"
                )
            else:
                if r.status_code == 200:
                    self.handling_long_prompts = "truncation_w_tokenizer"
                else:
                    self.handling_long_prompts = "truncation_w_heuristic"
                    logger.warning(
                        "Tokenize API not in w expected format so fallback to heuristic based appraoch to count tokens"
                    )

        if self.handling_long_prompts == "truncation_w_heuristic":
            self.pseudo_token_size = pseudo_token_size if pseudo_token_size is not None else 3

    def _tokenize_w_api(self, prompt: str, add_special_tokens: bool = True) -> list[int]:
        """Tokenize a given text with API (vllm tokenize API)

        Parameters
        ----------
        prompt : str
            prompt to tokenize
        add_special_tokens : bool, optional
            whether to include the tokenizer special tokens in the returned token ids

        Returns
        -------
        list[int]
            list of token id

        Raises
        ------
        ConnectionError
            if failure to connect
        """
        payload = {"model": self.model, "prompt": prompt, "add_special_tokens": add_special_tokens}
        try:
            # Use the persistent session
            response = self._req_session.post(f"{self.base_url}/tokenize", json=payload, timeout=5)
        except Exception as e:
            raise ConnectionError("Issue collecting the token count") from e
        else:
            return response.json()["tokens"]

    @staticmethod
    def _pseudo_tokenize(prompt: str, pseudo_token_size: int) -> list[str]:
        """
        Tokenize a prompt, returning the splitted string based on a char/token heuristic

        Parameters
        ----------
        prompt : str
            list of prompts
        pseudo_token_size : int, optional
            heuristic for number of char per token

        Returns
        -------
        list[str]
            list of the differents pseudo-tokens
        """
        if (not isinstance(pseudo_token_size, int)) or (pseudo_token_size < 0):
            raise ValueError("heuristic for token count should be a positive non integer")
        return [prompt[i : i + pseudo_token_size] for i in range(0, len(prompt), pseudo_token_size)]

    def _detokenize_w_api(self, tokens_list: list[int]) -> str:
        """Detokenize a given text with API (vllm tokenize API)

        Parameters
        ----------
        tokens_list : list[int]
            List of token IDs to detokenize.

        Returns
        -------
        str
            prompt to tokenize

        Raises
        ------
        ConnectionError
            if failure to connect
        """
        payload = {"model": self.model, "tokens": tokens_list}
        try:
            # Use the persistent session
            response = self._req_session.post(f"{self.base_url}/detokenize", json=payload, timeout=5)
        except Exception as e:
            raise ConnectionError("Issue collecting the token count") from e
        else:
            return response.json()["prompt"]

    def _preprocess_batch(self, batch: TextBatch) -> list[str]:
        """Turn TextBatch into an ingestible list of str to send to API.
        For too long text (given the max model length), apply a specific solution to handle (only truncation for now)

        Parameters
        ----------

        batch : TextBatch
            A batch containing a `text` column.

        Returns
        -------

        prompts : list[str]
            data as list of string
        """
        batch_list = [str(e) if str(e) != "" else " " for e in batch["text"]]

        if self.handling_long_prompts == "truncation_w_tokenizer":
            assert self.model_max_length is not None, "model_max_length is None not possible normally"

            # Fire all tokenization API requests concurrently
            with ThreadPoolExecutor(max_workers=min(32, len(batch_list))) as executor:
                tokenized_prompts = list(executor.map(self._tokenize_w_api, batch_list))

            if all(len(p) < self.model_max_length for p in tokenized_prompts):
                return batch_list
            else:
                tokens_to_take = self.model_max_length - 1

                # Only call detokenize on the specific prompts that are too long
                def truncate_and_detokenize(original_text: str, tokens: list[int]) -> str:
                    if len(tokens) < self.model_max_length:  # type: ignore
                        return original_text
                    return self._detokenize_w_api(tokens[:tokens_to_take])

                # Parallelize the detokenization only where needed
                with ThreadPoolExecutor(max_workers=min(32, len(batch_list))) as executor:
                    return list(executor.map(truncate_and_detokenize, batch_list, tokenized_prompts))

        elif self.handling_long_prompts == "truncation_w_heuristic":
            assert self.model_max_length is not None, "model_max_length is None not possible normally"
            pseudo_tokenized_prompts = [self._pseudo_tokenize(p, self.pseudo_token_size) for p in batch_list]

            if all(len(tokenized_p) < self.model_max_length for tokenized_p in pseudo_tokenized_prompts):
                return batch_list
            else:
                total_size_safety_margin_ratio = 0.05
                nb_pseudo_tokens_to_take = int(self.model_max_length * (1 - total_size_safety_margin_ratio))
                return ["".join(p[:nb_pseudo_tokens_to_take]) for p in pseudo_tokenized_prompts]

        else:
            return batch_list

    def _query_token_logprobs_and_top_logprobs(
        self, prompts: list[str] | list[list[int]], top_k: int = 1
    ) -> list[tuple[list[float | None], list[dict[str, float]]]]:
        """Get the echoed prompt log-probabilities of the input tokens

        The ``top_logprobs`` candidates of each token position are sorted by
        decreasing log-probability.

        Parameters
        ----------
        prompts : list[str] | list[list[int]]
            prompts to score, either as texts or as lists of token ids
        top_k : int, optional
            number of highest-probability candidate tokens to return for each
            token position (the top-k count of the OpenAI ``logprobs`` parameter)

        Returns
        -------
        list[tuple[list[float], list[dict[str, float]]]]
            One ``(token_logprobs, top_logprobs)`` tuple per prompt, where:

            - ``token_logprobs``: log-probability assigned by the model to each
              echoed input token at its position in the prompt. It has the same
              length as the prompt, and its first entry is ``None`` because the
              first token is not conditioned on any previous token.
            - ``top_logprobs``: for every token position, a mapping of up to
              ``top_k`` candidate token strings to their log-probabilities,
              sorted by decreasing log-probability: iterating over the mapping
              (or over its ``values()``) yields the candidates from the most
              likely to the least likely one. It has the same length as
              ``token_logprobs``, and its first entry is an empty mapping
              because the first token is not conditioned on any previous token.
        """
        response = self.client.completions.create(
            model=self.model,
            prompt=prompts,
            logprobs=top_k,
            max_tokens=0,
            echo=True,
        )

        result: list[tuple[list[float | None], list[dict[str, float]]]] = []
        for i, r in enumerate(response.choices):
            logp = r.logprobs
            assert logp is not None, f"logprob output is None for prompt: '{prompts[i]}'"
            assert logp.token_logprobs is not None, f"logprob output is None for prompt: '{prompts[i]}'"
            assert logp.top_logprobs is not None, f"logprob output is None for prompt: '{prompts[i]}'"
            sorted_top_logprobs = [
                (
                    dict(sorted(candidates.items(), key=lambda item: item[1], reverse=True)[:top_k])
                    if candidates is not None
                    else {}
                )
                for candidates in logp.top_logprobs
            ]
            result.append((cast(list[float | None], logp.token_logprobs), sorted_top_logprobs))
        return result

    def get_loss(self, batch: TextBatch) -> ScalarSignalBatch:
        """
        Compute the loss

        Parameters
        ----------
        batch : TextBatch
            A batch containing a `text` column.

        Returns
        -------
        np.ndarray
            A 1D NumPy array of shape (batch_size, 1) with losses.
        """
        logprobs_inputs = self._query_token_logprobs_and_top_logprobs(self._preprocess_batch(batch))
        return np.array([-np.nanmean(cast(list[float], token_logprobs[1:])) for token_logprobs, _ in logprobs_inputs])

    def get_causal_logprobs(
        self,
        batch: TextBatch,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> RaggedArraySignalBatch:
        """
        Compute the causal logprobs for each element in the batch

        With the default parameters this is the plain greedy signal: the raw
        log-probability of each echoed token. When a sampling policy is
        requested, each per-position distribution is re-scored over the
        candidate tokens echoed by the API, tempered by ``temperature`` and
        renormalized over them. The renormalization is over the requested
        candidate set, which approximates the full-vocabulary distribution
        when ``top_k`` is small.

        Parameters
        ----------
        batch : TextBatch
            A batch containing a `text` column of strings or of token ID
            sequences.
        temperature : float, default=1.0
            Strictly positive temperature applied to the per-position
            distribution.
        top_k : int or None, default=None
            If set, re-score each per-position distribution over the ``top_k``
            candidate tokens echoed by the API. Mutually exclusive with
            ``top_p``.
        top_p : float or None, default=None
            Unsupported by this backend: only per-position top-k
            log-probabilities are available.

        Returns
        -------
        np.ndarray
            A list of 1D NumPy arrays of length equal to the token number in the givent str

        Raises
        ------
        ValueError
            If ``top_k`` and ``top_p`` are both set, or if ``temperature`` is
            not strictly positive.
        NotImplementedError
            If ``top_p`` is set.
        """
        if top_k is not None and top_p is not None:
            raise ValueError("top_k and top_p are mutually exclusive.")
        if temperature <= 0:
            raise ValueError("temperature must be strictly positive.")
        if top_p is not None:
            raise NotImplementedError(
                "Top-p sampling is not supported by the OpenAI-compatible API backend: "
                "only per-position top-k log-probabilities are available."
            )
        texts = batch["text"]
        if isinstance(texts, (list, tuple)) and texts and not isinstance(texts[0], (str, bytes)):
            # Pre-tokenized cohort: echo the token IDs as-is.
            prompts: list[str] | list[list[int]] = [list(token_ids) for token_ids in texts]
        else:
            prompts = self._preprocess_batch(batch)
        logprobs_inputs = self._query_token_logprobs_and_top_logprobs(prompts, top_k=top_k or 1)
        if temperature == 1.0 and top_k is None:
            return [
                np.array(cast(list[float], token_logprobs[1:]), dtype=float) for token_logprobs, _ in logprobs_inputs
            ]

        results = []
        for token_logprobs, top_logprobs_list in logprobs_inputs:
            per_position_logprobs = []
            for actual_logprob, candidates in zip(token_logprobs[1:], top_logprobs_list[1:]):
                ranked_logprobs = list(candidates.values())
                if actual_logprob is None or not ranked_logprobs or actual_logprob < min(ranked_logprobs) - 1e-7:
                    per_position_logprobs.append(float("-inf"))
                    continue
                scaled_logprobs = [candidate / temperature for candidate in ranked_logprobs]
                per_position_logprobs.append(actual_logprob / temperature - _logsumexp(scaled_logprobs))
            results.append(np.array(per_position_logprobs, dtype=float))
        return results

    def tokenize_ids(self, texts: Sequence[str], add_special_tokens: bool = True) -> list[list[int]]:
        """
        Tokenize a batch of texts with the API tokenizer (vLLM ``/tokenize`` endpoint).

        Parameters
        ----------
        texts : Sequence[str]
            Texts to tokenize.
        add_special_tokens : bool, default=True
            Whether to include the tokenizer special tokens.

        Returns
        -------
        list[list[int]]
            Token IDs of each text.

        Raises
        ------
        ConnectionError
            if failure to connect
        """
        return [self._tokenize_w_api(text, add_special_tokens=add_special_tokens) for text in texts]

    def detokenize_ids(self, token_ids: Sequence[int]) -> str:
        """
        Convert token IDs back to text with the API tokenizer (vLLM ``/detokenize`` endpoint).

        Parameters
        ----------
        token_ids : Sequence[int]
            Token IDs to convert back to text.

        Returns
        -------
        str
            Text corresponding to the token IDs.

        Raises
        ------
        ConnectionError
            if failure to connect
        """
        return self._detokenize_w_api(list(token_ids))

    def get_causal_top_logprobs(
        self, token_ids: Sequence[Sequence[int]], top_k: int = 1
    ) -> list[list[tuple[float | None, dict[str, float]]]]:
        """
        Compute the log probability of each token given its previous context, along with the top-k candidate
        tokens at each position, from the echoed prompt log-probabilities of the Completions API.

        Parameters
        ----------
        token_ids : Sequence[Sequence[int]]
            Token ID sequences to score.
        top_k : int, default=1
            Number of highest-log-probability candidate tokens returned at each position.

        Returns
        -------
        list[list[tuple[float | None, dict[str, float]]]]
            One per-sequence result per input sequence, in the
            :class:`ActualCausalLogProbsWrapper` format.
        """
        results = self._query_token_logprobs_and_top_logprobs([list(sequence) for sequence in token_ids], top_k=top_k)
        return [list(zip(token_logprobs, top_logprobs)) for token_logprobs, top_logprobs in results]

    def get_full_causal_logprobs(self, token_ids: Sequence[Sequence[int]]) -> list[list[ArraySignalBatch | None]]:
        """
        Compute the log probability of every vocabulary token at each position.

        Parameters
        ----------
        token_ids : Sequence[Sequence[int]]
            Token ID sequences to score.

        Returns
        -------
        list[list[ArraySignalBatch or None]]
            Never returned.

        Raises
        ------
        NotImplementedError
            Always: the OpenAI-compatible API only serves per-position top-k log-probabilities, so the
            full-vocabulary distribution cannot be retrieved.
        """
        raise NotImplementedError(
            "Full-vocabulary causal log-probabilities are not available from an OpenAI-compatible API: "
            "it only serves per-position top-k log-probabilities, so top-p sampling cannot be scored."
        )

    def get_all_causal_logprobs(self, batch: TextBatch) -> RaggedArraySignalBatch:
        """
        For now not implemented as we have no downstream tasks.
        As API do not like to send all the logprobs (huge JSON with a lot of boilerplate),
        we thought of different options to implement it :
            - return the n top tokens logprobs for each input token (so the logprobs and list of ids)
            - return an full causal probs array with many default values
            (either very negative or the min logprob in the top n) and only the first n highest logprobs
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented.")
