# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal Extraction for LLM exposed over OpenAI-compatible API."""

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Literal, cast

import numpy as np
import requests
from openai import OpenAI

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    LossModelWrapper,
    TopKCausalLogProbsWrapper,
)
from paname.signal_extraction.model_wrappers.text_generation_utils import is_token_id_row, token_id_rows
from paname.signal_extraction.model_wrappers.text_sampling import DEFAULT_TEXT_SAMPLING, TextSamplingParameters
from paname.typing import (
    RaggedArraySignalBatch,
    ScalarSignalBatch,
    TextBatch,
    TopKLogProbsSignalBatch,
)


logger = logging.getLogger(name="paname")

TOKENIZE_API_TIMEOUT_S = 120

#: Sentinel token id for top-k entries whose token string cannot be mapped back
#: to a single id through the ``/tokenize`` endpoint (e.g. a token that decodes
#: to the empty string).
UNRECOVERABLE_TOKEN_ID = -1


class OpenAICompatibleLLMWrapper(
    LossModelWrapper[TextBatch],
    ActualCausalLogProbsWrapper[TextBatch],
    TopKCausalLogProbsWrapper[TextBatch],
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
    custom_preprocess_batch : callable, optional
        Function to override the default batch preprocessing (the ``text`` column
        normalization). It may return either text rows (handled as the default path
        would) or token-ID sequences, which are sent to the API as token-ID prompts
        and truncated at the token level without any server round-trip.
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
        custom_preprocess_batch: Callable[[TextBatch], list[str] | list[list[int]]] | None = None,
    ):

        self.model = model
        self.model_max_length = model_max_length
        self.backend = backend
        self.custom_preprocess_batch = custom_preprocess_batch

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
                "llama.cpp doesn't implement full compatibility with OpenAI specs regarding logprobs and echo "
                "using it should lead to errors, try to use vllm backend (CPU version exists if no CUDA device)"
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
                "No token max len given, can lead to errors if tokens in prompts over model max len. "
                "Important for older models with short context length. Check API or model config to know. "
                "Falling back to no handling of long prompts."
            )
            self.handling_long_prompts = "no_handling"

        # Whether the server exposes the (non-standard) /tokenize endpoint, probed below
        # when requested. Needed by get_causal_logprobs_topk to map token strings to ids.
        self._tokenize_api_available = False

        if self.handling_long_prompts == "truncation_w_tokenizer":
            # check if tokenize API, wich is not standard in the openAI spec
            try:
                r = requests.post(
                    f"{self.base_url}/tokenize",
                    json={"model": self.model, "prompt": "test"},
                    timeout=TOKENIZE_API_TIMEOUT_S,
                )
            except requests.exceptions.RequestException:
                self.handling_long_prompts = "truncation_w_heuristic"
                logger.warning(
                    "No tokenize API available so fallback to heuristic based appraoch to count input tokens"
                )
            else:
                if r.status_code == 200:
                    self.handling_long_prompts = "truncation_w_tokenizer"
                    self._tokenize_api_available = True
                else:
                    self.handling_long_prompts = "truncation_w_heuristic"
                    logger.warning(
                        "Tokenize API not with expected format so fallback to heuristic based appraoch to count tokens"
                    )

        if self.handling_long_prompts == "truncation_w_heuristic":
            self.pseudo_token_size = pseudo_token_size if pseudo_token_size is not None else 3

    def _tokenize_w_api(self, prompt: str) -> list[int]:
        """Tokenize a given text with API (vllm tokenize API)

        Parameters
        ----------
        prompt : str
            prompt to tokenize

        Returns
        -------
        list[int]
            list of token id

        Raises
        ------
        ConnectionError
            if failure to connect
        """
        payload = {"model": self.model, "prompt": prompt, "add_special_tokens": True}
        try:
            # Use the persistent session
            response = self._req_session.post(f"{self.base_url}/tokenize", json=payload, timeout=TOKENIZE_API_TIMEOUT_S)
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
            response = self._req_session.post(
                f"{self.base_url}/detokenize", json=payload, timeout=TOKENIZE_API_TIMEOUT_S
            )
        except Exception as e:
            raise ConnectionError("Issue collecting the token count") from e
        else:
            return response.json()["prompt"]

    def _preprocess_batch(self, batch: TextBatch) -> list[str] | list[list[int]]:
        """Turn TextBatch into prompts ingestible by the API.

        When a ``custom_preprocess_batch`` hook is set, its output is used: text rows
        go through the same long-prompt handling as the default path, token-ID rows are
        truncated at the token level without any server round-trip. Otherwise the
        ``text`` column is normalized to strings and the same handling applies (only
        truncation for now).

        Parameters
        ----------

        batch : TextBatch
            A batch containing a `text` column, or an `input_ids` column of token-ID
            sequences sent verbatim (cf ``token_id_rows``).

        Returns
        -------

        prompts : list[str] or list[list[int]]
            Data as a list of strings, or as a list of token-ID sequences when the
            hook returns token-ID rows.
        """
        if self.custom_preprocess_batch is not None:
            processed = self.custom_preprocess_batch(batch)
            if processed and is_token_id_row(processed[0]):
                return self._truncate_token_id_rows(cast("list[list[int]]", processed))
            return self._truncate_text_rows(cast("list[str]", processed))

        rows = token_id_rows(batch)
        if rows is not None:
            return self._truncate_token_id_rows(rows)

        return self._truncate_text_rows([str(e) if str(e) != "" else " " for e in batch["text"]])

    def _truncate_token_id_rows(self, rows: list[list[int]]) -> list[list[int]]:
        """Truncate token-ID prompts at the token level, with the same budget as the text paths."""
        if self.handling_long_prompts == "no_handling" or self.model_max_length is None:
            return rows
        tokens_to_take = self.model_max_length - 1
        return [row[:tokens_to_take] for row in rows]

    def _truncate_text_rows(self, batch_list: list[str]) -> list[str]:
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

    def _query_logprobs_inputs(self, prompts: list[str] | list[list[int]]) -> list[list[float]]:
        """Get the logprobs of all the input tokens

        Parameters
        ----------

        prompts : list[str] or list[list[int]]
            Text prompts or token-ID prompts (the API accepts both).

        Returns
        -------

        logprobs_list :  list[list[float]]
            list of logprobs for all input token for each individual element in the batch
        """
        response = self.client.completions.create(model=self.model, prompt=prompts, logprobs=1, max_tokens=0, echo=True)

        result: list[list[float]] = []
        for i, r in enumerate(response.choices):
            logp = r.logprobs
            assert logp is not None, f"logprob output is None for prompt: '{prompts[i]}'"
            assert logp.token_logprobs is not None, f"logprob output is None for prompt: '{prompts[i]}'"
            result.append(
                logp.token_logprobs[1:]
            )  # removing the first none value (as None for logprobs of the first token of the prompt)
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
        logprobs_inputs = self._query_logprobs_inputs(self._preprocess_batch(batch))
        return np.array([-np.nanmean(logprobs_input) for logprobs_input in logprobs_inputs])

    def get_causal_logprobs(self, batch: TextBatch) -> RaggedArraySignalBatch:
        """
        Compute the causal logprobs for each element in the batch

        Parameters
        ----------
        batch : TextBatch
            A batch containing a `text` column.

        Returns
        -------
        np.ndarray
            A list of 1D NumPy arrays of length equal to the token number in the givent str
        """
        logprobs_inputs = self._query_logprobs_inputs(self._preprocess_batch(batch))

        return [np.array(loprob, dtype=float) for loprob in logprobs_inputs]

    def _tokenize_topk_tokens(self, token_strings: list[str]) -> list[int]:
        """Convert token strings returned in ``top_logprobs`` to token ids via the ``/tokenize`` endpoint.

        The OpenAI completions API returns token *strings*; the (non-standard)
        ``/tokenize`` endpoint exposed by vLLM's server maps them back to ids.
        Distinct strings are tokenized once each, in parallel.

        Parameters
        ----------

        token_strings : list[str]
            Token strings from the API response.

        Returns
        -------

        list[int]
            One token id per input string, in the same order. A string that does
            not round-trip to exactly one id (e.g. a token that decodes to the
            empty string) maps to ``UNRECOVERABLE_TOKEN_ID`` (-1), with a warning.

        Raises
        ------

        NotImplementedError
            If the server has no ``/tokenize`` endpoint.
        ConnectionError
            If the ``/tokenize`` request fails.
        """
        if not self._tokenize_api_available:
            raise NotImplementedError(
                "get_causal_logprobs_topk requires the /tokenize API to convert token strings to ids; "
                "this server does not expose it (or it was probed unavailable at init)."
            )
        if not token_strings:
            return []

        def _single(token: str) -> int:
            payload = {"model": self.model, "prompt": token, "add_special_tokens": False}
            try:
                # Use the persistent session
                response = self._req_session.post(
                    f"{self.base_url}/tokenize", json=payload, timeout=TOKENIZE_API_TIMEOUT_S
                )
            except Exception as e:
                raise ConnectionError("Issue collecting the token count") from e
            ids = response.json()["tokens"]
            if len(ids) != 1:
                logger.warning(
                    "Top-k token string %r does not map to exactly one token id (got %s); using the sentinel id %d.",
                    token,
                    ids,
                    UNRECOVERABLE_TOKEN_ID,
                )
                return UNRECOVERABLE_TOKEN_ID
            return ids[0]

        distinct = sorted(set(token_strings))
        with ThreadPoolExecutor(max_workers=min(32, len(distinct))) as executor:
            ids = list(executor.map(_single, distinct))
        mapping = dict(zip(distinct, ids, strict=True))
        return [mapping[token] for token in token_strings]

    def get_causal_logprobs_topk(
        self, batch: TextBatch, sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING
    ) -> TopKLogProbsSignalBatch:
        """
        Compute the top-``top_k`` next-token log probabilities at each position of each element in the batch.

        Token ids are recovered through the server's ``/tokenize`` endpoint
        (e.g. vLLM's OpenAI-compatible server); this signal is therefore only
        available on APIs exposing that endpoint. Unrecoverable top-k slots map
        to the sentinel ``UNRECOVERABLE_TOKEN_ID``: token strings that do not
        round-trip to a single id (their logprob is kept), and slots lost when
        distinct token ids decode to the same string (their logprob is -inf).

        Parameters
        ----------

        batch : TextBatch
            A batch containing a `text` column.
        sampling_parameters : TextSamplingParameters, default=DEFAULT_TEXT_SAMPLING
            The number of top tokens returned at each position is
            ``sampling_parameters.top_k``, which must be >= 1. Values above 20
            are capped at 20 (the OpenAI API limit) with a warning.

        Returns
        -------

        TopKLogProbsSignalBatch
            One (token_ids, logprobs) pair per sequence, each of shape
            ``(n_positions, min(top_k, 20))``, sorted by descending logprob.

        Raises
        ------

        ValueError
            If ``sampling_parameters.top_k`` is less than 1.
        NotImplementedError
            If the server has no ``/tokenize`` endpoint.
        RuntimeError
            If the API response is missing top logprobs at some position.
        """
        top_k = sampling_parameters.top_k
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1 (top-k only), got {top_k}.")
        if top_k > 20:
            logger.warning("top_k has been set to 20 (OpenAI API limit), got %s", top_k)
            top_k = 20
        if not self._tokenize_api_available:
            raise NotImplementedError(
                "get_causal_logprobs_topk requires the /tokenize API to convert token strings to ids; "
                "this server does not expose it (or it was probed unavailable at init)."
            )

        prompts = self._preprocess_batch(batch)
        response = self.client.completions.create(
            model=self.model, prompt=prompts, logprobs=top_k, max_tokens=0, echo=True
        )

        all_token_strings: list[str] = []
        all_logprob_values: list[float] = []
        n_positions_per_prompt: list[int] = []
        # Missing slots per position (see the string-collision note below).
        n_sentinel_slots: list[int] = []
        for i, r in enumerate(response.choices):
            logp = r.logprobs
            if logp is None or logp.top_logprobs is None:
                raise RuntimeError(f"top_logprobs output is None for prompt: '{prompts[i]}'")
            # The openai client declares this field as List[Dict[str, float]]; at runtime each
            # position is a {token: logprob} dict (position 0, without context, is None), so
            # ranks are derived by descending logprob. The re-typing matches the wire structure.
            top_logprobs: list[dict[str, float] | None] = logp.top_logprobs  # type: ignore[assignment]
            n_positions = 0
            # The first token has no context: the API reports None for it.
            for entry in top_logprobs[1:]:
                if entry is None:
                    raise RuntimeError(f"Missing top_logprobs entry in response for prompt: '{prompts[i]}'")
                # Rank 0 is the highest logprob.
                ranked = sorted(entry.items(), key=lambda item: item[1], reverse=True)[:top_k]
                # The response maps each position to a {token: logprob} dict, so distinct token
                # ids that decode to the same string collapse into one entry; the missing slots
                # are unrecoverable and get the sentinel id with an -inf logprob.
                n_missing = top_k - len(ranked)
                if n_missing > 0:
                    logger.warning(
                        "Prompt %d: a position returned %d unique top logprobs instead of %d "
                        "(distinct token ids can decode to the same string); %d slot(s) get the "
                        "sentinel id %d.",
                        i,
                        len(ranked),
                        top_k,
                        n_missing,
                        UNRECOVERABLE_TOKEN_ID,
                    )
                all_token_strings.extend(token for token, _ in ranked)
                all_logprob_values.extend(logprob for _, logprob in ranked)
                all_logprob_values.extend([float("-inf")] * n_missing)
                n_sentinel_slots.append(n_missing)
                n_positions += 1
            n_positions_per_prompt.append(n_positions)

        recovered_ids = self._tokenize_topk_tokens(all_token_strings)
        token_id_flat: list[int] = []
        recovered_iter = iter(recovered_ids)
        for n_missing in n_sentinel_slots:
            token_id_flat.extend(next(recovered_iter) for _ in range(top_k - n_missing))
            token_id_flat.extend([UNRECOVERABLE_TOKEN_ID] * n_missing)
        token_ids = np.asarray(token_id_flat, dtype=np.int64).reshape(-1, top_k)
        logprobs = np.asarray(all_logprob_values, dtype=np.float32).reshape(-1, top_k)

        results = []
        offset = 0
        for n_positions in n_positions_per_prompt:
            results.append((token_ids[offset : offset + n_positions], logprobs[offset : offset + n_positions]))
            offset += n_positions
        return results
