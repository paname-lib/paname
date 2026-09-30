# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal Extraction for LLM exposed over OpenAI-compatible API."""

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

import numpy as np
import requests
from openai import OpenAI

from paname.signal_extraction.model_wrappers.base import ActualCausalLogProbsWrapper, LossModelWrapper
from paname.typing import RaggedArraySignalBatch, ScalarSignalBatch, TextBatch


logger = logging.getLogger(name="paname")


class OpenAICompatibleLLMWrapper(LossModelWrapper[TextBatch], ActualCausalLogProbsWrapper[TextBatch]):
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

    def _query_logprobs_inputs(self, prompts: list[str]) -> list[list[float]]:
        """Get the logprobs of all the input tokens

        Parameters
        ----------

        prompts : list[str]
            A batch containing a `text` column.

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

    def get_topk_next_token_logprobs(self, prompt: str, top_k: int = 5, temperature: float = 1.0) -> dict[str, float]:
        """
        Get the top-k logprobs of the first generated token after `prompt`.
 
        Uses `max_tokens=1`, so the context is identical whatever the sampled token is: the distribution
        returned only depends on the prompt (and on `temperature` if the backend applies it to logprobs).
 
        Parameters
        ----------
        prompt : str
            Text to condition on.
        top_k : int
            Number of alternatives to return (the completions API caps this, 20 for OpenAI, 5 on legacy models).
        temperature : float
            Sampling temperature sent to the API. Must be > 0 (0 is greedy and bypasses the scaling we want to probe).
 
        Returns
        -------
        dict[str, float]
            token string -> logprob, the `top_k` highest ones, ordered from most to least likely.
            The sampled token (that some backends, like vLLM, add to the dict) is dropped if it is not in the top-k.
        """
        if temperature <= 0:
            raise ValueError("temperature must be > 0 to probe logprobs scaling")
 
        response = self.client.completions.create(
            model=self.model, prompt=prompt, max_tokens=1, logprobs=top_k, temperature=temperature
        )
        logp = response.choices[0].logprobs
        assert logp is not None and logp.top_logprobs, f"No top_logprobs returned for prompt: '{prompt}'"
 
        step = logp.top_logprobs[0]
        ranked = sorted(step.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return dict(ranked)
 
 
    def check_logprobs_temperature_invariance(
        self,
        prompt: str,
        temperatures: tuple[float, ...] = (0.2, 1.0, 2.0),
        top_k: int = 5,
        atol: float = 1e-2,
    ) -> dict:
        """
        Check whether the logprobs returned by the API are computed *before* temperature scaling.
 
        Sends the same prompt at several temperatures and compares the top-k logprobs of the first token.
        If the logprobs are pre-temperature (raw model distribution, vLLM default `raw_logprobs`), they are the same
        at every temperature (up to GPU numerical noise, hence `atol`). If they are post-temperature
        (vLLM `--logprobs-mode processed_logprobs`), they change: at T<1 the top-1 gets closer to 0, at T>1 further.
 
        Parameters
        ----------
        prompt : str
            Text to condition on. Better to use a prompt that gives a non degenerate distribution
            (if the top-1 has p~1, scaling barely moves it and the test is not informative).
        temperatures : tuple[float, ...]
            Temperatures to compare, all > 0. The first one is the reference.
        top_k : int
            Number of alternatives compared.
        atol : float
            Max absolute logprob difference tolerated to consider two values equal.
 
        Returns
        -------
        dict
            - `invariant` (bool): True if logprobs are identical across temperatures (=> pre-temperature).
            - `max_abs_diff` (float): worst gap to the reference over the tokens common to both lists.
            - `logprobs_by_temperature` (dict[float, dict[str, float]]): raw results, for inspection.
        """
        if len(temperatures) < 2:
            raise ValueError("Need at least two temperatures to compare")
 
        by_temp = {t: self.get_topk_next_token_logprobs(prompt, top_k=top_k, temperature=t) for t in temperatures}
 
        ref = by_temp[temperatures[0]]
        max_diff = 0.0
        for t in temperatures[1:]:
            common = ref.keys() & by_temp[t].keys()
            if not common:
                raise RuntimeError(f"No common top-k tokens between T={temperatures[0]} and T={t}, cannot compare")
            max_diff = max(max_diff, max(abs(ref[tok] - by_temp[t][tok]) for tok in common))
 
        return {"invariant": max_diff <= atol, "max_abs_diff": max_diff, "logprobs_by_temperature": by_temp}
