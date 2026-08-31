# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for vLLM instantiated language models."""

import logging
from collections.abc import Callable, Sequence

import numpy as np
from datasets import Dataset


try:
    from vllm import LLM, SamplingParams
except ImportError as e:
    raise ImportError(
        "`vllm` is not available, install project with with right extras including `--extra vllm-llm` "
        "(note that this inference backend is not -yet- available and incompatible with 'mac' and 'cpu')"
    ) from e

from paname.signal_extraction.model_wrappers.base import ActualCausalLogProbsWrapper, LossModelWrapper
from paname.typing import (
    ArraySignalBatch,
    RaggedArraySignalBatch,
    ScalarSignalBatch,
    TextBatch,
)


logger = logging.getLogger(name="paname")


class VllmModelWrapper(
    ActualCausalLogProbsWrapper[TextBatch],
    LossModelWrapper[TextBatch],
):
    """
    Signal extractor for vLLM instantiated language models with safetensors weights.
    Extracts causal logprobs and loss on a given batch of prompts.

    Parameters
    ----------

    model_path : str
        Path to the model folder where the safetensors are stored.
    model_max_length : int
        Maximum number of tokens the model can process.
    gpu_memory_utilization : float, optional
        GPU memory allocation percentage
    handling_long_prompts : Literal["truncation"], optional
        Strategy for inputs exceeding `model_max_length`:
        - "truncation": truncate at the token level.
    """

    def __init__(
        self,
        model_path: str,
        model_max_length: int,
        tokenizer_name: str | None = None,
        gpu_memory_utilization: float = 0.7,
        custom_preprocess_batch: Callable[[TextBatch], list[str]] | None = None,
    ):
        self.custom_preprocess_batch = custom_preprocess_batch
        self.model_max_length = model_max_length

        if tokenizer_name:
            self.llm = LLM(
                model=model_path,
                tokenizer=tokenizer_name,
                max_model_len=model_max_length,
                gpu_memory_utilization=gpu_memory_utilization,
            )
        else:
            self.llm = LLM(
                model=model_path, max_model_len=model_max_length, gpu_memory_utilization=gpu_memory_utilization
            )

        self.tokenizer = self.llm.get_tokenizer()
        self.handling_long_prompts = "truncation_w_tokenizer"  # truncates out of context prompts

    def _preprocess_batch(self, batch: TextBatch) -> list[str]:
        """
        Convert a batch of inputs into a list of strings compatible with the model,
        with optional truncation to the maximum context length.

        Parameters
        ----------
        batch : TextBatch
            Input data.

        Returns
        -------
        list[str]
            List of processed (and possibly truncated) strings.
        """

        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)

        if isinstance(batch, Dataset):
            texts = batch["text"]
        elif isinstance(batch, dict):
            texts = batch.get("text", [])
        else:
            texts = batch

        texts = [str(e) if str(e) != "" else " " for e in texts]

        if self.handling_long_prompts == "truncation_w_tokenizer":
            truncated_texts = []

            batch_encodings = self.tokenizer(
                texts,
                truncation=True,
                max_length=self.model_max_length
                - 2,  # removing two tokens : one for start token, one for generated token
                add_special_tokens=False,
            )

            truncated_texts = self.tokenizer.batch_decode(batch_encodings["input_ids"])  # type: ignore[attr-defined]
            return truncated_texts

        else:
            return texts

    def _query_logprobs_inputs(self, prompts: list[str], temperature=1.0) -> list[list[float]]:
        """
        Get the logprobs of all the predicted token for each input token.

        Parameters
        ----------

        prompts : list[str]
            The list of prompts.
        temperature : float, optional
            The temperature of the model.

        Returns
        -------

        logprobs_list :  list[list[float]]
            list of logprobs for all input token for each individual element in the batch
        """
        max_tokens = 1  # minimal number of tokens to properly generate with vllm
        params = SamplingParams(max_tokens=max_tokens, prompt_logprobs=1, temperature=temperature)
        outputs = self.llm.generate(prompts, params)

        logprobs_list = []

        for output in outputs:
            if output.prompt_logprobs is not None:
                current_logprobs = []
                if output.prompt_token_ids and output.prompt_logprobs is not None:
                    for token_id, lp in zip(output.prompt_token_ids[1:], output.prompt_logprobs[1:]):
                        if lp is not None and token_id in lp:
                            current_logprobs.append(lp[token_id].logprob)

                logprobs_list.append(current_logprobs)
            else:
                logprobs_list.append([])

        return logprobs_list

    def _query_more_logprobs_inputs(
        self, prompts: list[str], logprobs=1, max_tokens=0, temperature=1.0
    ) -> list[list[dict[int, float]]]:
        """
        Get a the top logprobs for each token of the input sequence. Not implemented yet.

        Parameters
        ----------

        prompts : list[str]
            The list of prompts.
        logprobs : int
            The number of logprobs we want for each token.
        max_tokens : int
            The number of tokens to generate after the prompt.
        temperature : float
            The temperature of the model.

        Returns
        -------

        logprobs_list :  list[list[float]]
            list of logprobs for all input token for each individual element in the batch
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented.")

    def get_loss(self, batch: TextBatch) -> ScalarSignalBatch:
        """
        Compute the loss of a batch of input sequences.

        Parameters
        ----------
        batch : TextBatch
            A batch containing a `text` column.

        Returns
        -------
        ScalarSignalBatch
            A 1D NumPy array of shape (batch_size, 1) with losses.
        """
        logprobs_inputs = self._query_logprobs_inputs(self._preprocess_batch(batch))
        return np.array([-np.nanmean(logprobs_input) for logprobs_input in logprobs_inputs])

    def get_causal_logprobs(
        self,
        batch: TextBatch,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> RaggedArraySignalBatch:
        """
        Compute the causal logprobs for each input sequence of the batch

        The sampling policy parameters are accepted for protocol
        compatibility but are not supported by the vLLM offline backend.

        Parameters
        ----------
        batch : TextBatch
            A batch containing a `text` column.
        temperature : float, default=1.0
            Not supported by the vLLM offline backend.
        top_k : int or None, default=None
            Not supported by the vLLM offline backend.
        top_p : float or None, default=None
            Not supported by the vLLM offline backend.

        Returns
        -------
        RaggedArraySignalBatch
            A list of 1D NumPy arrays of length equal to the token number in the given str
        """
        if temperature != 1.0 or top_k is not None or top_p is not None:
            raise NotImplementedError("Sampling policy parameters are not supported by the vLLM offline backend.")

        logprobs_inputs = self._query_logprobs_inputs(self._preprocess_batch(batch))

        return [np.array(logprob, dtype=float) for logprob in logprobs_inputs]

    def tokenize_ids(self, texts: Sequence[str], add_special_tokens: bool = True) -> list[list[int]]:
        """
        Tokenize a batch of texts to token IDs.

        Not implemented for the vLLM offline backend.
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented.")

    def get_causal_top_logprobs(
        self, token_ids: Sequence[Sequence[int]], top_k: int = 1
    ) -> list[list[tuple[float | None, dict[str, float]]]]:
        """
        Compute the per-position top-k causal log-probabilities.

        Not implemented for the vLLM offline backend.
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented.")

    def get_full_causal_logprobs(self, token_ids: Sequence[Sequence[int]]) -> list[list[ArraySignalBatch | None]]:
        """
        Compute the full-vocabulary causal log-probabilities.

        Not implemented for the vLLM offline backend.
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented.")

    def get_all_logprobs(self, batch: TextBatch) -> None:
        """
        Not implemented as no downstream use for all logprobs/logits at once.
        Prefer causalprobs wrapper if prob of actual outputed token is enough for downstream tasks.
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented yet.")
