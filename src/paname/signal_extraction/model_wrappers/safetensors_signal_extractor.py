# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal extraction for vLLM instantiated language models."""

import logging
from typing import Literal

import numpy as np
from datasets import Dataset
from vllm import LLM, SamplingParams

from paname.signal_extraction.model_wrappers.base import CausalProbsModelWrapper, LossModelWrapper
from paname.utils.numpy_helpers import list_to_numpy_w_padding


logger = logging.getLogger(name="paname")


VLLMBatch = Dataset | dict
VLLMBatchLogprobs = np.ndarray
VLLMBatchInputLogprobs = np.ndarray
VLLMBatchLosses = np.ndarray
VLLMBatchCausalProbs = list[np.ndarray]


class VllmSignalExtractor(
    CausalProbsModelWrapper[VLLMBatch, VLLMBatchCausalProbs],
    LossModelWrapper[VLLMBatch, VLLMBatchLosses],
):
    """
    Signal extractor for vLLM instantiated language models with safetensors weights.
    Extracts causal logprobs and loss on a given batch of prompts.

    Parameters
    ----------

    model_path : str
        Path to the model folder where the safetensors are stored.
    model_max_length : int, optional
        Maximum number of tokens the model can process.
        If None, no length check is performed, which may cause errors for long inputs.
    """

    def __init__(
        self,
        model_path: str,
        model_max_length: int | None = None,
    ):
        self.llm = LLM(model=model_path)
        self.model_max_length = model_max_length
        self.tokenizer = self.llm.get_tokenizer()

    def _preprocess_batch(self, batch: VLLMBatch, handling_long_prompts: Literal["cut"] = "cut") -> list[str]:
        """
        Extracts a list of strings from various batch formats and safely
        truncates them to fit the model's context window.
        """

        if isinstance(batch, Dataset):
            texts = batch["text"]
        elif isinstance(batch, dict):
            texts = batch.get("text", [])
        else:
            texts = batch

        texts = [str(e) if str(e) != "" else " " for e in texts]

        if self.model_max_length is None:
            return texts

        if handling_long_prompts == "cut":

            tokenizer = self.tokenizer
            truncated_texts = []

            for text in texts:
                token_ids = tokenizer.encode(text, add_special_tokens=False)

                if len(token_ids) > self.model_max_length - 1:
                    token_ids = token_ids[: self.model_max_length - 1]

                truncated_texts.append(tokenizer.decode(token_ids))

            return truncated_texts

        else:
            raise NotImplementedError("For now only cut is implemented for too long context")

    def _query_logprobs_inputs(self, prompts: list[str], max_tokens=0, temperature=1.0) -> list[list[float]]:
        """
        Get the logprobs of all the input tokens.

        Parameters
        ----------

        prompts : list[str]
            The list of prompts.
        max_tokens : int
            The number of tokens to generate after the prompt.
        temperature : float
            The temperature of the model.

        Returns
        -------

        logprobs_list :  list[list[float]]
            list of logprobs for all input token for each individual element in the batch
        """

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
        Get a certain number of logprobs of all the input tokens.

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

    def get_loss(self, batch: VLLMBatch) -> VLLMBatchLosses:
        """
        Compute the loss

        Parameters
        ----------
        batch : VLLMBatch
            A batch containing a `text` column.

        Returns
        -------
        np.ndarray
            A 1D NumPy array of shape (batch_size, 1) with losses.
        """
        logprobs_inputs = self._query_logprobs_inputs(self._preprocess_batch(batch))
        logprobs_inputs_array = list_to_numpy_w_padding(logprobs_inputs)
        return -np.nanmean(logprobs_inputs_array, axis=1)

    def get_causal_probs(self, batch: VLLMBatch) -> VLLMBatchCausalProbs:
        """
        Compute the causal probs for each element in the batch

        Parameters
        ----------
        batch : VLLMBatch
            A batch containing a `text` column.

        Returns
        -------
        np.ndarray
            A list of 1D NumPy arrays of length equal to the token number in the givent str
        """
        logprobs_inputs = self._query_logprobs_inputs(self._preprocess_batch(batch))

        return [np.array(loprob, dtype=float) for loprob in logprobs_inputs]

    def get_all_logprobs(self, prompts: list[str]) -> None:
        """
        For now not implemented as we have no downstream tasks.
        As API do not like to send all the logprobs (huge JSON with a lot of boilerplate),
        we thought of different options to implement it :
            - return the n top tokens logprobs for each input token (so the logprobs and list of ids)
            - return an full matrix with many default values (either very negative or the min logprob in the top n)
                and only the first n highest logprobs
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented.")
