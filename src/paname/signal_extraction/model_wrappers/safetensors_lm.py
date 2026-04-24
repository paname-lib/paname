# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for vLLM instantiated language models."""

import logging
from typing import Callable, Literal

import numpy as np
from datasets import Dataset
from vllm import LLM, SamplingParams

from paname.signal_extraction.model_wrappers.base import CausalProbsModelWrapper, LossModelWrapper


logger = logging.getLogger(name="paname")


VLLMBatch = Dataset | dict
VLLMBatchLoss = np.ndarray  # 1D array containing the loss of each input sequence
VLLMBatchCausalProbs = list[np.ndarray]  # logprobs for each input sequence (not padded)
VLLMProcessedBatch = list[str]  # processed and truncated input batches


class VllmSignalExtractor(
    CausalProbsModelWrapper[VLLMBatch, VLLMBatchCausalProbs],
    LossModelWrapper[VLLMBatch, VLLMBatchLoss],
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
        If None, no length check is performed, which may cause errors for inputs exceeding
        the context size of the model.
    handling_long_prompts : Literal["truncation"], optional
        Strategy for inputs exceeding `model_max_length`:
        - "truncation": truncate at the token level.
    """

    def __init__(
        self,
        model_path: str,
        model_max_length: int | None = None,
        custom_preprocess_batch: Callable[[VLLMBatch], VLLMProcessedBatch] | None = None,
        handling_long_prompts: Literal["truncation_w_tokenizer", "no_handling"] = "truncation_w_tokenizer",
    ):
        self.custom_preprocess_batch = custom_preprocess_batch
        self.llm = LLM(model=model_path)
        self.tokenizer = self.llm.get_tokenizer()

        if handling_long_prompts in ["truncation_w_tokenizer", "no_handling"]:
            self.handling_long_prompts = handling_long_prompts
        else:
            raise ValueError("Handling long prompts can only be `truncation_w_tokenizer` or `no_handling`")

        self.model_max_length = model_max_length
        if not model_max_length:
            logger.warning(
                (
                    "No token max len given, can lead to errors if tokens in prompts over model max len. "
                    "Important for older models with short context length. Falling back to no handling of long prompts."
                )
            )
            self.handling_long_prompts = "no_handling"

    def _preprocess_batch(self, batch: VLLMBatch) -> VLLMProcessedBatch:
        """
        Convert a batch of inputs into a list of strings compatible with the model,
        with optional truncation to the maximum context length.

        Parameters
        ----------
        batch : VLLMBatch
            Input data.

        Returns
        -------
        VLLMProcessedBatch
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
            # ---------------------------------------------------------
            # Rust-backed batch processing & correctly applying truncation
            # ---------------------------------------------------------
            batch_encodings = self.tokenizer(
                texts,
                truncation=True,
                max_length=self.model_max_length,
                add_special_tokens=False,
            )
            # This cleanly decodes the actually truncated input_ids natively in C/Rust
            truncated_texts = self.tokenizer.batch_decode(batch_encodings["input_ids"])  # type: ignore[attr-defined]
            return truncated_texts
        else:
            return texts

    def _query_logprobs_inputs(self, prompts: list[str], max_tokens=1, temperature=1.0) -> list[list[float]]:
        """
        Get the logprobs of all the predicted token for each input token.

        Parameters
        ----------

        prompts : list[str]
            The list of prompts.
        max_tokens : int, optional
            The number of tokens to generate after the prompt.
        temperature : float, optional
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

    def get_loss(self, batch: VLLMBatch) -> VLLMBatchLoss:
        """
        Compute the loss of a batch of input sequences.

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
        return np.array([-np.nanmean(logprobs_input) for logprobs_input in logprobs_inputs])

    def get_causal_probs(self, batch: VLLMBatch) -> VLLMBatchCausalProbs:
        """
        Compute the causal logprobs for each input sequence of the batch

        Parameters
        ----------
        batch : VLLMBatch
            A batch containing a `text` column.

        Returns
        -------
        VLLMBatchCausalProbs
            A list of 1D NumPy arrays of length equal to the token number in the givent str
        """
        logprobs_inputs = self._query_logprobs_inputs(self._preprocess_batch(batch))

        return [np.array(logprob, dtype=float) for logprob in logprobs_inputs]

    def get_all_logprobs(self, prompts: list[str]) -> None:
        """
        Not implemented yet.
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented yet.")
