# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal extraction for vLLM instantiated language models."""

from typing import Dict, List, Union

import numpy as np
from datasets import Dataset
from vllm import LLM, SamplingParams

from paname.signal_extractor.base import LogprobsEstimator, LossEstimator


VLLMBatch = Union[Dataset, dict, List[str]]
VLLMBatchLogprobs = Dict[str, np.ndarray]  # Shape: {str : (batch_size, max_seq_len, n)}
VLLMBatchLoss = Dict[str, np.ndarray]  # Shape: {str : (batch_size, max_seq_len)}
VLLMBatchPerplexity = np.ndarray  # Shape: (batch_size,)


class VllmSignalExtractor(
    LogprobsEstimator[VLLMBatch, VLLMBatchLogprobs],
    LossEstimator[VLLMBatch, VLLMBatchLoss],
    # LogitsEstimator[VLLMBatch, VLLMBatchLogits],
):
    """Signal extractor for vLLM instantiated language models.

    TODO write the description of the class
    TODO define the parameters
    """

    def __init__(
        self,
        model_path: str,
        # add the quantization type ?
    ):
        self.llm = LLM(model=model_path)

    def _preprocess_batch(self, batch: VLLMBatch) -> List[str]:
        """Extracts a list of strings from various batch formats."""
        if isinstance(batch, Dataset):
            texts = batch["text"]
        elif isinstance(batch, dict):
            texts = batch.get("text", [])
        else:
            texts = batch
        return texts

    def get_logprobs(self, batch: VLLMBatch, n: int = 5, max_tokens=1, temperature=1) -> VLLMBatchLogprobs:
        """
        Returns top-n logprobs and their corresponding token IDs for each prompt token.
        Returns:
            Dict containing (VllmBatchLogprobs):
            - 'logprobs':  (batch_size, max_seq_len, n) -> The probability values
            - 'top_n_ids': (batch_size, max_seq_len, n) -> The IDs of the top N candidates
            - 'prompt_ids':(batch_size, max_seq_len)    -> The ACTUAL IDs present in the prompt
        TODO describe the paremeters better
        """
        prompts = self._preprocess_batch(batch)

        # Pass temperature as parameter
        params = SamplingParams(max_tokens=max_tokens, prompt_logprobs=n, temperature=temperature)
        outputs = self.llm.generate(prompts, params)

        batch_size = len(outputs)
        # Find the prompts with max length
        max_seq_len = 0
        for output in outputs:
            if output.prompt_token_ids is not None:
                if len(output.prompt_token_ids) - 1 > max_seq_len:
                    max_seq_len = len(output.prompt_token_ids) - 1

        # Create 3D tensors and pad with -100 for logprobs / 0 for token_ids
        logprobs_ndarray = np.full((batch_size, max_seq_len, n), -100.0, dtype=np.float32)
        top_n_ids_ndarray = np.full((batch_size, max_seq_len, n), 0, dtype=np.int32)

        # Create 2D tensor for the actual prompt sequence
        prompt_ids_ndarray = np.full((batch_size, max_seq_len), 0, dtype=np.int32)

        for i, output in enumerate(outputs):
            if output.prompt_token_ids and output.prompt_logprobs is not None:
                target_prompt_ids = output.prompt_token_ids[1:]
                logprob_dicts = output.prompt_logprobs[1:]

                for j, (actual_token_ids, logprob_dict) in enumerate(zip(target_prompt_ids, logprob_dicts)):
                    if logprob_dict:
                        # store the actual token of the prompt
                        prompt_ids_ndarray[i, j] = actual_token_ids

                        # Get the ID-logprob for the top-n tokens of the prompt
                        pair_id_log = []
                        for token_id, logprob in logprob_dict.items():
                            pair_id_log.append((token_id, logprob))

                        # Sort by logprob descending
                        pair_id_log.sort(key=lambda x: x[1], reverse=True)

                        for k in range(len(pair_id_log), n):
                            pair_id, pair_logprob = pair_id_log[k]
                            top_n_ids_ndarray[i, j, k] = pair_id
                            logprobs_ndarray[i, j, k] = pair_logprob

        return {
            "logprobs": logprobs_ndarray,  # (B, S, N)
            "top_n_ids": top_n_ids_ndarray,  # (B, S, N)
            "prompt_ids": prompt_ids_ndarray,  # (B, S)
        }

    def get_loss(self, batch: VLLMBatch, max_tokens=1, temperature=1) -> VLLMBatchLoss:
        """
        Returns the loss of each token in the prompt (the top_logprob of each token).

        Returns two ndarrays:
        1. 'loss': The logprob of the actual prompt tokens.
        2. 'token_ids': The integer IDs of those tokens.

        Shape of both: (batch_size, max_seq_len)
        TODO define parameters
        """

        prompts = self._preprocess_batch(batch)

        # Pass temperature as parameter
        params = SamplingParams(max_tokens=max_tokens, prompt_logprobs=1, temperature=temperature)
        outputs = self.llm.generate(prompts, params)

        batch_size = len(outputs)
        # Find the prompts with max length
        max_seq_len = 0
        for output in outputs:
            if output.prompt_token_ids is not None:
                if len(output.prompt_token_ids) - 1 > max_seq_len:
                    max_seq_len = len(output.prompt_token_ids) - 1

        # Create 2D tensors and pad with -100 for loss / 0 for token_ids
        loss_ndarray = np.full((batch_size, max_seq_len), -100.0, dtype=np.float32)
        ids_ndarray = np.full((batch_size, max_seq_len), 0, dtype=np.int32)

        for i, output in enumerate(outputs):
            # Extract IDs and logprobs, and keeping the corresponding logprob
            # (skipping the first token at index 0)
            if output.prompt_token_ids and output.prompt_logprobs is not None:
                target_prompt_ids = output.prompt_token_ids[1:]
                logprob_dicts = output.prompt_logprobs[1:]

                for j, (token_id, logprob_dict) in enumerate(zip(target_prompt_ids, logprob_dicts)):
                    if logprob_dict:
                        loss_ndarray[i, j] = logprob_dict[token_id].logprob
                        ids_ndarray[i, j] = token_id

        return {"loss": loss_ndarray, "token_ids": ids_ndarray}

    def get_perplexity(self, batch: VLLMBatch) -> VLLMBatchPerplexity:
        """Returns the perplexity for each prompt in the batch.
        Standardized to return a 1D ndarray of shape (batch_size).

        TODO define parameters
        """
        loss_data = self.get_loss(batch)
        loss_array = loss_data["loss"]

        perplexities = []

        for logprob in loss_array:
            valid_logprobs = logprob[logprob > -99.0]
            if valid_logprobs.size > 0:
                avg_nll = np.mean(valid_logprobs)
                perplexities.append(np.exp(-avg_nll))
            else:
                perplexities.append(0.0)

        return np.array(perplexities)
