# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal extraction for vLLM instantiated language models."""

from typing import List

import numpy as np
from datasets import Dataset
from vllm import LLM, SamplingParams

from paname.signal_extractor.base import LogprobsEstimator, LossEstimator


VLLMBatch = Dataset | dict | list[str]
VLLMBatchLogprobs = np.ndarray
# VLLMBatchLogits = np.ndarray
VLLMBatchLoss = np.ndarray
VLLMBatchPerplexity = np.ndarray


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
        # kv cache ?

    def _preprocess_batch(self, batch: VLLMBatch) -> List[str]:
        """Extracts a list of strings from various batch formats.

        TODO define the parameters
        """
        if isinstance(batch, Dataset):
            # Assuming the column name is 'text' or 'prompt'
            column = "text" if "text" in batch.column_names else "prompt"
            return batch[column]
        if isinstance(batch, dict):
            return batch.get("text", batch.get("prompt", []))
        if isinstance(batch, list):
            return batch
        raise ValueError("Unsupported batch format")

    def get_logprobs(self, batch: VLLMBatch, n: int = 5) -> VLLMBatchLogprobs:
        """
        Returns the n top logprobs of each token in the prompt.
        TODO define parameters
        """
        prompts = self._preprocess_batch(batch)
        # is that necessary ?
        # https://docs.vllm.ai/en/stable/examples/offline_inference/batch_llm_inference/
        params = SamplingParams(max_tokens=1, prompt_logprobs=n, temperature=1)
        outputs = self.llm.generate(prompts, params)

        batch_logprobs = []
        for output in outputs:
            # Index 0 is None (no context), so we start from 1
            if output.prompt_logprobs and output.prompt_token_ids is not None:
                prompt_logprobs_raw = output.prompt_logprobs[1:]
                prompt_token_ids = output.prompt_token_ids[1:]
                for token_id, logprob_dict in zip(prompt_token_ids, prompt_logprobs_raw):
                    if logprob_dict is not None:
                        actual_logprobs = np.array([logprob_dict[token_id].logprob])
                        batch_logprobs.append(actual_logprobs)

        return np.ndarray(batch_logprobs)

    def get_loss(self, batch: VLLMBatch) -> VLLMBatchLoss:
        """
        Returns the loss of each token in the prompt (the top_logprob of each token).
        TODO define parameters
        """
        batch_losses = self.get_logprobs(batch, n=0)
        return np.ndarray(batch_losses)

    def get_perplexity(self, batch: VLLMBatch) -> VLLMBatchPerplexity:
        """Returns the perplexity for each prompt in the batch.
        TODO define parameters
        """
        batch_logprobs = self.get_loss(batch)

        perplexities = []
        for logprobs in batch_logprobs:
            if len(logprobs) == 0:
                perplexities.append(0.0)
                continue
            avg_nll = np.mean(logprobs)
            perplexities.append(np.exp(-avg_nll))

        return np.array(perplexities)
