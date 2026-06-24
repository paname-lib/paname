# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
Signal Extraction for LLM loaded through GGUF files.
"""

import logging
from collections.abc import Callable

import numpy as np
from datasets import Dataset


try:
    from llama_cpp import Llama, LogitsProcessorList, llama_supports_gpu_offload
except ImportError as e:
    raise ImportError(
        "`llama_cpp` is not available, install project with right extras including `--extra gguf-llm`"
    ) from e

from paname.signal_extraction.model_wrappers.base import (
    CausalProbsModelWrapper,
    LogitsModelWrapper,
    LossModelWrapper,
    TextGenerationWrapper,
)


GGUFBatch = Dataset | dict  # the batch must contain a "text" column
GGUFBatchLoss = np.ndarray  # 1D array containing the loss of each input sequence
GGUFBatchCausalProbs = list[np.ndarray]  # causal logprobs for each input sequence (not padded)
GGUFTokenizedBatch = list[list[int]]  # token ids per string input sequence (not padded)
GGUFBatchLogits = list[list[list[float]]]  # list of logits for each input sequence
GGUFTextBatch = list[str]  # generated text continuations

logger = logging.getLogger(__name__)


class DecayingTemperatureLogitsProcessor:
    """
    Custom LogitsProcessor to apply a linearly decaying temperature
    during llama.cpp text generation.
    """

    def __init__(self, initial_temp: float, final_temp: float, max_steps: int):
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.max_steps = max_steps
        self.prompt_length: int | None = None

    def __call__(self, input_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
        if self.prompt_length is None:
            self.prompt_length = len(input_ids)

        current_step = len(input_ids) - self.prompt_length
        current_step = max(0, min(current_step, self.max_steps))

        if self.max_steps > 0:
            current_temp = self.initial_temp - (self.initial_temp - self.final_temp) * (current_step / self.max_steps)
        else:
            current_temp = self.final_temp

        current_temp = max(current_temp, 1e-5)  # Prevent division by zero
        return scores / current_temp


class GGUFModelWrapper(
    LossModelWrapper[GGUFBatch, GGUFBatchLoss],
    CausalProbsModelWrapper[GGUFBatch, GGUFBatchCausalProbs],
    LogitsModelWrapper[GGUFBatch, GGUFBatchLogits],
    TextGenerationWrapper[GGUFBatch, GGUFTextBatch],
):
    """
    Signal extractor for GGUF-based language models.

    Provides access to logits, causal log-probabilities, loss, and generation
    for a batch of input prompts using a llama.cpp backend.

    Parameters
    ----------
    model_path : str
        Path to the GGUF model file.

    n_ctx : int
        Maximum context length (in tokens).

    n_batch : int
        Batch size used for inference.

    n_threads : int
        Number of CPU threads.

    n_gpu_layers : int, optional
        Number of layers to offload to GPU (-1 for all, if supported).

    encoding : str, optional
        Text encoding used for inputs.

    custom_preprocess_batch : callable, optional
        Function to override default batch preprocessing.
    """

    def __init__(
        self,
        model_path: str,
        n_ctx: int,
        n_batch: int,
        n_threads: int,
        encoding: str = "utf-8",
        custom_preprocess_batch: Callable[[GGUFBatch], GGUFTokenizedBatch] | None = None,
    ):
        self.gpu_supported = llama_supports_gpu_offload()
        if not self.gpu_supported:
            logger.warning("GPU offload not available — falling back to CPU.")

        self.custom_preprocess_batch: Callable[[GGUFBatch], GGUFTokenizedBatch] | None = custom_preprocess_batch

        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_batch=n_batch,
            n_ubatch=n_batch,
            n_threads=n_threads,
            n_gpu_layers=-1 if self.gpu_supported else 0,
            logits_all=True,
            flash_attn=True,
            offload_kqv=True,
        )

        self.encoding = encoding

    def _preprocess_batch(self, batch: GGUFBatch) -> GGUFTokenizedBatch:
        """
        Preprocessing function that transforms a batch of texts into
        a list of tokenized input sequences.
        If text input exceeds the context size, the input sequence is truncated.
        No padding is applied to the tokenized input sequences.

        Parameters
        ----------
        batch : GGUFBatch
            A batch containing a `text` key.

        Returns
        -------
        GGUFTokenizedBatch
            List of tokenized inputs.
        """
        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)

        if isinstance(batch, Dataset):
            texts = batch["text"]
        elif isinstance(batch, dict):
            texts = batch.get("text", [])
        else:
            texts = batch

        if not isinstance(texts, list):
            texts = list(texts)  # useful when a Dataset is used as batch

        # tokenizing prompts
        tokenized_prompts = []
        for text in texts:
            tmp_result = self.llm.tokenize(text.encode(self.encoding))
            tokenized_prompts.append(tmp_result[: self.llm.n_ctx()])

        return tokenized_prompts

    def get_logits(self, batch: GGUFBatch) -> GGUFBatchLogits:
        """
        Standardized access to the logits. Truncates the inputs to the context size.

        Parameters
        ----------
        batch : GGUFBatch
            A batch containing a `text` column.

        Returns
        -------
        GGUFBatchLogits
            Logits of each tokenized input sequence of the batch.
        """
        tokenized_prompts = self._preprocess_batch(batch)

        output = []
        for tokens in tokenized_prompts:
            self.llm.eval(tokens)
            output.append(self.llm._scores[: len(tokens)].copy())  # pylint: disable=protected-access

        return output

    def get_causal_probs(self, batch: GGUFBatch) -> GGUFBatchCausalProbs:
        """
        Standardized access to the causal logprobs.
        Mainly used to compute perplexity. Truncates the inputs to the context size.

        Parameters
        ----------
        batch : GGUFBatch
            A batch containing a `text` column.

        Returns
        -------
        GGUFBatchCausalProbs
            Loss for each individual sequence in the input batch.
        """
        batched_tokenized_prompts = self._preprocess_batch(batch)
        causal_probs = []

        for tokens in batched_tokenized_prompts:
            self.llm.eval(tokens)

            # Keep logits as a NumPy array
            logits = self.llm._scores[: len(tokens)]  # pylint: disable=protected-access
            # mandatory to access protected scores of llama.cpp hence pylint disable
            logprobs = np.asarray(self.llm.logits_to_logprobs(logits))

            # Use NumPy advanced indexing to fetch exactly the target token logprobs
            target_tokens = tokens[1:]
            seq_indices = np.arange(len(target_tokens))

            # This returns a 1D array of shape [len(target_tokens)]
            tmp_causal_probs = logprobs[seq_indices, target_tokens]

            causal_probs.append(tmp_causal_probs.astype(float))
            self.llm.reset()

        return causal_probs

    def get_loss(self, batch: GGUFBatch) -> GGUFBatchLoss:
        """
        Compute the loss.

        Parameters
        ----------
        batch : GGUFBatch
            A batch containing a `text` column.

        Returns
        -------
        np.ndarray
            A 1D NumPy array of shape (batch_size, 1) with losses.
        """
        logprobs_inputs = self.get_causal_probs(batch)
        return np.array([-np.nanmean(logprobs_input) for logprobs_input in logprobs_inputs])

    def generate_text(
        self,
        batch: GGUFBatch | None = None,
        num_samples: int = 1,
        max_new_tokens: int = 50,
        initial_temp: float = 1.0,
        final_temp: float | None = None,
        top_k: int = 40,
    ) -> GGUFTextBatch:
        """
        Generates text either unconditionally (from BOS) or continuing from provided prefixes.
        Supports both fixed and decaying temperature sampling.

        Parameters
        ----------
        batch : GGUFBatch or None, default=None
            If provided, must contain a "text" key with a list of prefixes (prompts).
            If None, generates unconditionally using the model's BOS token.
        num_samples : int, default=1
            If batch is None, this is the total number of samples to generate.
            If batch is provided, this is the number of continuations to generate *per prefix*.
        max_new_tokens : int, default=50
            Maximum number of newly generated tokens (excluding the prompt).
        initial_temp : float, default=1.0
            Starting temperature for sampling.
        final_temp : float | None, default=None
            Final temperature. If None or equal to initial_temp, constant temperature is used.
        top_k : int, default=40
            Top-K sampling parameter. Set to 0 to disable.

        Returns
        -------
        generated_texts : GGUFTextBatch
            The generated text continuations (excluding the provided prefixes).
        """
        if final_temp is None:
            final_temp = initial_temp

        use_decaying_temp = (final_temp is not None) and (initial_temp != final_temp)
        do_sample = (initial_temp > 0.0) or use_decaying_temp

        if use_decaying_temp:
            # We bypass llama_cpp's internal temperature divider (scaling it with 1.0 instead)
            # and adjust our logits dynamically in our custom LogitsProcessor.
            temp_to_pass = 1.0
        elif do_sample:
            temp_to_pass = initial_temp
        else:
            temp_to_pass = 0.0

        if batch is None:
            try:
                prompt = [self.llm.token_bos()]
            except (AttributeError, ValueError):
                prompt = ""
            prompts = [prompt]
        else:
            prompts = self._preprocess_batch(batch)

        generated_texts = []
        for prompt in prompts:
            for _ in range(num_samples):
                if use_decaying_temp:
                    processors = LogitsProcessorList(
                        [
                            DecayingTemperatureLogitsProcessor(
                                initial_temp=initial_temp, final_temp=final_temp, max_steps=max_new_tokens
                            )
                        ]
                    )
                else:
                    processors = None

                self.llm.reset()  # Reset KV cache states for this forward completion path

                completion = self.llm.create_completion(
                    prompt=prompt,
                    max_tokens=max_new_tokens,
                    temperature=temp_to_pass,
                    top_k=top_k,
                    logits_processor=processors,
                    echo=False,  # Excludes the prompt prefix from the output string natively
                )
                generated_texts.append(completion["choices"][0]["text"])

        return generated_texts

    def close(self) -> None:
        """
        Close the Llama.cpp instance at the end of the signal extraction process.
        """
        self.llm.close()
