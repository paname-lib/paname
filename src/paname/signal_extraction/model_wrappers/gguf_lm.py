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
    ActualCausalLogProbsWrapper,
    CausalLogitsModelWrapper,
    LossModelWrapper,
    TextGenerationWrapper,
)
from paname.typing import RaggedArraySignalBatch, ScalarSignalBatch, TextBatch


logger = logging.getLogger(__name__)


class _DecayingTemperatureLogitsProcessor:
    """
    Custom LogitsProcessor to apply a linearly decaying temperature
    during llama.cpp text generation.

    The processor modifies logit scores by dividing them by a temperature
    that linearly decreases from ``initial_temp`` to ``final_temp`` over
    ``max_steps`` generation steps.

    Parameters
    ----------
    initial_temp : float
        Starting temperature.
    final_temp : float
        Final temperature after ``max_steps`` steps.
    max_steps : int
        Number of generation steps over which to decay.
    """

    def __init__(self, initial_temp: float, final_temp: float, max_steps: int):
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.max_steps = max_steps
        self.step = 0

    def __call__(self, input_ids: np.ndarray, scores: np.ndarray) -> np.ndarray:
        current_temp = self.initial_temp - (self.initial_temp - self.final_temp) * (self.step / self.max_steps)
        current_temp = max(current_temp, 1e-5)  # Prevent division by zero
        scores = scores / current_temp  # type: ignore
        self.step += 1
        return scores


class GGUFModelWrapper(
    TextGenerationWrapper[TextBatch],
    LossModelWrapper[TextBatch],
    ActualCausalLogProbsWrapper[TextBatch],
    CausalLogitsModelWrapper[TextBatch],
):
    """
    Signal extractor for GGUF-based language models.

    Provides access to logits, causal log-probabilities, and loss for a batch
    of input prompts using a llama.cpp backend.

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
        custom_preprocess_batch: Callable[[TextBatch], list[list[int]]] | None = None,
    ):
        self.gpu_supported = llama_supports_gpu_offload()
        if not self.gpu_supported:
            logger.warning("GPU offload not available — falling back to CPU.")

        self.custom_preprocess_batch = custom_preprocess_batch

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

    def _preprocess_batch(self, batch: TextBatch) -> list[list[int]]:
        """
        Preprocessing function that transforms a batch of texts into
        a list of tokenized input sequences.
        If text input exceeds the context size, the input sequence is truncated.
        No padding is applied to the tokenized input sequences.

        Parameters
        ----------
        batch : TextBatch
            A batch containing a `text` key.

        Returns
        -------

        list[list[int]]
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

    def get_causal_logits(self, batch: TextBatch) -> RaggedArraySignalBatch:
        """
        Standardized access to the logits. Truncates the inputs to the context size.

        Parameters
        ----------

        batch : TextBatch
            A batch containing a `text` column.

        Returns
        -------

        RaggedArraySignalBatch
            Logits of each tokenized input sequence of the batch.
        """
        tokenized_prompts = self._preprocess_batch(batch)

        output = []
        for tokens in tokenized_prompts:
            self.llm.eval(tokens)
            output.append(self.llm._scores[: len(tokens)].copy())  # pylint: disable=protected-access
            # mandatory to access protected scores of llama.cpp hence pylint disable

        return output  # for each input sequence, list of logits (self.llmm.n_vocab()) for each token

    def get_causal_logprobs(self, batch: TextBatch) -> RaggedArraySignalBatch:
        """
        Standardized access to the causal logprobs.
        Mainly used to compute perplexity. Truncates the inputs to the context size.

        Parameters
        ----------

        batch : TextBatch
            A batch containing a `text` column.

        Returns
        -------

        RaggedArraySignalBatch
            Loss for each individual sequence in the input batch.
        """

        batched_tokenized_prompts = self._preprocess_batch(batch)
        causal_logprobs = []

        for tokens in batched_tokenized_prompts:
            self.llm.eval(tokens)

            # Keep logits as a NumPy array
            logits = self.llm._scores[: len(tokens)]  # pylint: disable=protected-access
            # mandatory to access protected scores of llama.cpp hence pylint disable
            logprobs = np.asarray(self.llm.logits_to_logprobs(logits))

            # Use NumPy advanced indexing to fetch exactly the target token logprobs
            target_tokens = tokens[1:]
            seq_indices = np.arange(len(target_tokens))

            # This instantly returns a 1D array of shape [len(target_tokens)]
            tmp_causal_logprobs = logprobs[seq_indices, target_tokens]

            causal_logprobs.append(tmp_causal_logprobs.astype(float))
            self.llm.reset()

        return causal_logprobs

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
        logprobs_inputs = self.get_causal_logprobs(batch)
        return np.array([-np.nanmean(logprobs_input) for logprobs_input in logprobs_inputs])

    def generate_text(
        self,
        batch: TextBatch | None = None,
        num_samples: int = 1,
        max_new_tokens: int = 50,
        initial_temp: float = 1.0,
        final_temp: float | None = None,
        top_k: int = 40,
    ) -> list[TextBatch]:
        """
        Generate text continuations.

        Parameters
        ----------
        batch : TextBatch | None
            Input text to condition on. If None, defaults to a single empty text (unconditional).
        num_samples : int
            Number of continuations per input text.
            Must be 1 when greedy generation (initial_temp == final_temp == 0).
        max_new_tokens : int
            Maximum number of tokens to generate per continuation.
        initial_temp : float
            Sampling temperature at start.
        final_temp : float | None
            Final sampling temperature. If None, temperature stays constant at ``initial_temp``.
        top_k : int
            Top-k truncation applied when sampling. Set to 0 to disable.

        Returns
        -------
        list[TextBatch]
            ``num_samples`` batches, each the same length as ``batch["text"]``.
            Row ``i`` of every returned batch is a continuation of input ``i``,
            matching the layout of ``AbstractPerturbator.perturbate``.
        """
        # Temperature parameters
        if final_temp is None:
            final_temp = initial_temp
        use_decaying_temp = initial_temp != final_temp
        if use_decaying_temp and initial_temp <= 0:
            raise ValueError(f"initial_temp must be > 0 when decaying temperature, got {initial_temp}.")

        if initial_temp < 0 or final_temp < 0:
            raise ValueError("Both temperatures must be non-negative")

        if num_samples < 1:
            raise ValueError("num_samples must be >=1")

        do_sample = initial_temp > 0

        if use_decaying_temp:
            temp_to_pass = 1.0
        elif do_sample:
            temp_to_pass = initial_temp
        else:
            temp_to_pass = 0.0

        if num_samples > 1 and not do_sample:
            raise ValueError(
                f"num_samples must be 1 for greedy decoding (initial_temp=final_temp=0), got {num_samples}."
            )

        # Setup prompts: when batch is None, unconditional generation from empty string
        if batch is None:
            batch = {"text": [""]}

        prompts = self._preprocess_batch(batch)

        generated_texts: list[str] = []
        for prompt_tokens in prompts:
            for _ in range(num_samples):
                self.llm.reset()

                if use_decaying_temp:
                    logits_processors = LogitsProcessorList(
                        [
                            _DecayingTemperatureLogitsProcessor(
                                initial_temp=initial_temp, final_temp=final_temp, max_steps=max_new_tokens
                            )
                        ]
                    )
                else:
                    logits_processors = None

                completion = self.llm.create_completion(
                    prompt=prompt_tokens,
                    max_tokens=max_new_tokens,
                    temperature=temp_to_pass,
                    top_k=top_k,
                    top_p=1.0,
                    min_p=0.0,
                    typical_p=1.0,
                    repeat_penalty=1.0,
                    logits_processor=logits_processors,
                    echo=False,  # Exclude the prompt prefix from the output
                )
                generated_texts.append(completion["choices"][0]["text"])

        return [{"text": generated_texts[j::num_samples]} for j in range(num_samples)]

    def close(self) -> None:
        """
        Close the Llama.cpp instance at then end of the signal extraction process.
        """
        self.llm.close()
