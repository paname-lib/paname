# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
Signal Extraction for LLM loaded through GGUF files.
"""

import logging
from collections.abc import Callable
from typing import Any

import numpy as np
from datasets import Dataset

from paname.signal_extraction.model_wrappers.text_generation_utils import (
    normalize_texts,
    resolve_text_sampling_parameters,
)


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
        current_temp = max(current_temp, 1e-2)  # Prevent division by zero
        scores = scores / current_temp  # type: ignore
        self.step += 1
        return scores


class GGUFModelWrapper(
    TextGenerationWrapper,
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

    def _bos_seed_tokens(self) -> list[int]:
        """Seed prompt for unconditional generation.
        llama.cpp rejects empty prompts, requires instead a BOS token.

        Raises
        ------
        ValueError
            If the model vocabulary has neither a BOS nor an EOS token.
        """
        for token_id in (self.llm.token_bos(), self.llm.token_eos()):
            if token_id is not None and token_id >= 0:
                return [token_id]

        raise ValueError(f"Tokenizer {self.llm.model_path} has neither a BOS nor an EOS token.")

    def _preprocess_batch(
        self, batch: TextBatch, max_length: int | None = None, truncation_side: Literal["right", "left"] = "right"
    ) -> list[list[int]]:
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

        max_length = self.llm.n_ctx() if max_length is None else max_length

        tokenized_prompts = []
        for text in texts:
            tokens = self.llm.tokenize(text.encode(self.encoding))
            if truncation_side == "right":
                tokens = tokens[:max_length]
            else:
                tokens = tokens[-max_length:]
            tokenized_prompts.append(tokens)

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
        top_p: float = 1.0,
        min_p: float = 0.0,
        typical_p: float = 1.0,
        repetition_penalty: float = 1.0,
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

        sampling_parameters = resolve_text_sampling_parameters(
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
            initial_temp=initial_temp,
            final_temp=final_temp,
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            typical_p=typical_p,
            repetition_penalty=repetition_penalty,
        )

        ## 1. Preprocess (pad, truncation) of input ------------------
        texts, unconditional_generation = normalize_texts(batch)
        if unconditional_generation:
            prompts = [self._bos_seed_tokens()]
        else:
            max_prompt_length = max(1, self.llm.n_ctx() - sampling_parameters.max_new_tokens)
            prompts = self._preprocess_batch(
                {"text": texts},
                max_length=max_prompt_length,
                truncation_side="left",
            )

        ## 2. Sampling parameters (backend specific)

        def _build_logits_processor() -> LogitsProcessorList | None:
            """Build a new logit processor per sequence as the decay schedule is stateful"""

            if sampling_parameters.use_decaying_temp:
                logits_processors = LogitsProcessorList(
                    [
                        _DecayingTemperatureLogitsProcessor(
                            initial_temp=sampling_parameters.initial_temp,
                            final_temp=sampling_parameters.final_temp,
                            max_steps=sampling_parameters.max_new_tokens,
                        )
                    ]
                )
            else:
                logits_processors = None
            return logits_processors

        ## 3. Run generation and truncate to keep only generated part

        completion_kwargs: dict[str, Any] = {
            "max_tokens": sampling_parameters.max_new_tokens,
            "temperature": sampling_parameters.backend_temperature,
            "echo": False,  # Exclude the prompt prefix from the output
        }

        if sampling_parameters.do_sample:
            completion_kwargs["top_k"] = sampling_parameters.top_k
            completion_kwargs["top_p"] = sampling_parameters.top_p
            completion_kwargs["min_p"] = sampling_parameters.min_p
            completion_kwargs["typical_p"] = sampling_parameters.typical_p
            completion_kwargs["repeat_penalty"] = sampling_parameters.repetition_penalty

        # TODO does not batch for now.
        generated_texts: list[str] = []
        for prompt_tokens in prompts:
            for sample_idx in range(sampling_parameters.num_samples):
                self.llm.reset()

                if sampling_parameters.seed is not None:
                    completion_kwargs["seed"] = sampling_parameters.seed + sample_idx

                completion = self.llm.create_completion(
                    prompt=prompt_tokens, logits_processor=_build_logits_processor(), **completion_kwargs
                )
                generated_texts.append(completion["choices"][0]["text"])

        return [
            {"text": generated_texts[j :: sampling_parameters.num_samples]}
            for j in range(sampling_parameters.num_samples)
        ]

    def close(self) -> None:
        """
        Close the Llama.cpp instance at then end of the signal extraction process.
        """
        self.llm.close()
