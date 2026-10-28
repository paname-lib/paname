# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
Signal Extraction for LLM loaded through GGUF files.
"""

import logging
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from datasets import Dataset


try:
    from llama_cpp import (  # pyright: ignore[reportMissingImports]
        Llama,
        LogitsProcessorList,
        llama_supports_gpu_offload,
    )
except ImportError as e:
    raise ImportError(
        "`llama_cpp` is not available, install project with right extras including `--extra gguf-llm`"
    ) from e

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    CausalLogitsModelWrapper,
    FinishReasons,
    LossModelWrapper,
    TextGenerationWrapper,
    TopKCausalLogProbsWrapper,
)
from paname.signal_extraction.model_wrappers.text_generation_utils import (
    normalize_texts,
    resolve_seed_token_id,
    token_id_rows,
)
from paname.signal_extraction.model_wrappers.text_sampling import (
    DEFAULT_TEXT_SAMPLING,
    MIN_DECAY_TEMPERATURE,
    TextSamplingParameters,
)
from paname.typing import (
    RaggedArraySignalBatch,
    ScalarSignalBatch,
    TextBatch,
    TopKLogProbsSignalBatch,
)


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
        current_temp = max(current_temp, MIN_DECAY_TEMPERATURE)  # Prevent division by zero
        scores = scores / current_temp  # type: ignore
        self.step += 1
        return scores


class GGUFModelWrapper(
    TextGenerationWrapper,
    LossModelWrapper[TextBatch],
    ActualCausalLogProbsWrapper[TextBatch],
    TopKCausalLogProbsWrapper[TextBatch],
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

    last_n_tokens_size : int, default=64
        Size of the trailing window over which ``repetition_penalty`` applies.
        llama.cpp's own default; pinned so the value is explicit.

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
        last_n_tokens_size: int = 64,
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
            # llama.cpp applies repeat_penalty over a trailing window only, where HF and
            # vLLM use the full context. Pinned so the value is explicit.
            last_n_tokens_size=last_n_tokens_size,
        )

        self.encoding = encoding

    def _bos_seed_tokens(self) -> list[int]:
        """Seed prompt for unconditional generation."""
        return [resolve_seed_token_id(self.llm.token_bos(), self.llm.token_eos(), self.llm.model_path)]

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
            A batch containing a `text` key, or an `input_ids` key of token-ID
            sequences used verbatim (cf ``token_id_rows``).

        Returns
        -------

        list[list[int]]
            List of tokenized inputs.
        """
        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)

        max_length = self.llm.n_ctx() if max_length is None else max_length

        rows = token_id_rows(batch)
        if rows is not None:
            return [row[:max_length] if truncation_side == "right" else row[-max_length:] for row in rows]

        if isinstance(batch, Dataset):
            texts = batch["text"]
        elif isinstance(batch, dict):
            texts = batch.get("text", [])
        else:
            texts = batch

        if not isinstance(texts, list):
            texts = list(texts)  # useful when a Dataset is used as batch

        tokenized_prompts = []
        for text in texts:
            tokens = self.llm.tokenize(text.encode(self.encoding))
            tokens = tokens[:max_length] if truncation_side == "right" else tokens[-max_length:]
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

    def get_causal_logprobs_topk(
        self, batch: TextBatch, sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING
    ) -> TopKLogProbsSignalBatch:
        """
        Compute the top-``top_k`` next-token log probabilities at each position of each sequence in the batch.

        Truncates the inputs to the context size.

        Parameters
        ----------

        batch : TextBatch
            A batch containing a `text` column.
        sampling_parameters : TextSamplingParameters, default=DEFAULT_TEXT_SAMPLING
            The number of top tokens returned at each position is
            ``sampling_parameters.top_k``, which must be >= 1. Values exceeding
            the vocabulary size are capped at that size with a warning.

        Returns
        -------

        TopKLogProbsSignalBatch
            One (token_ids, logprobs) pair per sequence, each of shape
            ``(n_positions, min(top_k, vocab_size))``, sorted by descending logprob.
        """
        top_k = sampling_parameters.top_k
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1 (top-k only), got {top_k}.")

        vocab_size = self.llm.n_vocab()
        if top_k > vocab_size:
            logger.warning("top_k=%s exceeds vocabulary size (%s); using top_k=%s.", top_k, vocab_size, vocab_size)
            top_k = vocab_size

        batched_tokenized_prompts = self._preprocess_batch(batch)
        topk_logprobs = []

        for tokens in batched_tokenized_prompts:
            if len(tokens) <= 1:
                topk_logprobs.append(
                    (
                        np.empty((0, top_k), dtype=np.int64),
                        np.empty((0, top_k), dtype=np.float32),
                    )
                )
                continue

            self.llm.eval(tokens)

            # Causal shift: the row at position i is the distribution over token i+1,
            # so drop the last row before converting logits to logprobs.
            logits = self.llm._scores[: len(tokens) - 1]  # pylint: disable=protected-access
            # mandatory to access protected scores of llama.cpp hence pylint disable
            position_logprobs = np.asarray(self.llm.logits_to_logprobs(logits))
            # Indices of the top_k largest logprobs per row (unsorted within the group)
            topk_indices = np.argpartition(position_logprobs, -top_k, axis=1)[:, -top_k:]
            topk_values = np.take_along_axis(position_logprobs, topk_indices, axis=1)
            # Order the selected tokens by descending logprob
            order = np.argsort(-topk_values, axis=1)
            topk_indices = np.take_along_axis(topk_indices, order, axis=1)
            topk_values = np.take_along_axis(topk_values, order, axis=1)
            topk_logprobs.append((topk_indices.astype(np.int64), topk_values.astype(np.float32)))

            self.llm.reset()

        return topk_logprobs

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

    def check_sampling_parameters(self, sampling_parameters: TextSamplingParameters) -> None:
        """GGUF supports the full ``TextSamplingParameters`` space."""
        return None

    def generate_text(
        self,
        batch: TextBatch | None = None,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
    ) -> tuple[list[TextBatch], list[FinishReasons]]:
        """
        Generate text continuations.

        Parameters
        ----------
        batch : TextBatch | None
            Input text to condition on. If None, defaults to a single empty text (unconditional).
        sampling_parameters : TextSamplingParameters
            How to sample. Validated on construction; defaults to ``DEFAULT_TEXT_SAMPLING``.

        Returns
        -------
        generated_texts : list[TextBatch]
            ``batch_size`` batches, one per input text. Batch ``i`` holds the
            ``num_samples`` continuations generated for input ``i`` (layout
            ``B x num_samples``, matching :class:`AbstractPerturbator.perturbate`).
            For unconditional generation there is a single batch.
        finish_reasons : list[FinishReasons]
            One reason per generated row (input-major then sample index)
            ``finish_reasons[i * num_samples + s]`` corresponds to
            ``generated_texts[i]["text"][s]``: ``finishes_because_of_eos`` when
            llama.cpp reports ``finish_reason="stop"``, else
            ``finishes_because_of_max_tokens`` (FIX #21682).
        """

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
                            final_temp=sampling_parameters.resolved_final_temp,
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
            # `create_completion` defaults `repeat_penalty` to 1.1, and llama.cpp applies penalties
            # before the greedy argmax. Left unset, greedy decoding here would be a repetition
            # penalised greedy, unlike the other backends.
            "repeat_penalty": sampling_parameters.repetition_penalty,
        }

        # llama.cpp skips the truncation samplers entirely at temperature 0, so these are
        # sampling-only in practice.
        if sampling_parameters.do_sample:
            completion_kwargs["top_k"] = sampling_parameters.top_k
            completion_kwargs["top_p"] = sampling_parameters.top_p
            completion_kwargs["min_p"] = sampling_parameters.min_p
            completion_kwargs["typical_p"] = sampling_parameters.typical_p

        # TODO does not batch for now.
        generated_texts: list[str] = []
        finish_reasons: list[FinishReasons] = []
        for prompt_tokens in prompts:
            for sample_idx in range(sampling_parameters.num_samples):
                self.llm.reset()

                if sampling_parameters.seed is not None:
                    completion_kwargs["seed"] = sampling_parameters.seed + sample_idx

                completion = self.llm.create_completion(
                    prompt=prompt_tokens, stream=False, logits_processor=_build_logits_processor(), **completion_kwargs
                )
                if not isinstance(completion, dict):
                    raise TypeError("expected non-streaming completion for gguf.")
                generated_texts.append(completion["choices"][0]["text"])
                # llama.cpp finish_reason: "stop" (hit a stop token) or "length" (max tokens).
                finish_reason = completion["choices"][0].get("finish_reason")
                finish_reasons.append(
                    FinishReasons.finishes_because_of_eos
                    if finish_reason == "stop"
                    else FinishReasons.finishes_because_of_max_tokens
                )

        return (
            [
                {
                    "text": generated_texts[
                        i * sampling_parameters.num_samples : (i + 1) * sampling_parameters.num_samples
                    ]
                }
                for i in range(len(prompts))
            ],
            finish_reasons,
        )

    def close(self) -> None:
        """
        Close the Llama.cpp instance at then end of the signal extraction process.
        """
        self.llm.close()
