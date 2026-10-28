# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for vLLM instantiated language models."""

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, TypeAlias, cast

import numpy as np
from datasets import Dataset


try:
    from vllm import LLM, SamplingParams  # pyright: ignore[reportMissingImports]
    from vllm.inputs import TokensPrompt  # pyright: ignore[reportMissingImports]
except ImportError as e:
    raise ImportError(
        "`vllm` is not available, install project with with right extras including `--extra vllm-llm` "
        "(note that this inference backend is not -yet- available and incompatible with 'mac' and 'cpu')"
    ) from e

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    FinishReasons,
    LossModelWrapper,
    TextGenerationWrapper,
    TopKCausalLogProbsWrapper,
)
from paname.signal_extraction.model_wrappers.text_generation_utils import (
    is_token_id_row,
    normalize_texts,
    resolve_seed_token_id,
    token_id_rows,
)
from paname.signal_extraction.model_wrappers.text_sampling import DEFAULT_TEXT_SAMPLING, TextSamplingParameters
from paname.typing import (
    RaggedArraySignalBatch,
    ScalarSignalBatch,
    TextBatch,
    TopKLogProbsSequence,
    TopKLogProbsSignalBatch,
)


logger = logging.getLogger(name="paname")

PromptBatch: TypeAlias = list[TokensPrompt] | list[str]


class VllmModelWrapper(
    TextGenerationWrapper,
    ActualCausalLogProbsWrapper[TextBatch],
    TopKCausalLogProbsWrapper[TextBatch],
    LossModelWrapper[TextBatch],
):
    """
    Signal extractor for vLLM instantiated language models with safetensors weights.
    Extracts causal logprobs, top-k causal logprobs and loss on a given batch of prompts.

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

    Notes
    -----
    Prompts are tokenized once, and passed to vLLM as token ids (``TokensPrompt``).
    Special tokens are added **before** truncation.
    """

    def __init__(
        self,
        model_path: str,
        model_max_length: int,
        tokenizer_name: str | None = None,
        gpu_memory_utilization: float = 0.7,
        custom_preprocess_batch: Callable[[TextBatch], list[str] | list[list[int]]] | None = None,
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

    @staticmethod
    def _extract_texts(batch: TextBatch) -> list[str]:
        """
        Get the ``text`` column out of a TextBatch and normalize empty strings.

        Parameters
        ----------
        batch : TextBatch
            Input data, either a ``datasets.Dataset``, a mapping with a ``text`` key, or a
            plain sequence of strings.

        Returns
        -------
        list[str]
            One non-empty string per sample (empty strings become a single space, which
            keeps the prompt tokenizable).
        """
        if isinstance(batch, Dataset):
            texts = batch["text"]
        elif isinstance(batch, dict):
            texts = batch.get("text", [])
        else:
            texts = batch

        return [str(e) if str(e) != "" else " " for e in texts]

    def _tokenize_batch(
        self,
        texts: list[str],
        max_length: int | None = None,
        truncation_side: Literal["right", "left"] = "right",
    ) -> list[list[int]]:
        """
        Tokenize texts and truncate at the token level.

        Special tokens are added first, then the sequence is truncated.
        Thus, an over-long prompt that is left-truncated drops its BOS token (same
        behaviour in HF/GGUF).

        Parameters
        ----------
        texts : list[str]
            Already normalized input texts.
        max_length : int | None, default=None
            Token budget for the prompt. Defaults to the full context minus two tokens
            (one for the token to be generated, one of slack).
        truncation_side : {"right", "left"}, default="right"
            Which end of an over-long prompt to drop. Generation uses ``"left"`` so the
            continuation starts from the end of the text.

        Returns
        -------
        list[list[int]]
            One list of token ids per sample.
        """
        encodings = self.tokenizer(texts, add_special_tokens=True)
        token_ids: list[list[int]] = [list(ids) for ids in encodings["input_ids"]]  # type: ignore[index]
        return self._truncate(token_ids, max_length=max_length, truncation_side=truncation_side)

    def _truncate(
        self,
        token_ids: list[list[int]],
        max_length: int | None = None,
        truncation_side: Literal["right", "left"] = "right",
    ) -> list[list[int]]:
        """Truncate token-ID prompts to the context budget, cf ``_tokenize_batch``."""
        if self.handling_long_prompts != "truncation_w_tokenizer":
            return token_ids

        if max_length is None:
            # removing two tokens : one for the generated token, one of slack
            max_length = self.model_max_length - 2
        max_length = max(1, max_length)

        if truncation_side == "left":
            return [ids[-max_length:] for ids in token_ids]
        return [ids[:max_length] for ids in token_ids]

    def _preprocess_batch(
        self,
        batch: TextBatch,
        max_length: int | None = None,
        truncation_side: Literal["right", "left"] = "right",
    ) -> PromptBatch:
        """
        Convert a batch of inputs into prompts consumable by vLLM, truncated to the
        maximum context length.

        The default path returns ``TokensPrompt`` objects built from our own tokenizer
        output. Passing token ids avoids a decode/re-encode round-trip: vLLM consumes the
        exact ids we truncated, so nothing drifts between what we measured and what the
        engine runs. A user-supplied ``custom_preprocess_batch`` may return either text
        (vLLM tokenizes it with its own defaults) or token-ID sequences, which the engine
        consumes verbatim as ``TokensPrompt``; as on the GGUF hook path, the hook owns
        any truncation.

        Parameters
        ----------
        batch : TextBatch
            Input data: a ``text`` column, or an ``input_ids`` column of token-ID
            sequences used verbatim (cf ``token_id_rows``).
        max_length : int | None, default=None
            Token budget for the prompt. Defaults to the full context minus two tokens.
        truncation_side : {"right", "left"}, default="right"
            Which end of an over-long prompt to drop. Generation uses ``"left"`` so the
            continuation starts from the end of the text.

        Returns
        -------
        PromptBatch
            A list of ``TokensPrompt`` (also when ``custom_preprocess_batch`` returns
            token-ID sequences), or a list of strings when the hook returns text.
        """
        if self.custom_preprocess_batch:
            processed = self.custom_preprocess_batch(batch)
            if processed and is_token_id_row(processed[0]):
                return [TokensPrompt(prompt_token_ids=list(map(int, ids))) for ids in processed]
            return cast("list[str]", processed)

        rows = token_id_rows(batch)
        if rows is not None:
            token_ids = self._truncate(rows, max_length=max_length, truncation_side=truncation_side)
        else:
            texts = self._extract_texts(batch)
            token_ids = self._tokenize_batch(texts, max_length=max_length, truncation_side=truncation_side)

        return [TokensPrompt(prompt_token_ids=ids) for ids in token_ids]

    def _bos_seed_tokens(self) -> TokensPrompt:
        """Seed prompt for unconditional generation."""
        token_id = resolve_seed_token_id(
            self.tokenizer.bos_token_id, self.tokenizer.eos_token_id, self.tokenizer.__class__.__name__
        )
        return TokensPrompt(prompt_token_ids=[token_id])

    def _query_logprobs_inputs(self, prompts: PromptBatch, temperature=1.0) -> list[list[float]]:
        """
        Get the logprobs of all the predicted token for each input token.

        Parameters
        ----------

        prompts : PromptBatch
            The list of prompts, as token prompts or (custom preprocessing only) strings.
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
                    for token_id, lp in zip(output.prompt_token_ids[1:], output.prompt_logprobs[1:], strict=True):
                        if lp is not None and token_id in lp:
                            current_logprobs.append(lp[token_id].logprob)

                logprobs_list.append(current_logprobs)
            else:
                logprobs_list.append([])

        return logprobs_list

    @staticmethod
    def _parse_prompt_logprobs(
        prompt_token_ids: list[int] | None,
        prompt_logprobs: Sequence[Mapping[int, Any] | None] | None,
        top_k: int,
    ) -> TopKLogProbsSequence:
        """
        Reduce vLLM's raw per-prompt-token logprobs to a (token_ids, logprobs) pair.

        The first prompt position has no context and is reported as ``None`` by vLLM,
        so the returned arrays hold one row per *predictable* position
        (``len(prompt_token_ids) - 1``).

        Parameters
        ----------

        prompt_token_ids : list[int] or None
            Token ids of the processed prompt, as reported by vLLM.
        prompt_logprobs : Sequence[Mapping[int, Any] | None] or None
            Per-position logprobs as returned by vLLM (either a plain list or vLLM's
            ``FlatLogprobs`` sequence): at each position a dict
            mapping token id to a ``Logprob``-like object exposing ``logprob`` and
            ``rank``.
        top_k : int
            Number of top tokens to keep at each position.

        Returns
        -------

        TopKLogProbsSequence
            (token_ids, logprobs), each of shape ``(n_positions, top_k)``,
            sorted by descending logprob.

        Raises
        ------

        RuntimeError
            If a position carries fewer than ``top_k`` logprobs.
        """
        if prompt_token_ids is None or prompt_logprobs is None:
            return (
                np.empty((0, top_k), dtype=np.int64),
                np.empty((0, top_k), dtype=np.float32),
            )

        n_positions = len(prompt_token_ids) - 1
        token_ids = np.empty((n_positions, top_k), dtype=np.int64)
        logprobs = np.empty((n_positions, top_k), dtype=np.float32)

        for pos in range(1, len(prompt_token_ids)):
            position_logprobs = prompt_logprobs[pos]
            if not position_logprobs:
                raise RuntimeError(f"vLLM returned no logprobs at prompt position {pos}.")
            ranked = sorted(position_logprobs.items(), key=lambda item: item[1].rank)[:top_k]
            if len(ranked) < top_k:
                raise RuntimeError(
                    f"vLLM returned {len(ranked)} logprobs at prompt position {pos}, expected at least {top_k}."
                )
            token_ids[pos - 1] = [token_id for token_id, _ in ranked]
            logprobs[pos - 1] = [logprob.logprob for _, logprob in ranked]

        return token_ids, logprobs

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

    def get_causal_logprobs(self, batch: TextBatch) -> RaggedArraySignalBatch:
        """
        Compute the causal logprobs for each input sequence of the batch

        Parameters
        ----------
        batch : TextBatch
            A batch containing a `text` column.

        Returns
        -------
        RaggedArraySignalBatch
            A list of 1D NumPy arrays of length equal to the token number in the given str
        """
        logprobs_inputs = self._query_logprobs_inputs(self._preprocess_batch(batch))

        return [np.array(logprob, dtype=float) for logprob in logprobs_inputs]

    def get_causal_logprobs_topk(
        self, batch: TextBatch, sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING
    ) -> TopKLogProbsSignalBatch:
        """
        Compute the top-``top_k`` next-token log probabilities at each position of each input sequence of the batch.

        Parameters
        ----------

        batch : TextBatch
            A batch containing a `text` column.
        sampling_parameters : TextSamplingParameters, default=DEFAULT_TEXT_SAMPLING
            The number of top tokens returned at each position is
            ``sampling_parameters.top_k``, which must be >= 1.

        Returns
        -------

        TopKLogProbsSignalBatch
            One (token_ids, logprobs) pair per sequence, each of shape
            ``(n_positions, top_k)``, sorted by descending logprob.
        """
        top_k = sampling_parameters.top_k
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1 (top-k only), got {top_k}.")

        max_tokens = 1  # minimal number of tokens to properly generate with vllm
        params = SamplingParams(max_tokens=max_tokens, prompt_logprobs=top_k, temperature=1.0)
        outputs = self.llm.generate(self._preprocess_batch(batch), params)

        return [
            self._parse_prompt_logprobs(output.prompt_token_ids, output.prompt_logprobs, top_k) for output in outputs
        ]

    def check_sampling_parameters(self, sampling_parameters: TextSamplingParameters) -> None:
        if sampling_parameters.use_decaying_temp:
            raise NotImplementedError(
                "Decaying temperature is not supported in the vLLM wrapper "
                "due to engine-level batch-sampling constraints."
            )
        if sampling_parameters.typical_p != 1.0:
            raise NotImplementedError("vLLM SamplingParams has no `typical_p` equivalent.")

    def generate_text(
        self,
        batch: TextBatch | None = None,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
    ) -> tuple[list[TextBatch], list[FinishReasons]]:
        """
        Generates text either unconditionally (from BOS) or continuing from provided prefixes.
        Supports fixed temperature sampling only: decaying temperature and typical-p raise
        ``NotImplementedError`` here, unlike the HF and GGUF wrappers.

        Parameters
        ----------
        batch : TextBatch or None, default=None
            If provided, must contain a "text" key with a list of prefixes (prompts).
            If None, generates unconditionally using the model's BOS token.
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
            ``generated_texts[i]["text"][s]``: ``finishes_because_of_eos`` when vLLM
            reports finish_reason="stop", else ``finishes_because_of_max_tokens``.
        """

        self.check_sampling_parameters(sampling_parameters)

        ## 1. Preprocess of input ------------------
        texts, unconditional_generation = normalize_texts(batch)
        prompts: PromptBatch
        if unconditional_generation:
            prompts = [self._bos_seed_tokens()]
        else:
            # Truncate left to keep tail, with enough token space to to the generation
            max_prompt_length = max(1, self.model_max_length - sampling_parameters.max_new_tokens)
            prompts = self._preprocess_batch(
                {"text": texts},
                max_length=max_prompt_length,
                truncation_side="left",
            )

        ## 2. Sampling parameters (backend specific)
        sampling_kwargs = {
            "n": sampling_parameters.num_samples,
            "max_tokens": sampling_parameters.max_new_tokens,
            "temperature": sampling_parameters.backend_temperature,
            "repetition_penalty": sampling_parameters.repetition_penalty,
        }

        if sampling_parameters.do_sample:
            sampling_kwargs["top_k"] = sampling_parameters.top_k if sampling_parameters.top_k > 0 else -1
            sampling_kwargs["top_p"] = sampling_parameters.top_p
            sampling_kwargs["min_p"] = sampling_parameters.min_p
            if sampling_parameters.seed is not None:
                sampling_kwargs["seed"] = sampling_parameters.seed

        params = SamplingParams(**sampling_kwargs)

        ## 3. Run generation (vLLM returns outputs in prompt order, and completions in sample order)
        outputs = self.llm.generate(prompts, params)

        generated_texts: list[str] = []
        finish_reasons: list[FinishReasons] = []
        for output in outputs:
            for completion in output.outputs:
                generated_texts.append(completion.text)
                # vLLM CompletionOutput.finish_reason: "stop" or "length".
                finish_reason = getattr(completion, "finish_reason", None)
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
