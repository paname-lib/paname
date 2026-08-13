# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for vLLM instantiated language models."""

import logging
from collections.abc import Callable

import numpy as np
from datasets import Dataset


try:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
except ImportError as e:
    raise ImportError(
        "`vllm` is not available, install project with with right extras including `--extra vllm-llm` "
        "(note that this inference backend is not -yet- available and incompatible with 'mac' and 'cpu')"
    ) from e

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    LossModelWrapper,
    TextGenerationWrapper,
)
from paname.signal_extraction.model_wrappers.text_generation_utils import (
    normalize_texts,
    resolve_text_sampling_parameters,
)
from paname.typing import RaggedArraySignalBatch, ScalarSignalBatch, TextBatch


logger = logging.getLogger(name="paname")


class VllmModelWrapper(
    TextGenerationWrapper,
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

    def _bos_seed_tokens(self) -> TokensPrompt:
        """Seed prompt for unconditional generation.
        vLLM rejects empty prompts, requires instead a BOS token.
        """
        token_id = self.tokenizer.bos_token_id
        if token_id is None:
            token_id = self.tokenizer.eos_token_id
        if token_id is None:
            raise ValueError(
                f"Tokenizer {self.tokenizer.__class__.__name__} has neither a BOS nor an EOS token; "
                "unconditional generation is not possible with this model."
            )
        return TokensPrompt(prompt_token_ids=[token_id])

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

    def get_all_logprobs(self, batch: TextBatch) -> None:
        """
        Not implemented as no downstream use for all logprobs/logits at once.
        Prefer causalprobs wrapper if prob of actual outputed token is enough for downstream tasks.
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented yet.")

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
        Generates text either unconditionally (from BOS) or continuing from provided prefixes.
        Supports fixed temperature sampling.

        Parameters
        ----------
        batch : TextBatch or None, default=None
            If provided, must contain a "text" key with a list of prefixes (prompts).
            If None, generates unconditionally using the model's BOS token.
        num_samples : int, default=1
            If batch is None, this is the total number of continuations to generate.
            If batch is provided, this is the number of continuations to generate *per prefix*.
        max_new_tokens : int, default=50
            Maximum number of newly generated tokens (excluding the prompt).
        initial_temp : float, default=1.0
            Starting temperature for sampling.
        final_temp : float | None, default=None
            Final temperature. Decaying temperature is not supported in the vLLM wrapper.
        top_k : int, default=40
            Top-K sampling parameter. Set to 0 to disable.

        Returns
        -------
        generated_texts : list[TextBatch]
            The generated text continuations (excluding the provided prefixes), (num_samples, num_text_inputs).
        """

        # Shared between backends (to the extent of possible)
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

        if sampling_parameters.use_decaying_temp:
            raise NotImplementedError(
                "Decaying temperature is not supported in the vLLM wrapper "
                "due to engine-level batch-sampling constraints."
            )
        if sampling_parameters.typical_p != 1.0:
            raise NotImplementedError("vLLM SamplingParams has no `typical_p` equivalent.")

        ## 1. Preprocess of input ------------------
        texts, unconditional_generation = normalize_texts(batch)
        prompts: list[str] | list[TokensPrompt]
        if unconditional_generation:
            prompts = [self._bos_seed_tokens()]
        else:
            prompts = self._preprocess_batch({"text": texts})

        ## 2. Sampling parameters (backend specific)
        sampling_kwargs = {
            "n": sampling_parameters.num_samples,
            "max_tokens": sampling_parameters.max_new_tokens,
            "temperature": sampling_parameters.backend_temperature,
        }

        if sampling_parameters.do_sample:
            sampling_kwargs["top_k"] = sampling_parameters.top_k if sampling_parameters.top_k > 0 else -1
            sampling_kwargs["top_p"] = sampling_parameters.top_p
            sampling_kwargs["min_p"] = sampling_parameters.min_p
            sampling_kwargs["repetition_penalty"] = sampling_parameters.repetition_penalty
            if sampling_parameters.seed is not None:
                sampling_kwargs["seed"] = sampling_parameters.seed

        params = SamplingParams(**sampling_kwargs)

        ## 3. Run generation (vLLM returns outputs in prompt order, and completions in sample order)
        outputs = self.llm.generate(prompts, params)

        generated_texts: list[str] = []
        for output in outputs:
            for completion in output.outputs:
                generated_texts.append(completion.text)

        return [
            {"text": generated_texts[j :: sampling_parameters.num_samples]}
            for j in range(sampling_parameters.num_samples)
        ]
