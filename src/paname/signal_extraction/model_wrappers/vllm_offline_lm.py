# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for vLLM instantiated language models."""

import logging
import math
from collections.abc import Callable, Sequence
from typing import Protocol

import numpy as np
from datasets import Dataset


try:
    from vllm import LLM, SamplingParams
except ImportError as e:
    raise ImportError(
        "`vllm` is not available, install project with with right extras including `--extra vllm-llm` "
        "(note that this inference backend is not -yet- available and incompatible with 'mac' and 'cpu')"
    ) from e

from paname.signal_extraction.model_wrappers.base import ActualCausalLogProbsWrapper, LossModelWrapper
from paname.typing import RaggedArraySignalBatch, ScalarSignalBatch, TextBatch


logger = logging.getLogger(name="paname")


def _logsumexp(values: Sequence[float]) -> float:
    """Compute a numerically stable log-sum-exp over a non-empty sequence."""
    maximum = max(values)
    return maximum + math.log(sum(math.exp(value - maximum) for value in values))


class _LogprobLike(Protocol):
    """Structural type for vllm ``Logprob`` objects: only the ``logprob`` field is used."""

    logprob: float


def _candidate_logprobs(position_logprobs: dict[int, _LogprobLike]) -> dict[int, float]:
    """Extract the raw log-probability of each candidate token of one prompt position."""
    return {candidate_id: logprob.logprob for candidate_id, logprob in position_logprobs.items()}


class VllmModelWrapper(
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

    def _query_token_logprobs_and_top_logprobs(
        self, prompts: list[str], top_k: int = 1
    ) -> list[tuple[list[float | None], list[dict[int, float] | None]]]:
        """Get the log-probability of each actual prompt token and the top-k candidate log-probabilities.

        Note that vLLM adds the actual token to the echoed top-k of a position
        when it is not one of them, so a position dict holds up to ``top_k + 1``
        entries.

        Parameters
        ----------
        prompts : list[str]
            The list of prompts.
        top_k : int, optional
            Number of highest-probability candidate tokens to return for each
            token position (the top-k count of the ``prompt_logprobs`` parameter).

        Returns
        -------
        list[tuple[list[float | None], list[dict[int, float] | None]]]
            One ``(token_logprobs, top_logprobs)`` tuple per prompt, where:

            - ``token_logprobs``: log-probability assigned by the model to each
              input token at its position in the prompt. It has the same length
              as the prompt, and its first entry is ``None`` because the first
              token is not conditioned on any previous token. An entry is
              ``None`` when the actual token was not echoed for that position.
            - ``top_logprobs``: for every token position, a mapping of the up to
              ``top_k`` candidate token ids to their log-probabilities (plus the
              actual token id when it is not among them). It has the same length
              as ``token_logprobs``, and its first entry is ``None`` because the
              first token is not conditioned on any previous token.
        """
        max_tokens = 1  # minimal number of tokens to properly generate with vllm
        params = SamplingParams(max_tokens=max_tokens, prompt_logprobs=top_k)
        outputs = self.llm.generate(prompts, params)

        result: list[tuple[list[float | None], list[dict[int, float] | None]]] = []
        for output in outputs:
            token_logprobs: list[float | None] = []
            top_logprobs: list[dict[int, float] | None] = []
            prompt_logprobs = output.prompt_logprobs or [None] * len(output.prompt_token_ids)
            for token_id, position_logprobs in zip(output.prompt_token_ids, prompt_logprobs):
                if position_logprobs is None:
                    token_logprobs.append(None)
                    top_logprobs.append(None)
                    continue
                top_logprobs.append(_candidate_logprobs(position_logprobs))
                token_logprobs.append(position_logprobs[token_id].logprob if token_id in position_logprobs else None)
            result.append((token_logprobs, top_logprobs))
        return result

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
        logprobs_inputs = self._query_token_logprobs_and_top_logprobs(self._preprocess_batch(batch))
        return np.array(
            [
                -np.nanmean([logprob for logprob in token_logprobs[1:] if logprob is not None])
                for token_logprobs, _ in logprobs_inputs
            ]
        )

    def get_causal_logprobs(
        self,
        batch: TextBatch,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> RaggedArraySignalBatch:
        """
        Compute the causal logprobs for each input sequence of the batch

        With the default parameters this is the plain greedy signal: the raw
        log-probability of each input token. When a sampling policy is
        requested, each per-position distribution is re-scored over the
        candidate tokens echoed by the backend, tempered by ``temperature``
        and renormalized over them. A token outside the echoed ``top_k``
        candidates yields ``-inf``. The renormalization is over the echoed
        candidate set, which approximates the full-vocabulary distribution
        when ``top_k`` is small.

        Parameters
        ----------
        batch : TextBatch
            A batch containing a `text` column.
        temperature : float, default=1.0
            Strictly positive temperature applied to the per-position
            distribution.
        top_k : int or None, default=None
            If set, re-score each per-position distribution over the ``top_k``
            candidate tokens echoed by the backend. Mutually exclusive with
            ``top_p``.
        top_p : float or None, default=None
            Unsupported by this backend: only per-position top-k
            log-probabilities are available.

        Returns
        -------
        RaggedArraySignalBatch
            A list of 1D NumPy arrays of length equal to the token number in the given str

        Raises
        ------
        ValueError
            If ``top_k`` and ``top_p`` are both set, or if ``temperature`` is
            not strictly positive.
        NotImplementedError
            If ``top_p`` is set.
        """
        if top_k is not None and top_p is not None:
            raise ValueError("top_k and top_p are mutually exclusive.")
        if temperature <= 0:
            raise ValueError("temperature must be strictly positive.")
        if top_p is not None:
            raise NotImplementedError(
                "Top-p sampling is not supported by the vLLM offline backend: "
                "only per-position top-k log-probabilities are available."
            )

        logprobs_inputs = self._query_token_logprobs_and_top_logprobs(self._preprocess_batch(batch), top_k=top_k or 1)

        if temperature == 1.0 and top_k is None:
            return [
                np.array([logprob for logprob in token_logprobs[1:] if logprob is not None], dtype=float)
                for token_logprobs, _ in logprobs_inputs
            ]

        candidate_count = top_k or 1
        results = []
        for token_logprobs, top_logprobs in logprobs_inputs:
            per_position_logprobs = []
            for actual_logprob, candidates in zip(token_logprobs[1:], top_logprobs[1:]):
                if actual_logprob is None or candidates is None or not candidates:
                    per_position_logprobs.append(float("-inf"))
                    continue
                # vLLM adds the actual token to the echoed top-k when it is not
                # one of them: the k-th largest entry marks the last true top-k.
                ranked_logprobs = sorted(candidates.values(), reverse=True)
                top_k_cutoff = ranked_logprobs[min(candidate_count, len(ranked_logprobs)) - 1]
                if actual_logprob < top_k_cutoff - 1e-7:
                    per_position_logprobs.append(float("-inf"))
                    continue
                scaled_logprobs = [candidate_logprob / temperature for candidate_logprob in candidates.values()]
                per_position_logprobs.append(actual_logprob / temperature - _logsumexp(scaled_logprobs))
            results.append(np.array(per_position_logprobs, dtype=float))
        return results

    def get_all_logprobs(self, batch: TextBatch) -> None:
        """
        Not implemented as no downstream use for all logprobs/logits at once.
        Prefer causalprobs wrapper if prob of actual outputed token is enough for downstream tasks.
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented yet.")
