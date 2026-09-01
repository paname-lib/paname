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
    from llama_cpp import Llama, llama_supports_gpu_offload
except ImportError as e:
    raise ImportError(
        "`llama_cpp` is not available, install project with right extras including `--extra gguf-llm`"
    ) from e

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    CausalLogitsModelWrapper,
    LossModelWrapper,
)
from paname.typing import RaggedArraySignalBatch, ScalarSignalBatch, TextBatch


logger = logging.getLogger(__name__)


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Compute a numerically stable softmax along the given axis.

    Parameters
    ----------
    logits : np.ndarray
        Input logits.
    axis : int, default=-1
        Axis along which the softmax is computed.

    Returns
    -------
    np.ndarray
        Probabilities of the same shape as ``logits``.
    """
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_shifted = np.exp(shifted)
    return exp_shifted / np.sum(exp_shifted, axis=axis, keepdims=True)


class GGUFModelWrapper(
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
            self.llm.reset()

        return output  # for each input sequence, list of logits (self.llmm.n_vocab()) for each token

    def get_causal_logprobs(
        self,
        batch: TextBatch,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> RaggedArraySignalBatch:
        """
        Standardized access to the causal logprobs.
        Mainly used to compute perplexity. Truncates the inputs to the context size.

        With the default parameters this is the plain greedy signal: the log
        probability of each token under the unmodified model distribution.
        When a sampling policy is requested, the per-position distribution is
        first tempered by ``temperature``, truncated by top-k or nucleus
        (``top_p``), and renormalized, and the log probability is computed
        within that distribution. A token excluded by the policy yields ``-inf``.

        Parameters
        ----------

        batch : TextBatch
            A batch containing a `text` column.
        temperature : float, default=1.0
            Strictly positive temperature applied to the per-position
            distribution.
        top_k : int or None, default=None
            If set, keep only the ``top_k`` highest-log-probability tokens at
            each position and renormalize the distribution over them.
            Mutually exclusive with ``top_p``.
        top_p : float or None, default=None
            If set, keep the nucleus of tokens whose cumulative probability
            reaches ``top_p`` at each position and renormalize the
            distribution over them. Mutually exclusive with ``top_k``.

        Returns
        -------

        RaggedArraySignalBatch
            Loss for each individual sequence in the input batch.

        Raises
        ------
        ValueError
            If ``top_k`` and ``top_p`` are both set, or if ``temperature`` is
            not strictly positive.
        """
        if top_k is not None and top_p is not None:
            raise ValueError("top_k and top_p are mutually exclusive.")
        if temperature <= 0:
            raise ValueError("temperature must be strictly positive.")
        policy_active = (temperature != 1.0) or (top_k is not None) or (top_p is not None)

        batched_tokenized_prompts = self._preprocess_batch(batch)
        causal_logprobs = []

        for tokens in batched_tokenized_prompts:
            self.llm.eval(tokens)

            # Keep logits as a NumPy array
            logits = self.llm._scores[: len(tokens)]  # pylint: disable=protected-access
            # mandatory to access protected scores of llama.cpp hence pylint disable
            target_tokens = tokens[1:]

            if policy_active:
                # Position i predicts token i+1, so only the first
                # len(tokens) - 1 causal rows are needed.
                tmp_causal_logprobs = self._sampling_policy_logprobs(
                    logits[:-1], np.asarray(target_tokens), temperature, top_k, top_p
                )
            else:
                logprobs = np.asarray(self.llm.logits_to_logprobs(logits))

                # Use NumPy advanced indexing to fetch exactly the target token logprobs
                seq_indices = np.arange(len(target_tokens))

                # This instantly returns a 1D array of shape [len(target_tokens)]
                tmp_causal_logprobs = logprobs[seq_indices, target_tokens]

            causal_logprobs.append(tmp_causal_logprobs.astype(float))
            self.llm.reset()

        return causal_logprobs

    @staticmethod
    def _sampling_policy_logprobs(
        logits: np.ndarray,
        target_tokens: np.ndarray,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
    ) -> np.ndarray:
        """Gather per-token log-probabilities under a tempered, truncated and renormalized distribution.

        Mirrors the sampling policy applied by the HuggingFace backend,
        computed with NumPy over the raw per-position logits.

        Parameters
        ----------
        logits : np.ndarray
            Causal logits of shape ``(positions, vocab)``; row ``i`` scores the
            token following position ``i``.
        target_tokens : np.ndarray
            Actual target token ids of shape ``(positions,)``.
        temperature : float
            Strictly positive temperature applied to the logits.
        top_k : int or None
            If set, keep only the ``top_k`` most likely tokens at each position.
        top_p : float or None
            If set, keep the nucleus of tokens whose cumulative probability reaches ``top_p``.

        Returns
        -------
        np.ndarray
            Log-probability of each actual token, of shape ``(positions,)``;
            ``-inf`` where a token is not among the kept candidates.
        """
        scaled = logits / temperature
        if top_k is not None:
            num_candidates = min(top_k, scaled.shape[-1])
            keep_indices = np.argpartition(-scaled, num_candidates - 1, axis=-1)[:, :num_candidates]
            keep = np.zeros(scaled.shape, dtype=bool)
            np.put_along_axis(keep, keep_indices, True, axis=-1)
            scaled[~keep] = float("-inf")
        elif top_p is not None:
            sorted_indices = np.argsort(-scaled, axis=-1)
            sorted_scaled = np.take_along_axis(scaled, sorted_indices, axis=-1)
            sorted_probs = _softmax(sorted_scaled, axis=-1)
            sorted_tokens_to_remove = (np.cumsum(sorted_probs, axis=-1, dtype=np.float64) - sorted_probs) >= top_p
            tokens_to_remove = np.zeros(scaled.shape, dtype=bool)
            np.put_along_axis(tokens_to_remove, sorted_indices, sorted_tokens_to_remove, axis=-1)
            scaled[tokens_to_remove] = float("-inf")
        renormalized = scaled - np.logaddexp.reduce(scaled, axis=-1, keepdims=True)
        return renormalized[np.arange(len(target_tokens)), target_tokens]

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

    def close(self) -> None:
        """
        Close the Llama.cpp instance at then end of the signal extraction process.
        """
        self.llm.close()
