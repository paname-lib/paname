# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
Signal Extraction for LLM loaded through GGUF files.
"""

import logging
from collections.abc import Callable, Sequence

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
from paname.typing import ArraySignalBatch, RaggedArraySignalBatch, ScalarSignalBatch, TextBatch


logger = logging.getLogger(__name__)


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

        The sampling policy parameters are accepted for protocol
        compatibility but are not supported by the GGUF backend.

        Parameters
        ----------

        batch : TextBatch
            A batch containing a `text` column.
        temperature : float, default=1.0
            Not supported by the GGUF backend.
        top_k : int or None, default=None
            Not supported by the GGUF backend.
        top_p : float or None, default=None
            Not supported by the GGUF backend.

        Returns
        -------

        RaggedArraySignalBatch
            Loss for each individual sequence in the input batch.
        """
        if temperature != 1.0 or top_k is not None or top_p is not None:
            raise NotImplementedError("Sampling policy parameters are not supported by the GGUF backend.")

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

    def tokenize_ids(self, texts: Sequence[str], add_special_tokens: bool = True) -> list[list[int]]:
        """
        Tokenize a batch of texts to token IDs.

        Not implemented for the GGUF backend.
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented.")

    def get_causal_top_logprobs(
        self, token_ids: Sequence[Sequence[int]], top_k: int = 1
    ) -> list[list[tuple[float | None, dict[str, float]]]]:
        """
        Compute the per-position top-k causal log-probabilities.

        Not implemented for the GGUF backend.
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented.")

    def get_full_causal_logprobs(self, token_ids: Sequence[Sequence[int]]) -> list[list[ArraySignalBatch | None]]:
        """
        Compute the full-vocabulary causal log-probabilities.

        Not implemented for the GGUF backend.
        """
        raise NotImplementedError("Since no real downstream use for now, not implemented.")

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
