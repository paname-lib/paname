# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for HuggingFace language models (CLM and MLM)."""

from collections.abc import Callable, Sequence
from typing import cast

import numpy as np
import torch
from transformers import (
    BatchEncoding,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from transformers.generation.logits_process import LogitsProcessor

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    EmbeddingsModelWrapper,
)
from paname.signal_extraction.model_wrappers.huggingface_base import AbstractHuggingfaceWrapper
from paname.typing import ArraySignalBatch, RaggedArraySignalBatch, TextBatch


class DecayingTemperatureWarper(LogitsProcessor):
    """
    Custom LogitsProcessor to apply a linearly decaying temperature
    during Hugging Face text generation.
    """

    def __init__(self, initial_temp: float, final_temp: float, max_steps: int):
        self.initial_temp = initial_temp
        self.final_temp = final_temp
        self.max_steps = max_steps
        self.step = 0

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        current_temp = self.initial_temp - (self.initial_temp - self.final_temp) * (self.step / self.max_steps)
        current_temp = max(current_temp, 1e-5)  # Prevent division by zero

        scores = scores / current_temp  # type: ignore
        self.step += 1
        return scores


# pylint: disable=duplicate-bases
class AbstractHuggingfaceLMWrapper(
    AbstractHuggingfaceWrapper,
    # Additional signal shared by both CLM & MLM that inherit from AbstractHuggingfaceLMWrapper
    EmbeddingsModelWrapper[TextBatch],
):
    """Shared base for causal and masked language model wrappers.

    Adds a ``DataCollatorForLanguageModeling`` and the text-based preprocessing
    shared by both CLM and MLM wrappers.

    Parameters
    ----------

    model : PreTrainedModel
        The HuggingFace pretrained language model.
    tokenizer : PreTrainedTokenizer
        The tokenizer associated with the model.
    custom_preprocess_batch : Callable or None, default=None
        Optional custom preprocessing function.
    device : str, default="auto"
        Device to map the model to.
    """

    mlm: bool

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        custom_preprocess_batch: Callable | None = None,
        max_length: int = 1024,
        device: str = "auto",
    ):
        super().__init__(model, tokenizer, custom_preprocess_batch=custom_preprocess_batch, device=device)
        self.data_collator = DataCollatorForLanguageModeling(self.tokenizer, mlm=self.mlm)

        self.custom_preprocess_batch = custom_preprocess_batch

        self.max_length = min(max_length, self.tokenizer.model_max_length)

    def _preprocess(self, batch: TextBatch) -> BatchEncoding:
        """Choose whether to use a custom preprocess function sent by users or the default preprocess function.

        Parameters
        ----------

        batch : TextBatch
            A batch containing a `text` key.

        Returns
        -------

        result : BatchEncoding
            Tokenized and collated batch.
        """
        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)
        else:
            return self._preprocess_batch(batch)

    def _preprocess_batch(self, batch: TextBatch) -> BatchEncoding:
        """Tokenize a batch of texts and apply the language-modeling data collator.

        Parameters
        ----------

        batch : TextBatch
            A batch containing a ``text`` key.

        Returns
        -------

        result : BatchEncoding
            Tokenized and collated batch.
        """
        texts = batch["text"]
        if not isinstance(texts, list):
            texts = list(texts)

        result = self.tokenizer(texts, truncation=True, padding=True, max_length=self.max_length)

        result_collated = self.data_collator(result["input_ids"])
        for key in result_collated:
            result[key] = result_collated[key]

        return result

    def _prepare_gradient_labels(self, y: torch.Tensor) -> torch.Tensor:
        """Mask special tokens in labels before gradient computation."""
        for idx in self.tokenizer.all_special_ids + [self.tokenizer.pad_token_id]:
            y[y == idx] = -100
        return y

    def get_embeddings(self, batch: TextBatch) -> ArraySignalBatch:
        """
        Standardized access to the embeddings.

        Parameters
        ----------
        batch : TextBatch
            A batch containing a `text` column.

        Returns
        -------
        ArraySignalBatch
            Embedding of the model for each token in the input batch.
        """

        embed_layer = None
        for name, layer in self.model.named_modules():
            if name.split(".")[-1] == "embeddings":
                embed_layer = layer

        if embed_layer is None:
            raise NotImplementedError(f"Cannot access embeddings for type {type(self.model)}!")

        preprocessed_batch = self._preprocess(batch)

        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore

        with torch.no_grad():
            embeddings = embed_layer(x)

        return embeddings.cpu().detach().numpy()


# pylint: disable=duplicate-bases
class HuggingfaceCausalLMWrapper(
    AbstractHuggingfaceLMWrapper,
    # Additional signal for causal language model
    ActualCausalLogProbsWrapper[TextBatch],
):
    """Signal extractor for HuggingFace causal language models.

    Applies the standard causal shift (logits and labels shifted by one position)
    and provides ``get_causal_logprobs`` for token-level log-likelihood computation.

    Parameters
    ----------

    model : PreTrainedModel
        A causal language model (e.g. GPT-2).
    tokenizer : PreTrainedTokenizer
        The tokenizer associated with the model.
    custom_preprocess_batch : Callable or None, default=None
        Optional custom preprocessing function.
    device : str, default="auto"
        Device to map the model to.
    """

    mlm = False

    def _prepare_logits_and_labels(self, y_hat: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Shift logits and labels by one position for causal prediction."""
        return y_hat[..., :-1, :].contiguous(), y[..., 1:].contiguous()

    def get_causal_logprobs(
        self,
        batch: TextBatch,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        truncate: bool = True,
        stride: int = 512,
    ) -> RaggedArraySignalBatch:
        """Compute the probability of each token in a sequence given its previous context, for each sequence in the
        batch.

        With the default parameters this is the plain greedy signal. When a
        sampling policy is requested, the per-position distribution is
        tempered by ``temperature``, truncated by top-k or nucleus
        (``top_p``), and renormalized, and the token probabilities are
        computed within that distribution.

        Parameters
        ----------
        batch : TextBatch
            Input batch with a `text` column of strings or token ID sequences.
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
        truncate : bool
            If true, truncate the inputs to compute the logprobs signal at once (via tokenizer truncation).
            If false, striding over the inputs and averaging.
        stride : int, default=512
            Size of the context window, must be less than self.model's context length.

        Returns
        -------
        causal_logprobs : RaggedArraySignalBatch
            List of arrays of token log-likelihoods for each input sample.
        """
        if top_k is not None and top_p is not None:
            raise ValueError("top_k and top_p are mutually exclusive.")
        if temperature <= 0:
            raise ValueError("temperature must be strictly positive.")
        policy_active = (temperature != 1.0) or (top_k is not None) or (top_p is not None)

        preprocessed_batch = self._preprocess(batch)

        if truncate:
            input_ids = torch.as_tensor(preprocessed_batch["input_ids"]).to(self.device)
            attention_mask = torch.as_tensor(preprocessed_batch["attention_mask"]).to(self.device)

            with torch.no_grad():
                outputs = self.model(input_ids, attention_mask=attention_mask)
                logits = outputs.logits  # Shape: [batch_size, seq_len, vocab_size]

            shift_logits = logits[:, :-1, :]
            shift_labels = input_ids[:, 1:]
            shift_mask = attention_mask[:, 1:]

            if policy_active:
                token_log_probs = self._sampling_policy_logprobs(shift_logits, shift_labels, temperature, top_k, top_p)
            else:
                # Transpose sequence and vocab dimensions (no memory copy needed)
                token_nll = torch.nn.functional.cross_entropy(
                    shift_logits.transpose(1, 2), shift_labels, reduction="none"
                )

                token_log_probs = -token_nll.view(shift_labels.shape)

            results = []
            token_log_probs_cpu = token_log_probs.cpu().float().numpy()
            shift_mask_cpu = shift_mask.cpu().numpy()

            for i in range(token_log_probs_cpu.shape[0]):
                valid_probs = token_log_probs_cpu[i][shift_mask_cpu[i] == 1]
                results.append(valid_probs)

            return results

        else:  # if not truncate : striding
            batch_size = torch.as_tensor(preprocessed_batch["input_ids"]).shape[0]

            # Send the entire batch to the GPU exactly once
            full_input_ids = torch.as_tensor(preprocessed_batch["input_ids"], device=self.device)
            full_attention_mask = torch.as_tensor(preprocessed_batch["attention_mask"], device=self.device)
            seq_len = full_input_ids.shape[1]

            # Track likelihoods for each sequence in the batch concurrently
            batch_token_log_likelihoods = [[] for _ in range(batch_size)]
            prev_end_loc = 0

            for begin_loc in range(0, seq_len, stride):
                end_loc = min(begin_loc + self.max_length, seq_len)
                trg_len = end_loc - prev_end_loc

                # Slice across the entire batch natively on the GPU
                chunk_input_ids = full_input_ids[:, begin_loc:end_loc]
                chunk_attention_mask = full_attention_mask[:, begin_loc:end_loc]

                target_ids = chunk_input_ids.clone()
                target_ids[:, :-trg_len] = -100
                target_ids.masked_fill_(chunk_attention_mask == 0, -100)

                with torch.no_grad():
                    outputs = self.model(chunk_input_ids, attention_mask=chunk_attention_mask)

                shift_logits = outputs.logits[:, :-1, :]
                shift_labels = target_ids[:, 1:]

                if policy_active:
                    # Invalid positions (label -100) are gathered at a clamped
                    # index and filtered out afterwards.
                    safe_labels = shift_labels.clamp(min=0)
                    chunk_logprobs = (
                        self._sampling_policy_logprobs(shift_logits, safe_labels, temperature, top_k, top_p)
                        .float()
                        .cpu()
                    )
                    for i in range(batch_size):
                        valid_mask = shift_labels[i] != -100
                        batch_token_log_likelihoods[i].append(chunk_logprobs[i][valid_mask])
                else:
                    # Cross entropy natively accepts [Batch, Vocab, SeqLen]
                    token_nll = torch.nn.functional.cross_entropy(
                        shift_logits.transpose(1, 2),
                        shift_labels,
                        ignore_index=-100,
                        reduction="none",
                    )

                    # NLL is now on CPU to avoid hoarding VRAM over many strides
                    token_nll_cpu = token_nll.cpu()
                    shift_labels_cpu = shift_labels.cpu()

                    for i in range(batch_size):
                        valid_mask = shift_labels_cpu[i] != -100
                        batch_token_log_likelihoods[i].append(-token_nll_cpu[i][valid_mask].float())

                prev_end_loc = end_loc
                if end_loc == seq_len:
                    break

            log_likelihoods = []
            for i in range(batch_size):
                if not batch_token_log_likelihoods[i]:
                    log_likelihoods.append(np.array([0.0]))
                else:
                    log_likelihoods.append(torch.cat(batch_token_log_likelihoods[i]).numpy())

            return log_likelihoods

    @staticmethod
    def _sampling_policy_logprobs(
        shift_logits: torch.Tensor,
        shift_labels: torch.Tensor,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
    ) -> torch.Tensor:
        """Gather per-token log-probabilities under a tempered, truncated and renormalized distribution.

        Parameters
        ----------
        shift_logits : torch.Tensor
            Causal logits of shape ``(batch, positions, vocab)``.
        shift_labels : torch.Tensor
            Causal labels of shape ``(batch, positions)``; entries outside the
            valid context must already be clamped to a valid vocabulary index,
            as they are filtered out by the caller.
        temperature : float
            Strictly positive temperature.
        top_k : int or None
            Keep only the ``top_k`` most likely tokens at each position.
        top_p : float or None
            Keep the nucleus of tokens whose cumulative probability reaches ``top_p``.

        Returns
        -------
        torch.Tensor
            Log-probability of each actual token, of shape
            ``(batch, positions)``; ``-inf`` where a token is not among the
            kept candidates.
        """
        scaled = shift_logits.float() / temperature
        if top_k is not None:
            num_candidates = min(top_k, scaled.shape[-1])
            keep = torch.zeros(scaled.shape, dtype=torch.bool, device=scaled.device).scatter(
                -1, torch.topk(scaled, num_candidates, dim=-1).indices, True
            )
            scaled = scaled.masked_fill(~keep, float("-inf"))
        elif top_p is not None:
            sorted_scaled, sorted_indices = torch.sort(scaled, dim=-1, descending=True)
            sorted_probs = torch.softmax(sorted_scaled, dim=-1)
            sorted_tokens_to_remove = (torch.cumsum(sorted_probs, dim=-1) - sorted_probs) >= top_p
            tokens_to_remove = torch.zeros(sorted_scaled.shape, dtype=torch.bool, device=scaled.device).scatter(
                -1, sorted_indices, sorted_tokens_to_remove
            )
            scaled = scaled.masked_fill(tokens_to_remove, float("-inf"))
        renormalized = scaled - torch.logsumexp(scaled, dim=-1, keepdim=True)
        return renormalized.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)

    def tokenize_ids(self, texts: Sequence[str], add_special_tokens: bool = True) -> list[list[int]]:
        """Tokenize a batch of texts with the model tokenizer.

        Parameters
        ----------
        texts : Sequence[str]
            Texts to tokenize.
        add_special_tokens : bool, default=True
            Whether to include the tokenizer special tokens.

        Returns
        -------
        list[list[int]]
            Token IDs of each text.
        """
        return [cast(list[int], self.tokenizer.encode(text, add_special_tokens=add_special_tokens)) for text in texts]

    def detokenize_ids(self, token_ids: Sequence[int]) -> str:
        """Convert token IDs back to text with the model tokenizer.

        Parameters
        ----------
        token_ids : Sequence[int]
            Token IDs to convert back to text.

        Returns
        -------
        str
            Text corresponding to the token IDs, without special tokens.
        """
        return cast(
            str,
            self.tokenizer.decode(list(token_ids), skip_special_tokens=True, clean_up_tokenization_spaces=False),
        )

    def get_full_causal_logprobs(self, token_ids: Sequence[Sequence[int]]) -> list[list[ArraySignalBatch | None]]:
        """Compute the log probability of every vocabulary token at each position, with one teacher-forced
        model call for the whole batch.

        Parameters
        ----------
        token_ids : Sequence[Sequence[int]]
            Token ID sequences to score.

        Returns
        -------
        list[list[ArraySignalBatch or None]]
            One per-sequence result per input sequence, in the
            :class:`ActualCausalLogProbsWrapper` format.
        """
        sequences = [list(sequence) for sequence in token_ids]
        if not sequences:
            return []
        max_length = max(len(sequence) for sequence in sequences)
        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        input_ids = np.full((len(sequences), max_length), pad_token_id, dtype=np.int64)
        attention_mask = np.zeros_like(input_ids)
        for row, sequence in enumerate(sequences):
            input_ids[row, : len(sequence)] = sequence
            attention_mask[row, : len(sequence)] = 1

        with torch.inference_mode():
            outputs = self.model(
                input_ids=torch.as_tensor(input_ids, device=self.device),
                attention_mask=torch.as_tensor(attention_mask, device=self.device),
            )
        logits = cast(torch.Tensor, outputs.logits if hasattr(outputs, "logits") else outputs["logits"])
        results: list[list[ArraySignalBatch | None]] = []
        for row, sequence in enumerate(sequences):
            sequence_results: list[ArraySignalBatch | None] = [None]
            for position in range(1, len(sequence)):
                sequence_results.append(torch.log_softmax(logits[row, position - 1].float(), dim=-1).cpu().numpy())
            results.append(sequence_results)
        return results

    def get_causal_top_logprobs(
        self, token_ids: Sequence[Sequence[int]], top_k: int = 1
    ) -> list[list[tuple[float | None, dict[str, float]]]]:
        """Compute the log probability of each token given its previous context, along with the top-k candidate
        tokens at each position, for each sequence of the batch.

        Parameters
        ----------
        token_ids : Sequence[Sequence[int]]
            Token ID sequences to score.
        top_k : int, default=1
            Number of highest-log-probability candidate tokens returned at each position.

        Returns
        -------
        list[list[tuple[float | None, dict[str, float]]]]
            One per-sequence result per input sequence, in the
            :class:`ActualCausalLogProbsWrapper` format.
        """
        all_logprobs = self.get_full_causal_logprobs(token_ids)
        results: list[list[tuple[float | None, dict[str, float]]]] = []
        for sequence, sequence_logprobs in zip(token_ids, all_logprobs):
            sequence_results: list[tuple[float | None, dict[str, float]]] = []
            for logprobs, token_id in zip(sequence_logprobs, sequence):
                if logprobs is None:
                    sequence_results.append((None, {}))
                    continue
                num_candidates = min(top_k, logprobs.shape[-1])
                candidate_logprobs, candidate_ids = torch.topk(torch.from_numpy(logprobs), num_candidates, dim=-1)
                top_logprobs = {
                    cast(str, self.tokenizer.convert_ids_to_tokens(int(candidate_id))): float(candidate_logprob)
                    for candidate_logprob, candidate_id in zip(candidate_logprobs.tolist(), candidate_ids.tolist())
                }
                sequence_results.append((float(logprobs[int(token_id)].item()), top_logprobs))
            results.append(sequence_results)
        return results


# pylint: disable=duplicate-bases
class HuggingfaceMaskedLMWrapper(AbstractHuggingfaceLMWrapper):
    """Signal extractor for HuggingFace masked language models.

    No causal shift is applied. Causal probabilities are not available for MLM.

    Parameters
    ----------

    model : PreTrainedModel
        A masked language model (e.g. BERT).
    tokenizer : PreTrainedTokenizer
        The tokenizer associated with the model.
    custom_preprocess_batch : Callable or None, default=None
        Optional custom preprocessing function.
    device : str, default="auto"
        Device to map the model to.
    """

    mlm = True
