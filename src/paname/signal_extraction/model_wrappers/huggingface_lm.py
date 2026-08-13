# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for HuggingFace language models (CLM and MLM)."""

import logging
from collections.abc import Callable, Generator
from contextlib import contextmanager

import numpy as np
import torch
from transformers import BatchEncoding, DataCollatorForLanguageModeling, PreTrainedModel, PreTrainedTokenizer
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    EmbeddingsModelWrapper,
    TextGenerationWrapper,
)
from paname.signal_extraction.model_wrappers.huggingface_base import AbstractHuggingfaceWrapper
from paname.signal_extraction.model_wrappers.text_generation_utils import (
    normalize_texts,
    resolve_text_sampling_parameters,
)
from paname.typing import ArraySignalBatch, RaggedArraySignalBatch, TextBatch


logger = logging.getLogger(name="paname")

_DEFAULT_CONTEXT_LENGTH = 1024
_MAX_CONTEXT_LENGTH = 1_000_000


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
        current_temp = max(current_temp, 1e-2)  # Prevent division by zero

        scores = scores / current_temp  # type: ignore
        self.step += 1
        return scores


@contextmanager
def left_aligned_tokenizer_for_generation(tokenizer: PreTrainedTokenizer) -> Generator[PreTrainedTokenizer]:
    """
    Temporarily change a tokenizer for left-padded batch generation, in order to to continuations from text tokens
    (left padding) instead of pad tokens (right padding).

    Parameters
    ----------
    tokenizer : PreTrainedTokenizer
        Tokenizer to reconfigure in place. Yielded back for convenience.

    Yields
    ------
    PreTrainedTokenizer
        The same instance, configured for left-padded generation.

    """

    original_padding_side = tokenizer.padding_side
    original_truncation_side = tokenizer.truncation_side
    original_pad_token = tokenizer.pad_token

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            raise ValueError(f"Tokenizer {tokenizer.__class__.__name__} has neither a pad token nor an EOS token.")
        tokenizer.pad_token = tokenizer.eos_token
        # NOTE: does it alter the text generation if we pad multiple eos_tokens ?

    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"

    try:
        yield tokenizer
    finally:
        tokenizer.padding_side = original_padding_side
        tokenizer.truncation_side = original_truncation_side
        tokenizer.pad_token = original_pad_token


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
    TextGenerationWrapper,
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

    def get_causal_logprobs(self, batch: TextBatch, truncate: bool = True, stride: int = 512) -> RaggedArraySignalBatch:
        """Compute the probability of each token in a sequence given its previous context, for each sequence in the
        batch.

        Parameters
        ----------
        batch : TextBatch
            Input batch made of input_ids, labels and attention_mask.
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

            # Transpose sequence and vocab dimensions (no memory copy needed)
            token_nll = torch.nn.functional.cross_entropy(shift_logits.transpose(1, 2), shift_labels, reduction="none")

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
        """Generate text continuations.

        Parameters
        ----------
        batch : TextBatch | None
            Input text to condition on. If None, defaults to a single empty text (unconditional)
        num_samples : int
            Number of continuations per input text.
            Must be 1 when greedy generation (initial_temp == final_temp == 0).
        max_new_tokens : int
            Maximum number of tokens to generate per continuation.
        initial_temp : float
            Sampling temperature at start.
        final_temp : float | None
            Final sampling temperature. If None, temperature=initial_temp.
        top_k : int
            Top-k truncation applied when sampling.

        Returns
        -------
        list[TextBatch]
            ``num_samples`` batches, each the same length as ``batch["text"]``.
            Row ``i`` of every returned batch is a continuation of input ``i``,
            matching the layout of ``AbstractPerturbator.perturbate``.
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

        ## 1. Preprocess (pad, truncation) of input ------------------

        # Get the context length from the tokenizer
        # Fallback for broken custom model configs where max_length might be 0
        # TODO set it more explicitely in the model wrapper ?
        max_context_length = getattr(self.tokenizer, "model_max_length", _DEFAULT_CONTEXT_LENGTH)
        if max_context_length is None or max_context_length <= 0 or max_context_length > _MAX_CONTEXT_LENGTH:
            logger.warning(
                "Tokenizer 'model_max_length' is invalid or missing (detected: %s). "
                "Falling back to %s to prevent runtime errors.",
                max_context_length,
                _DEFAULT_CONTEXT_LENGTH,
            )
            max_context_length = _DEFAULT_CONTEXT_LENGTH

        # Setup text batch
        texts, unconditional_generation = normalize_texts(batch)

        # Left-pad the input_ids for text continuation
        with left_aligned_tokenizer_for_generation(self.tokenizer) as tokenizer:

            # Save it to feed later in the gen_kwargs
            pad_token_id = tokenizer.pad_token_id
            eos_token_id = tokenizer.eos_token_id
            bos_token_id = tokenizer.bos_token_id

            # Truncate / Pad the texts, ensuring there are at least max_new_tokens available in context
            # for the generation
            max_prompt_length = max(1, max_context_length - sampling_parameters.max_new_tokens)
            inputs = tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_prompt_length,
            )
            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)

            # if empty, provide explicitly a fallback BOS token
            if unconditional_generation and input_ids.shape[1] == 0:

                if bos_token_id is not None:
                    fallback_bos_token_id = bos_token_id
                elif eos_token_id is not None:
                    fallback_bos_token_id = eos_token_id
                else:
                    raise ValueError(
                        f"Tokenizer {tokenizer.__class__.__name__} has neither a BOS nor an EOS token; "
                        "unconditional generation is not possible with this model. "
                    )

                input_ids = torch.full(
                    (input_ids.shape[0], 1), fallback_bos_token_id, dtype=torch.long, device=self.device  # type: ignore
                )
                attention_mask = torch.ones_like(input_ids)

        ## 2. Sampling parameters (backend specific)
        processors = LogitsProcessorList()
        if sampling_parameters.use_decaying_temp:
            processors.append(
                DecayingTemperatureWarper(
                    sampling_parameters.initial_temp,
                    sampling_parameters.final_temp,
                    max_steps=sampling_parameters.max_new_tokens,
                )
            )

        gen_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pad_token_id": pad_token_id,
            "eos_token_id": eos_token_id,
            "max_new_tokens": sampling_parameters.max_new_tokens,
            "do_sample": sampling_parameters.do_sample,
            "num_return_sequences": sampling_parameters.num_samples,
            "use_cache": True,
        }

        if sampling_parameters.do_sample:
            gen_kwargs["top_k"] = sampling_parameters.top_k
            gen_kwargs["temperature"] = sampling_parameters.backend_temperature
            # NOTE: to match other backends. Define a pydantic config ?
            gen_kwargs["top_p"] = sampling_parameters.top_p
            gen_kwargs["min_p"] = sampling_parameters.min_p
            gen_kwargs["typical_p"] = sampling_parameters.typical_p
            gen_kwargs["repetition_penalty"] = sampling_parameters.repetition_penalty

        if len(processors) > 0:
            gen_kwargs["logits_processor"] = processors

        ## 3. Run generation and truncate to keep only generated part
        with torch.no_grad():
            if sampling_parameters.seed is not None:
                torch.manual_seed(sampling_parameters.seed)

            # TODO set model type as intersection of PreTrainedModel and GenerationMixin
            outputs = self.model.generate(**gen_kwargs)  # type: ignore

        prompt_length = input_ids.shape[1]
        generated_tokens = outputs[:, prompt_length:]
        generated_texts = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        return [
            {"text": generated_texts[j :: sampling_parameters.num_samples]}
            for j in range(sampling_parameters.num_samples)
        ]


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
