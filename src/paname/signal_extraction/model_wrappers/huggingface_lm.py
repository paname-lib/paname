# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for HuggingFace language models (CLM and MLM)."""

import logging
import math
from collections.abc import Callable, Generator
from contextlib import contextmanager

import numpy as np
import torch
from transformers import BatchEncoding, DataCollatorForLanguageModeling, PreTrainedModel, PreTrainedTokenizer
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList

from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    EmbeddingsModelWrapper,
    FinishReasons,
    MaskedLMEnergyModelWrapper,
    TextGenerationWrapper,
    TopKCausalLogProbsWrapper,
)
from paname.signal_extraction.model_wrappers.huggingface_base import AbstractHuggingfaceWrapper
from paname.signal_extraction.model_wrappers.text_generation_utils import normalize_texts, resolve_seed_token_id
from paname.signal_extraction.model_wrappers.text_sampling import (
    DEFAULT_TEXT_SAMPLING,
    MIN_DECAY_TEMPERATURE,
    TextSamplingParameters,
)
from paname.typing import (
    ArraySignalBatch,
    RaggedArraySignalBatch,
    ScalarSignalBatch,
    TextBatch,
    TopKLogProbsSignalBatch,
)
from paname.utils.seeding import make_torch_generator


logger = logging.getLogger(__name__)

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
        current_temp = max(current_temp, MIN_DECAY_TEMPERATURE)  # Prevent division by zero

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
        # With LEFT padding the pad-as-EOS tokens sit at the row START and HF's EOS
        # early-stop only inspects each row's rightmost generated token, so pad-as-EOS
        # cannot trigger false early-stopping; the attention mask handles the pad region.
        # Covered by test_pad_as_eos_left_padding_is_safe (FIX #21681, see #21624).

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

    ``seed`` controls the local stream used for random masking in MLM signal
    extraction. It does not configure text generation; use
    ``TextSamplingParameters.seed`` for that.

    Parameters
    ----------

    model : PreTrainedModel
        The HuggingFace pretrained language model.
    tokenizer : PreTrainedTokenizer
        The tokenizer associated with the model.
    custom_preprocess_batch : Callable or None, default=None
        Optional custom preprocessing function.
    device : str or torch.device, default="auto"
        Device to map the model to.
    seed : int or None, default=None
        Seed for local MLM masking. Use TextSamplingParameters.seed for generation.
    """

    mlm: bool

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        custom_preprocess_batch: Callable | None = None,
        max_length: int = 1024,
        device: str | torch.device = "auto",
        seed: int | None = None,
    ):
        super().__init__(model, tokenizer, custom_preprocess_batch=custom_preprocess_batch, device=device)
        self.data_collator = DataCollatorForLanguageModeling(self.tokenizer, mlm=self.mlm)
        self.reset_seed(seed)

        self.custom_preprocess_batch = custom_preprocess_batch

        self.max_length = min(max_length, self.tokenizer.model_max_length)

    def reset_seed(self, seed: int | None) -> None:
        """Restart the local MLM masking stream; generation seeds are configured separately."""
        self.seed = seed
        self._masking_generator = make_torch_generator(seed)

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
        result = self._tokenize_batch(batch)

        if self.mlm:
            # Older transformers collators cannot accept a generator. Keep their
            # CPU masking draws in a local stream and restore the caller's RNG.
            with torch.random.fork_rng(devices=[]):
                torch.set_rng_state(self._masking_generator.get_state())
                result_collated = self.data_collator(result["input_ids"])
                self._masking_generator.set_state(torch.get_rng_state())
        else:
            result_collated = self.data_collator(result["input_ids"])
        for key in result_collated:
            result[key] = result_collated[key]

        return result

    def _tokenize_batch(self, batch: TextBatch) -> BatchEncoding:
        """Tokenize a batch of texts without applying the language-modeling collator."""
        texts = batch["text"]

        if isinstance(texts, str):
            raise ValueError("batch['text'] must be an iterable of string, not a string.")

        if not isinstance(texts, list):
            texts = list(texts)

        return self.tokenizer(texts, truncation=True, padding=True, max_length=self.max_length)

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
    TextGenerationWrapper,
    AbstractHuggingfaceLMWrapper,
    # Additional signal for causal language model
    ActualCausalLogProbsWrapper[TextBatch],
    TopKCausalLogProbsWrapper[TextBatch],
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
    device : str or torch.device, default="auto"
        Device to map the model to.
    """

    mlm = False

    @property
    def _vocab_size(self) -> int:
        """The model's vocabulary size.

        Multimodal models (e.g. Mistral 3) nest the language-model config under
        ``text_config`` and expose no top-level ``vocab_size``.
        """
        vocab_size = getattr(self.model.config, "vocab_size", None)
        if vocab_size is None:
            text_config = getattr(self.model.config, "text_config", None)
            vocab_size = getattr(text_config, "vocab_size", None)
        if vocab_size is None:
            raise ValueError(
                "Cannot determine the model's vocabulary size: neither model.config.vocab_size "
                "nor model.config.text_config.vocab_size is defined. "
                "Set vocab_size in the model's language-model configuration."
            )
        return int(vocab_size)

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

    def get_causal_logprobs_topk(
        self, batch: TextBatch, sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING
    ) -> TopKLogProbsSignalBatch:
        """Compute the top-``top_k`` next-token log probabilities at each position of each sequence in the batch.

        Single-pass variant: the inputs are truncated to the wrapper context (``self.max_length``),
        mirroring the ``truncate=True`` path of :meth:`get_causal_logprobs`; no striding.

        Parameters
        ----------
        batch : TextBatch
            A batch containing a `text` column.
        sampling_parameters : TextSamplingParameters, default=DEFAULT_TEXT_SAMPLING
            The number of top tokens returned at each position is
            ``sampling_parameters.top_k``, which must be >= 1. Values larger
            than the vocabulary size are capped at that size with a warning.

        Returns
        -------
        TopKLogProbsSignalBatch
            One (token_ids, logprobs) pair per sequence, each of shape
            ``(n_positions, min(top_k, vocab_size))``, sorted by descending logprob.
        """
        top_k = sampling_parameters.top_k
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1 (top-k only), got {top_k}.")
        vocab_size = self._vocab_size
        if top_k > vocab_size:
            logger.warning("top_k=%s exceeds the vocabulary size (%s); using top_k=%s.", top_k, vocab_size, vocab_size)
            top_k = vocab_size

        preprocessed_batch = self._preprocess(batch)

        input_ids = torch.as_tensor(preprocessed_batch["input_ids"]).to(self.device)
        attention_mask = torch.as_tensor(preprocessed_batch["attention_mask"]).to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits  # Shape: [batch_size, seq_len, vocab_size]

        # Causal shift: the logits at position i are the distribution over token i+1
        shift_logits = logits[:, :-1, :]

        # The top-k of the logprobs are the top-k of the logits (softmax is monotone);
        # normalize only the selected values, avoiding a full log_softmax output.
        topk = torch.topk(shift_logits, k=top_k, dim=-1)
        logsumexp = torch.logsumexp(shift_logits, dim=-1, keepdim=True)
        topk_indices = topk.indices
        topk_logprobs = topk.values - logsumexp

        topk_indices_cpu = topk_indices.cpu().numpy()
        topk_logprobs_cpu = topk_logprobs.cpu().float().numpy()
        shift_mask = attention_mask[:, 1:].cpu().numpy()

        results = []
        for i in range(topk_indices_cpu.shape[0]):
            valid = shift_mask[i] == 1
            results.append((topk_indices_cpu[i][valid], topk_logprobs_cpu[i][valid]))

        return results

    def _bos_seed_input(self, tokenizer: PreTrainedTokenizer) -> torch.Tensor:
        """Seed prompt for unconditional generation, shape ``(1, 1)``."""
        # Some tokenizers expose BOS/EOS as lists or strings, but seed generation
        # needs a scalar token id, so only accept integer ids.
        bos_token_id = tokenizer.bos_token_id if isinstance(tokenizer.bos_token_id, int) else None
        eos_token_id = tokenizer.eos_token_id if isinstance(tokenizer.eos_token_id, int) else None
        token_id = resolve_seed_token_id(
            bos_token_id,
            eos_token_id,
            tokenizer.__class__.__name__,  # type:ignore
        )
        return torch.full((1, 1), token_id, dtype=torch.long, device=self.device)

    def check_sampling_parameters(self, sampling_parameters: TextSamplingParameters) -> None:
        """HuggingFace supports the full ``TextSamplingParameters`` space."""
        return None

    def generate_text(
        self,
        batch: TextBatch | None = None,
        sampling_parameters: TextSamplingParameters = DEFAULT_TEXT_SAMPLING,
    ) -> tuple[list[TextBatch], list[FinishReasons]]:
        """Generate text continuations.

        Parameters
        ----------
        batch : TextBatch | None
            Input text to condition on. If None, defaults to a single empty text (unconditional)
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
            ``generated_texts[i]["text"][s]``: ``finishes_because_of_eos`` if the
            generated span contains the EOS id (correct even when the tokenizer has a
            dedicated pad token distinct from EOS, since early-stopped rows are
            right-padded), else ``finishes_because_of_max_tokens`` (FIX #21682).
        """

        ## 1. Preprocess (pad, truncation) of input ------------------

        # Use the wrapper's own context budget
        # so generation truncates at self.max_length - max_new_tokens
        max_context_length = self.max_length
        if max_context_length is None or max_context_length <= 0 or max_context_length > _MAX_CONTEXT_LENGTH:
            logger.warning(
                "self.max_length invalid (%s); falling back to %s to prevent runtime errors.",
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

            # if empty, provide explicitly a fallback BOS token
            if unconditional_generation:
                input_ids = self._bos_seed_input(tokenizer)
                attention_mask = torch.ones_like(input_ids)
            else:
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

        ## 2. Sampling parameters (backend specific)
        processors = LogitsProcessorList()
        if sampling_parameters.use_decaying_temp:
            processors.append(
                DecayingTemperatureWarper(
                    sampling_parameters.initial_temp,
                    sampling_parameters.resolved_final_temp,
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
            "repetition_penalty": sampling_parameters.repetition_penalty,
        }

        if sampling_parameters.do_sample:
            gen_kwargs["top_k"] = sampling_parameters.top_k
            gen_kwargs["temperature"] = sampling_parameters.backend_temperature
            gen_kwargs["top_p"] = sampling_parameters.top_p
            gen_kwargs["min_p"] = sampling_parameters.min_p
            gen_kwargs["typical_p"] = sampling_parameters.typical_p

        if len(processors) > 0:
            gen_kwargs["logits_processor"] = processors

        ## 3. Run generation and truncate to keep only generated part
        with torch.no_grad():
            # Save/restore the global torch RNG to not mutate behaviour for bith CPU/GPU
            prev_rng_state = torch.get_rng_state() if sampling_parameters.seed is not None else None
            prev_cuda_rng_states = (
                torch.cuda.get_rng_state_all()
                if sampling_parameters.seed is not None and torch.cuda.is_available()
                else None
            )
            if sampling_parameters.seed is not None:
                torch.manual_seed(sampling_parameters.seed)
            try:
                outputs = self.model.generate(**gen_kwargs)  # type: ignore
            finally:
                if prev_rng_state is not None:
                    torch.set_rng_state(prev_rng_state)
                if prev_cuda_rng_states is not None:
                    torch.cuda.set_rng_state_all(prev_cuda_rng_states)

        prompt_length = input_ids.shape[1]
        generated_tokens = outputs[:, prompt_length:]
        generated_texts = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        # A row finished on EOS when the EOS id appears in its generated span.
        # HF stops generation at the first EOS, right-pads the remaining positions
        # of early-stopped rows with pad_token_id, and leaves rows that hit
        # max_new_tokens unpadded.
        finished_on_eos = (generated_tokens == eos_token_id).any(dim=1)
        finish_reasons = [
            (
                FinishReasons.finishes_because_of_eos
                if finished_on_eos[i]
                else FinishReasons.finishes_because_of_max_tokens
            )
            for i in range(generated_tokens.shape[0])
        ]

        return (
            [
                {
                    "text": generated_texts[
                        i * sampling_parameters.num_samples : (i + 1) * sampling_parameters.num_samples
                    ]
                }
                for i in range(input_ids.shape[0])
            ],
            finish_reasons,
        )


# pylint: disable=duplicate-bases
class HuggingfaceMaskedLMWrapper(
    AbstractHuggingfaceLMWrapper,
    MaskedLMEnergyModelWrapper[TextBatch],
):
    """Signal extractor for HuggingFace masked language models.

    Parameters
    ----------
    model : PreTrainedModel
        A masked language model (e.g. BERT).
    tokenizer : PreTrainedTokenizer
        The tokenizer associated with the model.
    custom_preprocess_batch : Callable or None, default=None
        Optional custom preprocessing function.
    device : str or torch.device, default="auto"
        Device to map the model to.
    seed : int or None, default=None
        Seed for local masking in loss, logits and gradient extraction.
        Call reset_seed(seed) to replay the same masks.
    """

    mlm = True

    def get_masked_lm_energy(
        self, batch: TextBatch, n_masks: int = 10, mask_ratio: float = 0.15, seed: int = 0
    ) -> ScalarSignalBatch:
        """Compute the energy of each sequence in the batch, averaged over random masking patterns.

        Parameters
        ----------
        batch : TextBatch
            A batch containing a ``text`` key, or the input of ``custom_preprocess_batch``.
        n_masks : int, default=10
            Number of random masking patterns the energy is averaged over.
        mask_ratio : float, default=0.15
            Fraction of the tokens of a sequence masked in each pattern, in ]0, 1].
        seed : int, default=0
            Seed of the masking patterns, must be non-negative.

        Returns
        -------
        energies : ScalarSignalBatch
            Energy of each sequence in the batch, shape ``(batch_size,)``.
        """
        if n_masks < 1:
            raise ValueError(f"n_masks must be >= 1, got {n_masks}.")
        if not 0 < mask_ratio <= 1:
            raise ValueError(f"mask_ratio must be in ]0, 1], got {mask_ratio}.")
        mask_token_id = self.tokenizer.mask_token_id
        if not isinstance(mask_token_id, int):
            raise ValueError(f"Tokenizer {type(self.tokenizer).__name__} has no single mask token.")

        preprocessed_batch = self._preprocess(batch) if self.custom_preprocess_batch else self._tokenize_batch(batch)
        input_ids = torch.as_tensor(preprocessed_batch["input_ids"])
        attention_mask = torch.as_tensor(preprocessed_batch["attention_mask"])
        if "labels" in preprocessed_batch:
            labels = torch.as_tensor(preprocessed_batch["labels"])
            input_ids = torch.where(labels != -100, labels, input_ids)

        masks = self._sample_energy_masks(input_ids, attention_mask, n_masks, mask_ratio, seed)

        masks = masks.to(self.device)
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        energies = torch.zeros(input_ids.shape[0], device=self.device)
        for mask in masks:
            masked_input_ids = input_ids.masked_fill(mask, mask_token_id)
            with torch.no_grad():
                logits = self.model(input_ids=masked_input_ids, attention_mask=attention_mask)["logits"]
            masked_labels = input_ids.masked_fill(~mask, -100)
            token_nll = torch.nn.functional.cross_entropy(
                logits.transpose(1, 2), masked_labels, reduction="none", ignore_index=-100
            )
            energies += token_nll.float().sum(dim=1)

        return (energies / n_masks).cpu().numpy()

    def _sample_energy_masks(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, n_masks: int, mask_ratio: float, seed: int
    ) -> torch.Tensor:
        """Sample the masking patterns of :meth:`get_masked_lm_energy`..

        Returns
        -------
        masks : torch.Tensor
            Boolean tensor of shape ``(n_masks, batch_size, seq_len)``, True on masked positions.
        """
        special_ids = [idx for idx in self.tokenizer.all_special_ids + [self.tokenizer.pad_token_id] if idx is not None]
        maskable = attention_mask.bool() & ~torch.isin(input_ids, torch.tensor(special_ids))

        masks = torch.zeros((n_masks, *input_ids.shape), dtype=torch.bool)
        for i in range(input_ids.shape[0]):
            positions = maskable[i].nonzero().squeeze(-1).numpy()
            if positions.size == 0:
                continue
            n_masked = math.ceil(mask_ratio * positions.size)
            rng = np.random.RandomState([seed, *input_ids[i, positions].tolist()])
            for k in range(n_masks):
                masks[k, i, rng.choice(positions, size=n_masked, replace=False)] = True
        return masks
