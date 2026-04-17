# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for HuggingFace language models (CLM and MLM)."""

from collections.abc import Callable

import numpy as np
import torch
from transformers import (
    BatchEncoding,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList

from paname.signal_extraction.model_wrappers.base import (
    CausalProbsModelWrapper,
    EmbeddingsModelWrapper,
)
from paname.signal_extraction.model_wrappers.huggingface_base import (
    AbstractHuggingfaceWrapper,
    HuggingfaceBatch,
    HuggingfaceBatchCausalProbs,
)


HuggingfaceBatchLoss = np.ndarray
HuggingfaceBatchLogits = np.ndarray
HuggingfaceBatchLossGradient = np.ndarray
HuggingfaceBatchEmbeddings = np.ndarray


# Helper Class for decaying temperature decoding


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


class AbstractHuggingfaceLMWrapper(
    AbstractHuggingfaceWrapper,
    EmbeddingsModelWrapper[HuggingfaceBatch, HuggingfaceBatchEmbeddings],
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

        self.model = self.model.float()
        self.max_length = min(max_length, self.tokenizer.model_max_length)

    def _preprocess(self, batch: HuggingfaceBatch) -> BatchEncoding:
        """Choose whether to use a custom preprocess function sent by users or the default preprocess function.

        Parameters
        ----------

        batch : HuggingfaceBatch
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

    def _preprocess_batch(self, batch: HuggingfaceBatch) -> BatchEncoding:
        """Tokenize a batch of texts and apply the language-modeling data collator.

        Parameters
        ----------

        batch : HuggingfaceBatch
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
        for id in self.tokenizer.all_special_ids + [self.tokenizer.pad_token_id]:
            y[y == id] = -100
        return y

    def get_embeddings(self, batch: HuggingfaceBatch) -> HuggingfaceBatchEmbeddings:
        """
        Standardized access to the embeddings.

        :param batch: a batch containing a `text` column
        :type batch: HuggingfaceBatch
        :return: embedding of the model for each token in the input batch
        :rtype: HuggingfaceBatchEmbeddings
        """

        embed_layer = None
        for name, layer in self.model.named_modules():
            if name.split(".")[-1] == "embeddings":
                embed_layer = layer

        if embed_layer is None:
            raise NotImplementedError(f"Cannot access embeddings for type {type(self.model)}!")

        preprocessed_batch = self._preprocess(batch)

        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore
        # y = preprocessed_batch["labels"].to(self.device)  # type: ignore
        # attention_mask = torch.tensor(preprocessed_batch["attention_mask"], device=self.device)

        with torch.no_grad():
            embeddings = embed_layer(x)

        return embeddings.cpu().detach().numpy()


class HuggingfaceCausalLMWrapper(
    AbstractHuggingfaceLMWrapper,
    CausalProbsModelWrapper[HuggingfaceBatch, HuggingfaceBatchCausalProbs],
):
    """Signal extractor for HuggingFace causal language models.

    Applies the standard causal shift (logits and labels shifted by one position)
    and provides ``get_causal_probs`` for token-level log-likelihood computation.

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

    def get_causal_probs(
        self, batch: HuggingfaceBatch, truncate=True, stride: int = 512
    ) -> HuggingfaceBatchCausalProbs:
        """Compute the probability of each token in a sequence given its previous context, for each sequence in the
        batch.


        Parameters
        ----------

        batch : HuggingfaceBatch
            Input batch made of input_ids, labels and attention_mask.
        stride : int, default=512
            Size of the context window, must be less than self.model's context length.

        Returns
        -------

        causal_probs : HuggingfaceBatchCausalProbs
            List of arrays of token log-likelihoods for each input sample.
        """
        preprocessed_batch = self._preprocess(batch)

        if truncate:
            input_ids = torch.as_tensor(preprocessed_batch["input_ids"]).to(self.device)
            attention_mask = torch.as_tensor(preprocessed_batch["attention_mask"]).to(self.device)

            with torch.no_grad():
                outputs = self.model(input_ids, attention_mask=attention_mask)
                logits = outputs.logits  # Shape: [batch_size, seq_len, vocab_size]

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = input_ids[:, 1:].contiguous()
            shift_mask = attention_mask[:, 1:].contiguous()

            flat_logits = shift_logits.view(-1, shift_logits.size(-1))
            flat_labels = shift_labels.view(-1)

            loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
            token_nll = loss_fct(flat_logits, flat_labels)

            token_log_probs = -token_nll.view(shift_labels.shape)

            results = []
            token_log_probs_cpu = token_log_probs.cpu().float().numpy()
            shift_mask_cpu = shift_mask.cpu().numpy()

            for i in range(token_log_probs_cpu.shape[0]):
                valid_probs = token_log_probs_cpu[i][shift_mask_cpu[i] == 1]
                results.append(valid_probs)

            return results

        else:  # if not truncate : striding
            batch_size = preprocessed_batch["input_ids"].shape[0]  # type: ignore
            log_likelihoods = []

            for i in range(batch_size):
                seq_len = preprocessed_batch["input_ids"][i].shape[0]  # type: ignore

                prev_end_loc = 0
                token_log_likelihoods = []
                for begin_loc in range(0, seq_len, stride):
                    end_loc = min(begin_loc + self.max_length, seq_len)
                    trg_len = end_loc - prev_end_loc  # may be different from stride on last loop

                    input_ids = preprocessed_batch["input_ids"][i].unsqueeze(0).to(self.device)  # type: ignore
                    input_ids = input_ids[:, begin_loc:end_loc]
                    attention_mask = torch.tensor(
                        preprocessed_batch["attention_mask"][i], device=self.device  # type: ignore
                    )
                    attention_mask = attention_mask[begin_loc:end_loc].unsqueeze(0)

                    target_ids = input_ids.clone()
                    target_ids[:, :-trg_len] = -100
                    # padding tokens are excluded from the loss computation
                    target_ids = target_ids.masked_fill_(attention_mask == 0, -100)

                    with torch.no_grad():
                        outputs = self.model(input_ids, attention_mask=attention_mask)

                    shift_logits = outputs.logits[:, :-1, :].contiguous()
                    shift_labels = target_ids[:, 1:].contiguous()

                    valid_mask = shift_labels != -100

                    token_nll = torch.nn.functional.cross_entropy(
                        shift_logits.float().view(-1, shift_logits.size(-1)),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="none",
                    )
                    token_lps = -token_nll.view(shift_labels.shape)
                    token_log_likelihoods.append(token_lps[valid_mask].cpu().float())

                    prev_end_loc = end_loc
                    if end_loc == seq_len:
                        break

                if not token_log_likelihoods:
                    log_likelihoods.append(np.array([0.0]))
                    continue

                log_likelihoods.append(torch.cat(token_log_likelihoods).cpu().float().detach().numpy())

            return log_likelihoods


    def generate_text(
        self,
        batch: HuggingfaceBatch | None = None,
        num_samples: int = 1,
        max_new_tokens: int = 50,
        initial_temp: float = 1.0,
        final_temp: float | None = None,
        top_k: int = 40,
    ) -> list[str]:
        """
        Generates text either unconditionally (from BOS) or continuing from provided prefixes.
        Supports both fixed and decaying temperature sampling.

        Parameters
        ----------
        batch : Optional[HuggingfaceBatch], default=None
            If provided, must contain a "text" key with a list of prefixes (prompts).
            If None, generates unconditionally using the model's BOS token.
        num_samples : int, default=1
            If batch is None, this is the total number of samples to generate.
            If batch is provided, this is the number of continuations to generate *per prefix*.
        max_new_tokens : int, default=50
            Maximum number of newly generated tokens (excluding the prompt).
        initial_temp : float, default=1.0
            Starting temperature for sampling.
        final_temp : Optional[float], default=None
            Final temperature. If None or equal to initial_temp, constant temperature is used.
        top_k : int, default=40
            Top-K sampling parameter. Set to 0 to disable.

        Returns
        -------
        generated_texts : List[str]
            The generated text continuations (excluding the provided prefixes).
        """
        if final_temp is None:
            final_temp = initial_temp

        use_decaying_temp = initial_temp != final_temp

        # Autoregressive batched generation requires LEFT padding.
        # We temporarily change the padding side and restore it afterwards.
        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"

        # Ensure pad_token_id is set to avoid HF warnings
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        try:
            if batch is not None:
                # Generate from prefixes
                texts = batch["text"]
                if not isinstance(texts, list):
                    texts = list(texts)

                inputs = self.tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=self.tokenizer.model_max_length,
                )
            else:
                # Generate unconditionally from BOS token
                prompt = self.tokenizer.bos_token if self.tokenizer.bos_token is not None else ""
                inputs = self.tokenizer(prompt, return_tensors="pt")

            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)

        finally:
            # Always restore the original padding configuration
            self.tokenizer.padding_side = original_padding_side

        # Setup logits processors
        processors = LogitsProcessorList()
        if use_decaying_temp:
            processors.append(DecayingTemperatureWarper(initial_temp, final_temp, max_steps=max_new_tokens))
            hf_temperature = 1.0  # Disable native HF temperature scaling since we apply our own
        else:
            hf_temperature = initial_temp

        do_sample = hf_temperature > 0 or use_decaying_temp

        # Base generation kwargs
        gen_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "num_return_sequences": num_samples,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "use_cache": True,
        }

        # Add sampling specifics if needed (HF throws errors if passed when do_sample=False)
        if do_sample:
            gen_kwargs["top_k"] = top_k
            gen_kwargs["temperature"] = hf_temperature

        if len(processors) > 0:
            gen_kwargs["logits_processor"] = processors

        # Execute generation
        with torch.no_grad():
            outputs = self.model.generate(**gen_kwargs)

        # Slice out the generated portion (removing the prompt)
        prompt_length = input_ids.shape[1]
        generated_tokens = outputs[:, prompt_length:]

        generated_texts = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        return generated_texts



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
