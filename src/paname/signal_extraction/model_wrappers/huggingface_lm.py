# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal extraction for HuggingFace language models."""

from collections.abc import Callable
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    BatchEncoding,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer
)

from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList

from paname.signal_extraction.model_wrappers.base import (
    CausalProbsModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
)


HuggingfaceBatch = Dataset | dict
HuggingfaceBatchLoss = np.ndarray
HuggingfaceBatchLogits = np.ndarray
HuggingfaceBatchLossGradient = np.ndarray
HuggingfaceBatchCausalProbs = List[np.ndarray]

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

        scores = scores / current_temp
        self.step += 1
        return scores


class HuggingfaceLanguageModelingWrapper(
    LossModelWrapper[HuggingfaceBatch, HuggingfaceBatchLoss],
    LogitsModelWrapper[HuggingfaceBatch, HuggingfaceBatchLogits],
    CausalProbsModelWrapper[HuggingfaceBatch, HuggingfaceBatchCausalProbs],
    LossGradientModelWrapper[HuggingfaceBatch, HuggingfaceBatchLossGradient],
):
    """Signal extractor for HuggingFace language models.

    This class provides a standardized interface to extract underlying probabilistic
    and statistical signals—such as logits, cross-entropy loss, and perplexity—from
    HuggingFace `PreTrainedModel` instances.

    Parameters
    ----------

    model : PreTrainedModel
        The HuggingFace pretrained model to use.
    tokenizer : PreTrainedTokenizer
        The HuggingFace tokenizer associated with the model.
    mlm : bool, default=False
        Whether the model is a masked language model.
    custom_preprocess_batch : Callable or None, default=None
        Optional custom preprocessing function sent by the user.
    device : str, default="auto"
        The device to map the model to (e.g., "auto", "cpu", "cuda").
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        mlm: bool = False,
        custom_preprocess_batch: Callable = None,  # type: ignore
        device: str = "auto",
    ):
        self.model = model
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        self.model.to(self.device)  # type: ignore
        # TODO multi gpu
        self.model.eval()
        self.criterion = nn.CrossEntropyLoss(reduction="mean", ignore_index=-100)
        self.mlm = mlm
        self.tokenizer = tokenizer
        self.data_collator = DataCollatorForLanguageModeling(self.tokenizer, mlm=self.mlm)

        self.custom_preprocess_batch = custom_preprocess_batch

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
        """Preprocessing function that transforms a batch of texts into tokenized and collated data.

        Parameters
        ----------

        batch : HuggingfaceBatch
            A batch containing a `text` key.

        Returns
        -------

        result : BatchEncoding
            Tokenized and collated batch.
        """

        texts = batch["text"]
        if not isinstance(texts, list):
            texts = list(texts)  # useful when a Dataset is used as batch

        result = self.tokenizer(texts, truncation=True, padding=True, max_length=self.tokenizer.model_max_length)

        result_collated = self.data_collator(result["input_ids"])
        for key in result_collated:
            result[key] = result_collated[key]

        return result

    def get_loss(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLoss:
        """Standardized access to the loss.

        Parameters
        ----------

        batch : HuggingfaceBatch
            A batch containing a `text` column.

        Returns
        -------

        losses : HuggingfaceBatchLoss
            Loss (self.criterion) for each individual sequence in the input batch.
        """
        preprocessed_batch = self._preprocess(batch)
        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore
        y = preprocessed_batch["labels"].to(self.device)  # type: ignore
        attention_mask = torch.tensor(preprocessed_batch["attention_mask"], device=self.device)

        # forward pass
        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
            y_hat = output["logits"]

        if not self.mlm:
            # Shift for causal prediction setup
            y_hat = y_hat[..., :-1, :].contiguous()
            y = y[..., 1:].contiguous()

        losses = []
        for i in range(x.size(0)):
            loss_sample = self.criterion(y_hat[i], y[i])
            losses.append(loss_sample.float().detach().item())

        return np.array(losses, dtype=np.float32)

    def get_logits(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLogits:
        """Standardized access to the logits.

        Parameters
        ----------

        batch : HuggingfaceBatch
            A batch containing a `text` column.

        Returns
        -------

        logits : HuggingfaceBatchLogits
            Logits of the model for each token in the input batch.
        """
        preprocessed_batch = self._preprocess(batch)

        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore
        attention_mask = torch.tensor(preprocessed_batch["attention_mask"], device=self.device)

        # forward pass
        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
        return output["logits"].float().cpu().detach().numpy()

    def get_causal_probs(self, batch: HuggingfaceBatch, stride: int = 512) -> HuggingfaceBatchCausalProbs:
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

        # TODO this is the reason there should be a subclass, MLM is not PerplexityModelWrapper while CLM is.
        if self.mlm:
            raise ValueError(
                "Perplexity applies specifically to causal language models "
                "and is not well defined for masked language models like BERT."
            )

        preprocessed_batch = self._preprocess(batch)
        print(f"DEBUG: Input IDs shape: {preprocessed_batch['input_ids'].shape}")
        batch_size = preprocessed_batch["input_ids"].shape[0]  # type: ignore
        log_likelihoods = []

        for i in range(batch_size):
            seq_len = preprocessed_batch["input_ids"][i].shape[0]  # type: ignore

            prev_end_loc = 0
            token_log_likelihoods = []
            for begin_loc in range(0, seq_len, stride):
                end_loc = min(begin_loc + self.tokenizer.model_max_length, seq_len)
                trg_len = end_loc - prev_end_loc  # may be different from stride on last loop

                input_ids = preprocessed_batch["input_ids"][i].unsqueeze(0).to(self.device)  # type: ignore
                input_ids = input_ids[:, begin_loc:end_loc]
                attention_mask = torch.tensor(
                    preprocessed_batch["attention_mask"][i], device=self.device  # type: ignore
                )
                attention_mask = attention_mask[begin_loc:end_loc]

                target_ids = input_ids.clone()
                target_ids[:, :-trg_len] = -100
                # padding tokens are excluded from the loss computation
                target_ids[target_ids == self.tokenizer.pad_token_id] = -100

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
                log_likelihoods.append(np.array([0.0], dtype=np.float32))
                continue
            if len(token_log_likelihoods) > 0:
                sample_val = torch.cat(token_log_likelihoods).mean().item()
                print(f"DEBUG: Sample Log-Likelihood Mean: {sample_val}")
            log_likelihoods.append(torch.cat(token_log_likelihoods).cpu().float().detach().numpy())
# DEBUG: Print the raw scores just before returning them
        print(f"DEBUG: Returning {len(log_likelihoods)} scores.")
        for i, arr in enumerate(log_likelihoods):
            if i < 2: # Only print the first 2 to avoid spam
                print(f"DEBUG: Sample {i} mean: {arr.mean():.4f}")
        return log_likelihoods

    def get_loss_gradient_wrt_last_layer(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLossGradient:
        """Compute the gradient of the loss w.r.t. the model's last layer.

        Parameters
        ----------

        batch : HuggingfaceBatch
            Input batch made of features and labels.

        Returns
        -------

        loss_gradients : HuggingfaceBatchLossGradient
            [b,w] concatenated gradients of the model's last layer for each sample in the input batch.
        """

        # Get the params with grad
        last_layer = None
        for _, module in reversed(list(self.model.named_modules())):
            params = list(module.parameters(recurse=False))
            if any(p.requires_grad for p in params):  # Look for last trainable layer
                last_layer = module
                break
        assert isinstance(last_layer, torch.nn.Linear), "Expected last layer to be an instance of torch.nn.Linear"

        for p in self.model.parameters():
            p.requires_grad = False
        for p in last_layer.parameters():
            p.requires_grad = True

        # Preprocess Data
        preprocessed_batch = self._preprocess(batch)
        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore
        y = preprocessed_batch["labels"].to(self.device).clone()  # type: ignore
        attention_mask = torch.tensor(preprocessed_batch["attention_mask"], device=self.device)

        assert x is not None
        assert y is not None
        assert attention_mask is not None
        for id in self.tokenizer.all_special_ids + [self.tokenizer.pad_token_id]:
            y[y == id] = -100

        # Model inference
        output = self.model(input_ids=x, attention_mask=attention_mask)
        y_hat = output.logits if hasattr(output, "logits") else output[0]

        # Label transformation (TODO subclass MLM/CLM)
        if not self.mlm:
            y_hat = y_hat[..., :-1, :].contiguous()
            y = y[..., 1:].contiguous()

        # Vmap is not compatible with sdpa implementation of LLMs AM.
        # Loop over each sample and use autograd to compute gradient (for the moment)
        # TODO Optimize loop
        loss_gradients = []
        for i in range(x.size(0)):
            last_layer.zero_grad()
            loss_sample = self.criterion(y_hat[i], y[i])
            if last_layer.bias is not None:
                grads = torch.autograd.grad(
                    loss_sample,
                    [last_layer.weight, last_layer.bias],
                    retain_graph=False,
                )

                loss_gradients.append(
                    torch.cat((grads[1].unsqueeze(-1), grads[0]), dim=-1).float().cpu().detach().clone()
                )  # Concatenate bias grad and weight grads in the form [b,w]

            else:
                grads = torch.autograd.grad(loss_sample, last_layer.weight)
                loss_gradients.append(grads[0].float().cpu().detach().clone())

        return np.array(loss_gradients, dtype=np.float32)

    def generate_text(
        self,
        batch: Optional[HuggingfaceBatch] = None,
        num_samples: int = 1,
        max_new_tokens: int = 50,
        initial_temp: float = 1.0,
        final_temp: Optional[float] = None,
        top_k: int = 40,
    ) -> List[str]:
        if final_temp is None:
            final_temp = initial_temp

        use_decaying_temp = initial_temp != final_temp

        original_padding_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "left"

        # Fix 1: Ensure BOTH pad_token_id and pad_token are set for Fast Tokenizers
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            if batch is not None:
                texts = batch["text"]
                if not isinstance(texts, list):
                    texts = list(texts)

                # Fix 2: Fallback for broken custom model configs where max_length might be 0
                max_len = getattr(self.tokenizer, "model_max_length", 1024)
                if max_len is None or max_len <= 0 or max_len > 1_000_000:
                    max_len = 1024

                inputs = self.tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                )
            else:
                prompt = self.tokenizer.bos_token if self.tokenizer.bos_token is not None else ""
                inputs = self.tokenizer(prompt, return_tensors="pt")

            input_ids = inputs["input_ids"].to(self.device)
            attention_mask = inputs["attention_mask"].to(self.device)

            # Fix 3: Catch (batch_size, 0) tensors (e.g., from completely empty reviews) 
            # and insert a BOS token so `.generate` doesn't crash.
            if input_ids.shape[1] == 0:
                bos_id = self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else self.tokenizer.eos_token_id
                if bos_id is None:
                    bos_id = 0
                input_ids = torch.full((input_ids.shape[0], 1), bos_id, dtype=torch.long, device=self.device)
                attention_mask = torch.ones_like(input_ids)

        finally:
            self.tokenizer.padding_side = original_padding_side

        processors = LogitsProcessorList()
        if use_decaying_temp:
            processors.append(DecayingTemperatureWarper(initial_temp, final_temp, max_steps=max_new_tokens))
            hf_temperature = 1.0
        else:
            hf_temperature = initial_temp

        do_sample = hf_temperature > 0 or use_decaying_temp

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

        if do_sample:
            gen_kwargs["top_k"] = top_k
            gen_kwargs["temperature"] = hf_temperature

        if len(processors) > 0:
            gen_kwargs["logits_processor"] = processors

        with torch.no_grad():
            outputs = self.model.generate(**gen_kwargs)

        prompt_length = input_ids.shape[1]
        generated_tokens = outputs[:, prompt_length:]

        generated_texts = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        return generated_texts



    # def generate_text(
    #     self,
    #     batch: Optional[HuggingfaceBatch] = None,
    #     num_samples: int = 1,
    #     max_new_tokens: int = 50,
    #     initial_temp: float = 1.0,
    #     final_temp: Optional[float] = None,
    #     top_k: int = 40,
    # ) -> List[str]:
    #     """
    #     Generates text either unconditionally (from BOS) or continuing from provided prefixes.
    #     Supports both fixed and decaying temperature sampling.

    #     Parameters
    #     ----------
    #     batch : Optional[HuggingfaceBatch], default=None
    #         If provided, must contain a "text" key with a list of prefixes (prompts).
    #         If None, generates unconditionally using the model's BOS token.
    #     num_samples : int, default=1
    #         If batch is None, this is the total number of samples to generate.
    #         If batch is provided, this is the number of continuations to generate *per prefix*.
    #     max_new_tokens : int, default=50
    #         Maximum number of newly generated tokens (excluding the prompt).
    #     initial_temp : float, default=1.0
    #         Starting temperature for sampling.
    #     final_temp : Optional[float], default=None
    #         Final temperature. If None or equal to initial_temp, constant temperature is used.
    #     top_k : int, default=40
    #         Top-K sampling parameter. Set to 0 to disable.

    #     Returns
    #     -------
    #     generated_texts : List[str]
    #         The generated text continuations (excluding the provided prefixes).
    #     """
    #     if final_temp is None:
    #         final_temp = initial_temp

    #     use_decaying_temp = initial_temp != final_temp

    #     # Autoregressive batched generation requires LEFT padding.
    #     # We temporarily change the padding side and restore it afterwards.
    #     original_padding_side = self.tokenizer.padding_side
    #     self.tokenizer.padding_side = "left"

    #     # Ensure pad_token_id is set to avoid HF warnings
    #     if self.tokenizer.pad_token_id is None:
    #         self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    #     try:
    #         if batch is not None:
    #             # Generate from prefixes
    #             texts = batch["text"]
    #             if not isinstance(texts, list):
    #                 texts = list(texts)

    #             inputs = self.tokenizer(
    #                 texts,
    #                 return_tensors="pt",
    #                 padding=True,
    #                 truncation=True,
    #                 max_length=self.tokenizer.model_max_length,
    #             )
    #         else:
    #             # Generate unconditionally from BOS token
    #             prompt = self.tokenizer.bos_token if self.tokenizer.bos_token is not None else ""
    #             inputs = self.tokenizer(prompt, return_tensors="pt")

    #         input_ids = inputs["input_ids"].to(self.device)
    #         attention_mask = inputs["attention_mask"].to(self.device)

    #     finally:
    #         # Always restore the original padding configuration
    #         self.tokenizer.padding_side = original_padding_side

    #     # Setup logits processors
    #     processors = LogitsProcessorList()
    #     if use_decaying_temp:
    #         processors.append(DecayingTemperatureWarper(initial_temp, final_temp, max_steps=max_new_tokens))
    #         hf_temperature = 1.0  # Disable native HF temperature scaling since we apply our own
    #     else:
    #         hf_temperature = initial_temp

    #     do_sample = hf_temperature > 0 or use_decaying_temp

    #     # Base generation kwargs
    #     gen_kwargs = {
    #         "input_ids": input_ids,
    #         "attention_mask": attention_mask,
    #         "max_new_tokens": max_new_tokens,
    #         "do_sample": do_sample,
    #         "num_return_sequences": num_samples,
    #         "pad_token_id": self.tokenizer.pad_token_id,
    #         "eos_token_id": self.tokenizer.eos_token_id,
    #         "use_cache": True,
    #     }

    #     # Add sampling specifics if needed (HF throws errors if passed when do_sample=False)
    #     if do_sample:
    #         gen_kwargs["top_k"] = top_k
    #         gen_kwargs["temperature"] = hf_temperature

    #     if len(processors) > 0:
    #         gen_kwargs["logits_processor"] = processors

    #     # Execute generation
    #     with torch.no_grad():
    #         outputs = self.model.generate(**gen_kwargs)

    #     # Slice out the generated portion (removing the prompt)
    #     prompt_length = input_ids.shape[1]
    #     generated_tokens = outputs[:, prompt_length:]

    #     generated_texts = self.tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

    #     return generated_texts
