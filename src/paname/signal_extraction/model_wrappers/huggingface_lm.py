# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
"""Signal extraction for HuggingFace language models."""

from collections.abc import Callable
from typing import List

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    BatchEncoding,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
)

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


class BaseHuggingfaceLMWrapper(
    LossModelWrapper[HuggingfaceBatch, HuggingfaceBatchLoss],
    LogitsModelWrapper[HuggingfaceBatch, HuggingfaceBatchLogits],
    LossGradientModelWrapper[HuggingfaceBatch, HuggingfaceBatchLossGradient],
):
    """Mixin model wrapper for HuggingFace language models (both MLM and CLM).

    Provides standardized interfaces for extracting logits, loss, and
    loss gradients. Should be subclassed for specific LM types (Causal vs Masked).
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        mlm: bool,
        custom_preprocess_batch: Callable = None,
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
        self.tokenizer = tokenizer
        self.data_collator = DataCollatorForLanguageModeling(self.tokenizer, mlm=mlm)
        self.custom_preprocess_batch = custom_preprocess_batch

    def _prepare_logits_and_labels(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Align logits and labels for loss computation (implemented in subclasses)."""
        raise NotImplementedError("Subclasses must implement this method.")

    def _preprocess(self, batch: HuggingfaceBatch) -> BatchEncoding:
        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)
        else:
            return self._preprocess_batch(batch)

    def _preprocess_batch(self, batch: HuggingfaceBatch) -> BatchEncoding:
        texts = batch["text"]
        if not isinstance(texts, list):
            texts = list(texts)

        result = self.tokenizer(texts, truncation=True, padding=True, max_length=self.tokenizer.model_max_length)

        result_collated = self.data_collator(result["input_ids"])
        for key in result_collated:
            result[key] = result_collated[key]

        return result

    def get_logits(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLogits:
        preprocessed_batch = self._preprocess(batch)

        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore
        attention_mask = torch.tensor(preprocessed_batch["attention_mask"], device=self.device)

        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
        return output["logits"].float().cpu().detach().numpy()

    def get_loss(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLoss:
        preprocessed_batch = self._preprocess(batch)
        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore
        y = preprocessed_batch["labels"].to(self.device)  # type: ignore
        attention_mask = torch.tensor(preprocessed_batch["attention_mask"], device=self.device)

        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
            y_hat = output["logits"]

        # Delegate shifting / aligning to subclasses
        y_hat, y = self._prepare_logits_and_labels(y_hat, y)

        losses = []
        for i in range(x.size(0)):
            loss_sample = self.criterion(y_hat[i], y[i])
            losses.append(loss_sample.float().detach().item())

        return np.array(losses, dtype=np.float32)

    def get_loss_gradient_wrt_last_layer(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLossGradient:
        last_layer = None
        for _, module in reversed(list(self.model.named_modules())):
            params = list(module.parameters(recurse=False))
            if any(p.requires_grad for p in params):
                last_layer = module
                break
        assert isinstance(last_layer, torch.nn.Linear), "Expected last layer to be an instance of torch.nn.Linear"

        for p in self.model.parameters():
            p.requires_grad = False
        for p in last_layer.parameters():
            p.requires_grad = True

        preprocessed_batch = self._preprocess(batch)
        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore
        y = preprocessed_batch["labels"].to(self.device).clone()  # type: ignore
        attention_mask = torch.tensor(preprocessed_batch["attention_mask"], device=self.device)

        for id in self.tokenizer.all_special_ids + [self.tokenizer.pad_token_id]:
            y[y == id] = -100

        output = self.model(input_ids=x, attention_mask=attention_mask)
        y_hat = output.logits if hasattr(output, "logits") else output[0]

        # Delegate shifting / aligning to subclasses
        y_hat, y = self._prepare_logits_and_labels(y_hat, y)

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
                )
            else:
                grads = torch.autograd.grad(loss_sample, last_layer.weight)
                loss_gradients.append(grads[0].float().cpu().detach().clone())

        return np.array(loss_gradients, dtype=np.float32)


## Subclasses


class HuggingfaceMaskedLMWrapper(BaseHuggingfaceLMWrapper):
    """Signal extractor for HuggingFace Masked Language Models (e.g. BERT)."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        custom_preprocess_batch: Callable = None,
        device: str = "auto",
    ):
        super().__init__(model, tokenizer, mlm=True, custom_preprocess_batch=custom_preprocess_batch, device=device)

    def _prepare_logits_and_labels(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return logits, labels


class HuggingfaceCausalLMWrapper(
    BaseHuggingfaceLMWrapper,
    CausalProbsModelWrapper[HuggingfaceBatch, HuggingfaceBatchCausalProbs],
):
    """Signal extractor for HuggingFace Causal Language Models (e.g. GPT, Llama)."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        custom_preprocess_batch: Callable = None,
        device: str = "auto",
    ):
        super().__init__(model, tokenizer, mlm=False, custom_preprocess_batch=custom_preprocess_batch, device=device)

    def _prepare_logits_and_labels(
        self, logits: torch.Tensor, labels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Shift for causal prediction setup
        return logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()

    def get_causal_probs(self, batch: HuggingfaceBatch, stride: int = 512) -> HuggingfaceBatchCausalProbs:
        preprocessed_batch = self._preprocess(batch)

        batch_size = preprocessed_batch["input_ids"].shape[0]  # type: ignore
        log_likelihoods = []

        for i in range(batch_size):
            seq_len = preprocessed_batch["input_ids"][i].shape[0]  # type: ignore

            prev_end_loc = 0
            token_log_likelihoods = []
            for begin_loc in range(0, seq_len, stride):
                end_loc = min(begin_loc + self.tokenizer.model_max_length, seq_len)
                trg_len = end_loc - prev_end_loc

                input_ids = preprocessed_batch["input_ids"][i].unsqueeze(0).to(self.device)  # type: ignore
                input_ids = input_ids[:, begin_loc:end_loc]
                attention_mask = torch.tensor(
                    preprocessed_batch["attention_mask"][i], device=self.device  # type: ignore
                )
                attention_mask = attention_mask[begin_loc:end_loc]

                target_ids = input_ids.clone()
                target_ids[:, :-trg_len] = -100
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
                # Fixed a minor bug here from the original script: `log_likelihoods` is a list,
                # you cannot write log_likelihoods[i] = 0.0 directly when building the list.
                log_likelihoods.append(0.0)
                continue

            log_likelihoods.append(torch.cat(token_log_likelihoods).cpu().float().detach().numpy())

        return log_likelihoods
