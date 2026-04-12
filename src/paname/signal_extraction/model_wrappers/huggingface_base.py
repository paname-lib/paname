# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Abstract base class for HuggingFace model wrappers.

Provides shared implementations for loss, logits, and loss gradient extraction.
Subclasses must implement ``_preprocess_batch`` and may override
``_prepare_logits_and_labels`` / ``_prepare_gradient_labels`` for task-specific behavior.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from paname.signal_extraction.model_wrappers.base import (
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
)


HuggingfaceBatch = Dataset | dict
HuggingfaceBatchLoss = np.ndarray
HuggingfaceBatchLogits = np.ndarray
HuggingfaceBatchLossGradient = np.ndarray
HuggingfaceBatchCausalProbs = list[np.ndarray]


class AbstractHuggingfaceWrapper(
    LossModelWrapper[HuggingfaceBatch, HuggingfaceBatchLoss],
    LogitsModelWrapper[HuggingfaceBatch, HuggingfaceBatchLogits],
    LossGradientModelWrapper[HuggingfaceBatch, HuggingfaceBatchLossGradient],
    ABC,
):
    """Abstract base for all HuggingFace model wrappers.

    Parameters
    ----------

    model : PreTrainedModel
        The HuggingFace pretrained model.
    tokenizer : PreTrainedTokenizer
        The tokenizer associated with the model.
    custom_preprocess_batch : Callable or None, default=None
        Optional custom preprocessing function.
    device : str, default="auto"
        Device to map the model to (e.g., "auto", "cpu", "cuda").
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        custom_preprocess_batch: Callable | None = None,
        device: str = "auto",
    ):
        self.model = model
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        self.model.to(self.device)  # type: ignore
        self.model.eval()
        self.criterion = nn.CrossEntropyLoss(reduction="mean", ignore_index=-100)
        self.tokenizer = tokenizer
        self.custom_preprocess_batch = custom_preprocess_batch

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def _preprocess(self, batch: HuggingfaceBatch) -> BatchEncoding:
        """Dispatch to custom or default preprocessing.

        Parameters
        ----------

        batch : HuggingfaceBatch
            Raw input batch.

        Returns
        -------

        result : BatchEncoding
            Tokenized and collated batch ready for the model.
        """
        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)
        return self._preprocess_batch(batch)

    @abstractmethod
    def _preprocess_batch(self, batch: HuggingfaceBatch) -> BatchEncoding:
        """Task-specific default preprocessing. Must be implemented by subclasses."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Hooks for task-specific behaviour
    # ------------------------------------------------------------------

    def _prepare_logits_and_labels(self, y_hat: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Override to apply task-specific logit/label transformations (e.g. causal shift)."""
        return y_hat, y

    def _prepare_gradient_labels(self, y: torch.Tensor) -> torch.Tensor:
        """Override to mask additional label tokens before gradient computation."""
        return y

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _to_device_tensor(self, data: torch.Tensor | list) -> torch.Tensor:
        """Move *data* to ``self.device``, converting from list if needed."""
        if isinstance(data, torch.Tensor):
            return data.to(self.device)
        return torch.tensor(data, device=self.device)

    # ------------------------------------------------------------------
    # Signal extraction
    # ------------------------------------------------------------------

    def get_loss(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLoss:
        """Compute per-sample cross-entropy loss.

        Parameters
        ----------

        batch : HuggingfaceBatch
            Input batch.

        Returns
        -------

        losses : HuggingfaceBatchLoss
            Loss for each sequence in the batch.
        """
        preprocessed = self._preprocess(batch)
        x = self._to_device_tensor(preprocessed["input_ids"])  # type: ignore
        y = self._to_device_tensor(preprocessed["labels"])  # type: ignore
        attention_mask = self._to_device_tensor(preprocessed["attention_mask"])  # type: ignore

        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
            y_hat = output["logits"]

        y_hat, y = self._prepare_logits_and_labels(y_hat, y)

        losses = []
        for i in range(x.size(0)):
            loss_sample = self.criterion(y_hat[i], y[i])
            losses.append(loss_sample.float().detach().item())

        return np.array(losses, dtype=np.float32)

    def get_logits(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLogits:
        """Compute per-token logits.

        Parameters
        ----------

        batch : HuggingfaceBatch
            Input batch.

        Returns
        -------

        logits : HuggingfaceBatchLogits
            Model logits for each token in the batch.
        """
        preprocessed = self._preprocess(batch)
        x = self._to_device_tensor(preprocessed["input_ids"])  # type: ignore
        attention_mask = self._to_device_tensor(preprocessed["attention_mask"])  # type: ignore

        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
        return output["logits"].float().cpu().detach().numpy()

    def get_loss_gradient_wrt_last_layer(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLossGradient:
        """Compute the gradient of the loss w.r.t. the model's last layer.

        Parameters
        ----------

        batch : HuggingfaceBatch
            Input batch.

        Returns
        -------

        loss_gradients : HuggingfaceBatchLossGradient
            [bias, weights]-concatenated gradients for each sample in the batch.
        """
        # Find last trainable linear layer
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

        preprocessed = self._preprocess(batch)
        x = self._to_device_tensor(preprocessed["input_ids"])  # type: ignore
        y = self._to_device_tensor(preprocessed["labels"]).clone()  # type: ignore
        attention_mask = self._to_device_tensor(preprocessed["attention_mask"])  # type: ignore

        y = self._prepare_gradient_labels(y)

        output = self.model(input_ids=x, attention_mask=attention_mask)
        y_hat = output["logits"]

        y_hat, y = self._prepare_logits_and_labels(y_hat, y)

        loss_gradients = []
        for i in range(x.size(0)):
            last_layer.zero_grad()
            loss_sample = self.criterion(y_hat[i], y[i])
            if last_layer.bias is not None:
                grads = torch.autograd.grad(
                    loss_sample,
                    [last_layer.weight, last_layer.bias],
                    retain_graph=True,
                )
                loss_gradients.append(
                    torch.cat((grads[1].unsqueeze(-1), grads[0]), dim=-1).float().cpu().detach().clone()
                )
            else:
                grads = torch.autograd.grad(loss_sample, last_layer.weight, retain_graph=True)
                loss_gradients.append(grads[0].float().cpu().detach().clone())

        return np.array(loss_gradients, dtype=np.float32)
