# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Abstract base class for HuggingFace model wrappers.

Provides shared implementations for loss, logits, and loss gradient extraction.
Subclasses must implement ``_preprocess_batch`` and may override
``_prepare_logits_and_labels`` / ``_prepare_gradient_labels`` for task-specific behavior.
"""

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable

import torch
import torch.nn as nn
from transformers import (
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from paname.signal_extraction.model_wrappers.base import LogitsModelWrapper, LossGradientModelWrapper, LossModelWrapper
from paname.typing import ArraySignalBatch, ScalarSignalBatch, TextBatch
from paname.utils.device import resolve_device


logger = logging.getLogger(__name__)


class AbstractHuggingfaceWrapper(
    LossModelWrapper[TextBatch],
    LogitsModelWrapper[TextBatch],
    LossGradientModelWrapper[TextBatch],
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
    device : str or torch.device, default="auto"
        Device to map the model to (e.g., "auto", "cpu", "cuda", "mps").
        Models already dispatched via ``hf_device_map`` are left in place.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        custom_preprocess_batch: Callable | None = None,
        device: str | torch.device = "auto",
    ):
        self.model = model
        if not getattr(self.model, "hf_device_map", None):
            self.device = resolve_device(device)
            self.model.to(self.device)  # type: ignore
        else:
            if device != "auto":
                logger.warning(
                    "Model already has `hf_device_map`; ignoring explicit device=%r to preserve Accelerate placement.",
                    device,
                )
            hook = getattr(self.model, "_hf_hook", None)
            exec_device = getattr(hook, "execution_device", None)
            if isinstance(exec_device, int):
                self.device = torch.device(f"cuda:{exec_device}")
            elif exec_device is not None:
                self.device = torch.device(exec_device)
            else:
                self.device = self.model.device
        self.model.eval()
        self.criterion = nn.CrossEntropyLoss(reduction="mean", ignore_index=-100)
        self.tokenizer = tokenizer
        self.custom_preprocess_batch = custom_preprocess_batch

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def _preprocess(self, batch: TextBatch) -> BatchEncoding:
        """Dispatch to custom or default preprocessing.

        Parameters
        ----------

        batch : TextBatch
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
    def _preprocess_batch(self, batch: TextBatch) -> BatchEncoding:
        """Task-specific default preprocessing. Must be implemented by subclasses."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Hooks for task-specific behaviour (MLM vs CLM)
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
    # Signal extraction (factorized for child-classes)
    # ------------------------------------------------------------------

    def get_loss(self, batch: TextBatch) -> ScalarSignalBatch:
        """Compute per-sample cross-entropy loss.

        Parameters
        ----------

        batch : TextBatch
            Input batch.

        Returns
        -------

        losses : BatchValueSignal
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

        per_token_cross_entropy = torch.nn.functional.cross_entropy(
            y_hat.transpose(1, 2), y, reduction="none", ignore_index=-100
        )
        valid_mask = y != -100

        # Calculate the mean loss per sequence on the GPU natively
        losses = per_token_cross_entropy.sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)

        return losses.float().cpu().numpy()

    def get_logits(self, batch: TextBatch) -> ArraySignalBatch:
        """Compute per-token logits.

        Parameters
        ----------

        batch : TextBatch
            Input batch.

        Returns
        -------

        logits : BatchArraySignal
            Model logits for each token in the batch.
        """
        preprocessed = self._preprocess(batch)
        x = self._to_device_tensor(preprocessed["input_ids"])  # type: ignore
        attention_mask = self._to_device_tensor(preprocessed["attention_mask"])  # type: ignore

        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
        return output["logits"].float().cpu().detach().numpy()

    def get_loss_gradient_wrt_last_layer(self, batch: TextBatch) -> ArraySignalBatch:
        """Compute the gradient of the loss w.r.t. the model's last layer.
        Assumes last layer is linear.

        Parameters
        ----------

        batch : TextBatch
            Input batch.

        Returns
        -------

        loss_gradients : ArraySignalBatch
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

        preprocessed = self._preprocess(batch)
        x = self._to_device_tensor(preprocessed["input_ids"])  # type: ignore
        y = self._to_device_tensor(preprocessed["labels"]).clone()  # type: ignore
        attention_mask = self._to_device_tensor(preprocessed["attention_mask"])  # type: ignore
        y = self._prepare_gradient_labels(y)

        # Hook to Intercept input to last layer without tracking graph
        hook_inputs = []

        def hook(_module, inputs, _output):
            hook_inputs.append(inputs[0].detach())

        handle = last_layer.register_forward_hook(hook)

        # Run completely without gradients to save VRAM, hook will catch last layer inputs
        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
            y_hat = output["logits"].detach()
        handle.remove()

        hidden_states = hook_inputs[0]  # Shape: [Batch, SeqLen, HiddenSize]

        # Compute gradients of loss wrt logits directly
        y_hat.requires_grad = True
        y_hat_shifted, y_shifted = self._prepare_logits_and_labels(y_hat, y)

        loss_matrix = torch.nn.functional.cross_entropy(
            y_hat_shifted.transpose(1, 2), y_shifted, reduction="none", ignore_index=-100
        )
        valid_mask = y_shifted != -100
        loss_per_sample = loss_matrix.sum(dim=1) / valid_mask.sum(dim=1).clamp(min=1)

        # Because loss_per_sample[i] is independent, summing them gives
        # the exact per-sample gradient wrt the original unshifted logits
        grad_y_hat = torch.autograd.grad(loss_per_sample.sum(), y_hat)[0]

        # Compute per-sample weight gradients via simple Batched MatMul
        # grad_y_hat^T (Batch, Vocab, SeqLen) @ hidden_states (Batch, SeqLen, Hidden) -> (Batch, Vocab, Hidden)
        with torch.no_grad():
            grad_W = torch.bmm(grad_y_hat.transpose(1, 2), hidden_states)

            if last_layer.bias is not None:
                grad_b = grad_y_hat.sum(dim=1).unsqueeze(-1)  # Shape: [Batch, Vocab, 1]
                loss_gradients = torch.cat((grad_b, grad_W), dim=-1)
            else:
                loss_gradients = grad_W

        return loss_gradients.float().cpu().numpy()
