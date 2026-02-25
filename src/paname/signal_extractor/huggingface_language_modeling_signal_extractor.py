# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal extraction for HuggingFace language models."""

from typing import TypedDict

import numpy as np
import torch
import torch.nn as nn
from transformers import PreTrainedModel

from paname.signal_extractor.base import LogitsEstimator, LossEstimator


class HuggingfaceBatch(TypedDict):
    """Wrapper class for HuggingFace Transformers inputs."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor


HuggingfaceBatchLoss = np.ndarray
HuggingfaceBatchLogits = np.ndarray


class HuggingfaceLanguageModelingSignalExtractor(
    LossEstimator[HuggingfaceBatch, HuggingfaceBatchLoss], LogitsEstimator[HuggingfaceBatch, HuggingfaceBatchLogits]
):
    """Signal extractor for HuggingFace language models.

    Parameters
    ----------
    model : PreTrainedModel
        Target model.
    mlm : bool, default=False
        If set to ``True``, the target model is treated as a masked language model.
        Otherwise, it is treated as a causal language model.
    device : str, default=``"auto"``
        PyTorch device onto which the model is loaded.
        If set to ``"auto"``, the device name is set to ``"cuda"`` if a CUDA
        device is detected and ``"cpu"`` otherwise.

    Attributes
    ----------
    criterion : callable
        Loss function (set to ``torch.nn.CrossEntropyLoss()`` by default).
    """

    def __init__(self, model: PreTrainedModel, mlm: bool = False, device: str = "auto"):
        self.model = model
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        self.model.to(self.device)  # type: ignore
        # TODO multi gpu
        self.model.eval()
        self.criterion = nn.CrossEntropyLoss()
        self.mlm = mlm

    def get_loss(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLoss:
        """Computes the loss for each sample in the batch, returned as a 1D array.

        Parameters
        ----------
        batch : HuggingFaceBatch
            Input samples.

        Returns
        -------
        batch_loss : ndarray of shape (n_samples,)
            Loss for each input sample.
        """
        x = batch.get("input_ids").to(self.device)
        y = batch.get("labels").to(self.device)
        attention_mask = batch.get("attention_mask").to(self.device)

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
            losses.append(loss_sample.detach().item())

        return np.array(losses, dtype=np.float32)

    def get_logits(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLogits:
        """Computes logits for each sample in the batch.

        Parameters
        ----------
        batch : HuggingFaceBatch
            Input samples.

        Returns
        -------
        batch_logits : ndarray of shape (n_samples, seq_len, vocab_size)
            Logits for each input sample.
        """
        x = batch.get("input_ids").to(self.device)
        attention_mask = batch.get("attention_mask").to(self.device)

        # forward pass
        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)

        return output["logits"].cpu().detach().numpy()
