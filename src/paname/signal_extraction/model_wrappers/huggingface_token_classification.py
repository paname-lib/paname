# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal extraction for HuggingFace token classification models (e.g. NER)."""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    BatchEncoding,
    DataCollatorForTokenClassification,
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


class HuggingfaceTokenClassificationWrapper(
    LossModelWrapper[HuggingfaceBatch, HuggingfaceBatchLoss],
    LogitsModelWrapper[HuggingfaceBatch, HuggingfaceBatchLogits],
    LossGradientModelWrapper[HuggingfaceBatch, HuggingfaceBatchLossGradient],
):
    """Signal extractor for HuggingFace token classification models.

    This class provides a standardized interface to extract signals
    (logits, loss, loss gradients) from HuggingFace token classification
    models such as NER taggers.

    The input batch is expected to contain ``tokens`` (list of pre-tokenized
    words) and ``ner_tags`` (list of integer labels per word). Preprocessing
    handles the word-to-subtoken alignment: only the first subtoken of each
    word receives the original label; special tokens and continuation
    subtokens are assigned ``-100`` so they are ignored by the loss.

    Parameters
    ----------

    model : PreTrainedModel
        A HuggingFace model for token classification.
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
        self.data_collator = DataCollatorForTokenClassification(self.tokenizer)
        self.custom_preprocess_batch = custom_preprocess_batch

    def _preprocess(self, batch: HuggingfaceBatch) -> BatchEncoding:
        """Tokenize and align labels for the batch.

        Parameters
        ----------

        batch : HuggingfaceBatch
            A batch containing ``tokens`` and ``ner_tags`` keys.

        Returns
        -------

        result : BatchEncoding
            Tokenized batch with aligned ``labels``, padded and collated.
        """
        if self.custom_preprocess_batch:
            return self.custom_preprocess_batch(batch)
        return self._preprocess_batch(batch)

    def _preprocess_batch(self, batch: HuggingfaceBatch) -> BatchEncoding:
        """Default preprocessing: tokenize pre-split words and align NER labels.

        Parameters
        ----------

        batch : HuggingfaceBatch
            A batch containing ``tokens`` (list[list[str]]) and ``ner_tags``
            (list[list[int]]).

        Returns
        -------

        result : BatchEncoding
            Tokenized and collated batch with aligned ``labels``.
        """
        tokens = batch["tokens"]
        ner_tags = batch["ner_tags"]

        if not isinstance(tokens, list):
            tokens = list(tokens)
        if not isinstance(ner_tags, list):
            ner_tags = list(ner_tags)

        tokenized_inputs = self.tokenizer(
            tokens,
            truncation=True,
            is_split_into_words=True,
            padding=True,
            max_length=self.tokenizer.model_max_length,
        )

        # Align labels to subtokens
        aligned_labels = []
        for i, label_seq in enumerate(ner_tags):
            word_ids = tokenized_inputs.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(label_seq[word_idx])
                else:
                    label_ids.append(-100)
                previous_word_idx = word_idx
            aligned_labels.append(label_ids)

        tokenized_inputs["labels"] = aligned_labels

        # Collate (pad to same length within batch)
        features = [{k: tokenized_inputs[k][i] for k in tokenized_inputs} for i in range(len(tokens))]  # type: ignore
        collated = self.data_collator(features)
        return collated

    def get_loss(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLoss:
        """Compute per-sample cross-entropy loss.

        Parameters
        ----------

        batch : HuggingfaceBatch
            A batch containing ``tokens`` and ``ner_tags``.

        Returns
        -------

        losses : HuggingfaceBatchLoss
            Loss for each sequence in the batch.
        """
        preprocessed = self._preprocess(batch)
        x = preprocessed["input_ids"].to(self.device)  # type: ignore
        y = preprocessed["labels"].to(self.device)  # type: ignore
        attention_mask = preprocessed["attention_mask"].to(self.device)  # type: ignore

        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
            y_hat = output["logits"]

        # y_hat: (batch, seq_len, num_labels), y: (batch, seq_len)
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
            A batch containing ``tokens`` and ``ner_tags``.

        Returns
        -------

        logits : HuggingfaceBatchLogits
            Logits of shape (batch, seq_len, num_labels).
        """
        preprocessed = self._preprocess(batch)
        x = preprocessed["input_ids"].to(self.device)  # type: ignore
        attention_mask = preprocessed["attention_mask"].to(self.device)  # type: ignore

        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
        return output["logits"].float().cpu().detach().numpy()

    def get_loss_gradient_wrt_last_layer(self, batch: HuggingfaceBatch) -> HuggingfaceBatchLossGradient:
        """Compute the gradient of the loss w.r.t. the model's last layer.

        Parameters
        ----------

        batch : HuggingfaceBatch
            A batch containing ``tokens`` and ``ner_tags``.

        Returns
        -------

        loss_gradients : HuggingfaceBatchLossGradient
            Concatenated [bias, weights] gradients for each sample.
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
        x = preprocessed["input_ids"].to(self.device)  # type: ignore
        y = preprocessed["labels"].to(self.device)  # type: ignore
        attention_mask = preprocessed["attention_mask"].to(self.device)  # type: ignore

        output = self.model(input_ids=x, attention_mask=attention_mask)
        y_hat = output["logits"]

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
