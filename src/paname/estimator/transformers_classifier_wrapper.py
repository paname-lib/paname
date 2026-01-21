# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT


from typing import TypedDict

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizer

from paname.estimator.base import LogitsEstimator, LossEstimator


class TransformersBatch(TypedDict):
    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor


TransformersBatchLoss = np.ndarray
TransformersBatchLogits = np.ndarray
TransformersBatchPerplexity = np.ndarray


class TransformersClassifierWrapper(
    LossEstimator[TransformersBatch, TransformersBatchLoss], LogitsEstimator[TransformersBatch, TransformersBatchLogits]
):
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer, mlm: bool = False, device: str = "auto"):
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
        self.tokenizer = tokenizer

    def get_loss(self, batch: TransformersBatch, context_len: int = 0) -> TransformersBatchLoss:
        """
        Standardized access to the loss

        :param batch: input batch made of input_ids, labels and attention_mask
        :type batch: TransformersBatch
        :param context_len: length of the context (not taken into account for the loss)
        :type context_len: int
        :return: loss (self.criterion) for each individual sequence in the input batch
        :rtype: TransformersBatchLoss
        """
        x = batch.get("input_ids").to(self.device)
        y = batch.get("labels").to(self.device)
        y[:, :context_len] = -100
        attention_mask = batch.get("attention_mask").to(self.device)

        # forward pass
        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)
            y_hat = output["logits"]

        if not self.mlm:
            # Shift for causal prediction setup
            y_hat = y_hat[..., :-1, :].contiguous()
            y = y[..., 1:].contiguous()

        # padding tokens are excluded from the loss computation
        y[y == self.tokenizer.pad_token_id] = -100
        losses = []
        for i in range(x.size(0)):
            loss_sample = self.criterion(y_hat[i], y[i])
            losses.append(loss_sample.detach().item())

        return np.array(losses, dtype=np.float32)

    def get_logits(self, batch: TransformersBatch) -> TransformersBatchLogits:
        """
        Standardized access to the logits

        :param batch: input batch made of features and labels
        :type batch: TransformersBatchLoss
        :return: logits of the model for each token in the input batch
        :rtype: TransformersBatchLogits
        """
        x = batch.get("input_ids").to(self.device)
        attention_mask = batch.get("attention_mask").to(self.device)

        # forward pass
        with torch.no_grad():
            output = self.model(input_ids=x, attention_mask=attention_mask)

        return output["logits"].cpu().detach().numpy()

    def get_perplexity(self, batch: TransformersBatch, stride: int = 512) -> TransformersBatchPerplexity:
        """
        Standardized access to the perplexity for one sequence.
        See: https://huggingface.co/docs/transformers/perplexity

        :param batch: input batch made of input_ids, labels and attention_mask.
            The batch must contain only one sequence i.e. its shape is (1,seq_len).
        :type batch: TransformersBatch
        :param stride: Size of the context window, must be less than self.model's context length.
        :type batch: TransformersBatch
        :return: perplexity for each individual sequence in the input batch
        :rtype: TransformersBatchPerplexity
        """
        if self.mlm:
            raise ValueError(
                "Perplexity applies specifically to causal language models\
                and is not well defined for masked language models like BERT."
            )

        assert batch["input_ids"].size(0) == 1, "Perplexity can only be computed on batch of one sequence."

        seq_len = batch["input_ids"].size(1)

        nll_sum = 0.0
        n_tokens = 0
        prev_end_loc = 0
        for begin_loc in tqdm(range(0, seq_len, stride)):
            end_loc = min(begin_loc + self.tokenizer.model_max_length, seq_len)
            trg_len = end_loc - prev_end_loc  # may be different from stride on last loop
            input_ids = batch["input_ids"][:, begin_loc:end_loc].to(self.device)
            target_ids = input_ids.clone()
            target_ids[:, :-trg_len] = -100
            # padding tokens are excluded from the loss computation
            target_ids[target_ids == self.tokenizer.pad_token_id] = -100

            with torch.no_grad():
                outputs = self.model(input_ids, labels=target_ids)

                # loss is calculated using CrossEntropyLoss which averages over valid labels
                # N.B. the model only calculates loss over trg_len - 1 labels, because it internally shifts the labels
                # to the left by 1.
                neg_log_likelihood = outputs.loss

            # Accumulate the total negative log-likelihood and the total number of tokens
            num_valid_tokens = (target_ids != -100).sum().item()  # number of valid tokens in target_ids
            batch_size = target_ids.size(0)
            num_loss_tokens = num_valid_tokens - batch_size  # subtract batch_size due to internal label shift
            nll_sum += neg_log_likelihood * num_loss_tokens
            n_tokens += num_loss_tokens

            prev_end_loc = end_loc
            if end_loc == seq_len:
                break

        avg_nll = nll_sum / n_tokens
        # average negative log-likelihood per token

        return torch.exp(avg_nll).cpu().detach().numpy()  # type: ignore
