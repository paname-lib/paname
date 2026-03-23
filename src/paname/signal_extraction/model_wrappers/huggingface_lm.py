# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Signal extraction for HuggingFace language models."""

from collections.abc import Callable

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from transformers import (
    BatchEncoding,
    BertForMaskedLM,
    DataCollatorForLanguageModeling,
    DistilBertForMaskedLM,
    PreTrainedModel,
    PreTrainedTokenizer,
    RobertaForMaskedLM,
)

from paname.signal_extraction.model_wrappers.base import (
    EmbeddingsModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
    PerplexityModelWrapper,
)


HuggingfaceBatch = Dataset | dict
HuggingfaceBatchLoss = np.ndarray
HuggingfaceBatchLogits = np.ndarray
HuggingfaceBatchLossGradient = np.ndarray
HuggingfaceBatchPerplexity = np.ndarray
HuggingfaceBatchEmbeddings = np.ndarray


class HuggingfaceLanguageModelingWrapper(
    LossModelWrapper[HuggingfaceBatch, HuggingfaceBatchLoss],
    LogitsModelWrapper[HuggingfaceBatch, HuggingfaceBatchLogits],
    PerplexityModelWrapper[HuggingfaceBatch, HuggingfaceBatchPerplexity],
    LossGradientModelWrapper[HuggingfaceBatch, HuggingfaceBatchLossGradient],
    EmbeddingsModelWrapper[HuggingfaceBatch, HuggingfaceBatchEmbeddings],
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

    def get_perplexity(self, batch: HuggingfaceBatch, stride: int = 512) -> HuggingfaceBatchPerplexity:
        """Compute perplexity for each sequence in the batch.

        See: https://huggingface.co/docs/transformers/perplexity

        Parameters
        ----------

        batch : HuggingfaceBatch
            Input batch made of input_ids, labels and attention_mask.
        stride : int, default=512
            Size of the context window, must be less than self.model's context length.

        Returns
        -------

        perplexities : HuggingfaceBatchPerplexity
            Perplexity for each individual sequence in the input batch.
        """
        # TODO this is the reason there should be a subclass, MLM is not PerplexityModelWrapper while CLM is.
        if self.mlm:
            raise ValueError(
                "Perplexity applies specifically to causal language models "
                "and is not well defined for masked language models like BERT."
            )

        preprocessed_batch = self._preprocess(batch)

        batch_size = preprocessed_batch["input_ids"].shape[0]  # type: ignore

        perplexities = np.zeros(batch_size)

        for i in range(batch_size):

            seq_len = preprocessed_batch["input_ids"][i].shape[0]  # type: ignore

            nll_sum = 0.0
            n_tokens = 0
            prev_end_loc = 0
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
                    outputs = self.model(input_ids, attention_mask=attention_mask, labels=target_ids)

                    # loss is calculated using CrossEntropyLoss which averages over valid labels
                    # N.B. the model only calculates loss over trg_len - 1 labels, because it internally shifts the
                    # labels to the left by 1.
                    neg_log_likelihood = outputs.loss

                # Accumulate the total negative log-likelihood and the total number of tokens
                num_valid_tokens = (target_ids != -100).sum().item()  # number of valid tokens in target_ids
                # subtract target_ids size due to internal label shift
                num_loss_tokens = num_valid_tokens - target_ids.size(0)
                nll_sum += neg_log_likelihood * num_loss_tokens
                n_tokens += num_loss_tokens

                prev_end_loc = end_loc
                if end_loc == seq_len:
                    break

            avg_nll = nll_sum / n_tokens
            # average negative log-likelihood per token

            perplexities[i] = torch.exp(avg_nll).squeeze().cpu().detach().numpy()  # type: ignore

        return perplexities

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

    def get_embeddings(self, batch: HuggingfaceBatch) -> HuggingfaceBatchEmbeddings:
        """
        Standardized access to the embeddings.

        :param batch: a batch containing a `text` column
        :type batch: HuggingfaceBatch
        :return: embedding of the model for each token in the input batch
        :rtype: HuggingfaceBatchEmbeddings
        """

        # TODO faire mieux: ajouter des modeles ou trouver une généralisation ?
        if isinstance(self.model, BertForMaskedLM):
            model_embed = self.model.bert.embeddings
        elif isinstance(self.model, DistilBertForMaskedLM):
            model_embed = self.model.distilbert.embeddings
        elif isinstance(self.model, RobertaForMaskedLM):
            model_embed = self.model.roberta.embeddings
        else:
            raise NotImplementedError(f"Cannot access embeddings for type {type(self.model)}!")

        preprocessed_batch = self._preprocess(batch)

        x = preprocessed_batch["input_ids"].to(self.device)  # type: ignore

        with torch.no_grad():
            embeddings = model_embed(x)

        return embeddings.cpu().detach().numpy()
