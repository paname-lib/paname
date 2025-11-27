# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
# SPDX-FileCopyrightText: 2025 CNIL <>
# SPDX-FileCopyrightText: 2025 ANSSI <>
# SPDX-FileCopyrightText: 2025 INRIA <>
#
# SPDX-License-Identifier: MIT

from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

#from paname.estimator.base_estimator import WrappedTargetModel
#from paname.estimator.modelaccess_mixins import ClosedWeightsModelMixin
# from paname.estimator.trainer import Finetuner


class HuggingfaceCLM():
    def __init__(self, model, tokenizer=None):

        self.model = model
        self.finetuner = None

        # Tokenizer
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model.name_or_path)
        self.tokenizer = tokenizer

        # Tokenizer resort to truncation (and thus padding to text smaller than truncation size).
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            model.config.pad_token_id = model.config.eos_token_id

    ## Common private methods

    def _transform(self, text):
        """Preprocessing with tokenizer"""
        return self.tokenizer(text, return_tensors="pt", truncation=True, padding="max_length", max_length=16)

    def _get_output(self, text, reduction=None) -> tuple[Any, Any]:  # TODO type the huggingface ?
        """Preprocess & apply model. TODO are there cases where we need to cache ?"""

        # Preprocess
        X_tokenized = self._transform(text)
        labels = X_tokenized.input_ids

        # Compute model outputs
        outputs = self.model(**X_tokenized, labels=labels)
        return outputs, labels

    ## Signals

    def get_loss(self, x: str, y: Any = None) -> np.ndarray:
        assert y is None
        return np.array([self._get_output(text)[0].loss.detach().numpy() for text in x])

    def get_logits(self, x: str) -> np.ndarray:
        raise NotImplementedError

    def get_probabilities(self, x: str) -> np.ndarray:
        raise NotImplementedError

    ## Specific for autoregressive models, per token signals => 2D np.ndarray as outputs

    def get_loss_per_token(self, X, y=None) -> np.ndarray:

        # Only for one text for now
        raise NotImplementedError

        # TODO for now
        # assert y is None

        # outputs, labels = self._get_output(X)

        # shift_logits = outputs.logits[..., :-1, :].contiguous()
        # shift_labels = labels[..., 1:].contiguous()
        # from torch.nn import CrossEntropyLoss

        # loss_fct = CrossEntropyLoss(reduction="none")
        # loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        # return loss.view(shift_labels.size()).detach().numpy()

    def get_logits_per_token(self, x: str):
        """Note : for autoregressive modls, logits per token"""

        outputs, _ = self._get_output(x)
        return outputs.logits.detach().numpy()

    def get_probabilities_per_token(self, x: str):
        """Note : for autoregressive modls, probabilities per token"""

        outputs, _ = self._get_output(x)
        probabilities = torch.softmax(outputs.logits, dim=2)

        return probabilities.detach().numpy()

    ## Model Instrumentation

    def generate(self, text_prompt, max_new_tokens=12):
        """TODO is this a model signal (prediction ?)"""

        # Tokenize without padding
        inputs = self.tokenizer(text_prompt, return_tensors="pt")
        # Generate
        output_sequences = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        # Decode
        generated_text = self.tokenizer.decode(output_sequences[0], skip_special_tokens=True)

        return generated_text

    def finetune(self, dataset, finetuner):
        if self.finetuner is None:
            raise NotImplementedError  # TODO to check

        finetuner.finetune(self.model, self.tokenizer, dataset)