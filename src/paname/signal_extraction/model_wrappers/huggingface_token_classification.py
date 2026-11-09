# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal extraction for HuggingFace token classification models (e.g. NER)."""

from collections.abc import Callable

import torch
from transformers import (
    BatchEncoding,
    DataCollatorForTokenClassification,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from paname.signal_extraction.model_wrappers.huggingface_base import (
    AbstractHuggingfaceWrapper,
)
from paname.typing import TextBatch


class HuggingfaceTokenClassificationWrapper(AbstractHuggingfaceWrapper):
    """Signal extractor for HuggingFace token classification models.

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
    device : str or torch.device, default="auto"
        Device to map the model to.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        custom_preprocess_batch: Callable | None = None,
        device: str | torch.device = "auto",
    ):
        super().__init__(model, tokenizer, custom_preprocess_batch=custom_preprocess_batch, device=device)
        self.data_collator = DataCollatorForTokenClassification(self.tokenizer)

    def _preprocess_batch(self, batch: TextBatch) -> BatchEncoding:
        """Tokenize pre-split words and align NER labels to subtokens.

        Parameters
        ----------

        batch : TextBatch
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
