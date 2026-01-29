# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import random

import numpy as np
import pytest
import torch
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from paname.signal_extractor.huggingface_language_modeling_signal_extractor import (
    HuggingfaceLanguageModelingSignalExtractor,
)


DEVICE = "cpu"
MODEL_NAME = "cointegrated/rubert-tiny"


def get_tokenizer_and_model(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForMaskedLM.from_pretrained(model_name)
    # preprocessing
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return model, tokenizer


def set_seed(seed=1337):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


@pytest.fixture(name="transformers_signal_estimator")
def fixture_transformers_signal_estimator():
    set_seed()
    model, tokenizer = get_tokenizer_and_model(MODEL_NAME)
    transformers_signal_estimator = HuggingfaceLanguageModelingSignalExtractor(
        model, tokenizer, mlm=True, device=DEVICE
    )
    return transformers_signal_estimator


@pytest.fixture(name="transformers_batch")
def fixture_transformers_batch():
    set_seed()
    # Text Dataset
    user_text = ["I am a test sentence that need to be masked."]
    _, tokenizer = get_tokenizer_and_model(MODEL_NAME)

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=0.15, return_tensors="pt")
    tokenized_text = tokenizer(user_text)
    collated_texts = data_collator([{k: v[0] for k, v in tokenized_text.items()}])
    return collated_texts


def test_get_loss(transformers_signal_estimator, transformers_batch):
    """
    Check constant behavior of get_loss function of TransformersClassifierWrapper.
    """
    batch_loss = transformers_signal_estimator.get_loss(transformers_batch)
    assert pytest.approx(4.339467, abs=0.1) == batch_loss.sum()
    assert len(batch_loss) == 1


def test_get_logits(transformers_signal_estimator, transformers_batch):
    """
    Check constant behavior of get_logits function of TransformersClassifierWrapper.
    """
    batch_logits = transformers_signal_estimator.get_logits(transformers_batch)
    assert pytest.approx(-5.1009493, abs=0.001) == batch_logits.mean()
    assert len(batch_logits) == 1


def test_get_perplexity(transformers_signal_estimator, transformers_batch):
    """
    Check constant behavior of get_perplexity function of TransformersClassifierWrapper.
    """

    try:
        transformers_signal_estimator.get_perplexity(transformers_batch)
        assert False, "Error: Perplexity should return an AssertionError when used on a masked language model."
    except ValueError:
        assert True
