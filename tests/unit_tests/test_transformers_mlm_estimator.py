# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import random

import numpy as np
import pytest
import torch
from datasets import Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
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
def fixture_transformers_signal_estimator() -> HuggingfaceLanguageModelingSignalExtractor:
    set_seed()
    model, tokenizer = get_tokenizer_and_model(MODEL_NAME)
    transformers_signal_estimator = HuggingfaceLanguageModelingSignalExtractor(
        model, tokenizer, mlm=True, device=DEVICE
    )
    return transformers_signal_estimator


@pytest.fixture(name="transformers_dataset")
def fixture_transformers_dataset():
    set_seed()
    # Text Dataset
    user_text = ["I am a test sentence that need to be masked."]
    return Dataset.from_dict({"text": user_text})


def test_get_loss(transformers_signal_estimator, transformers_dataset):
    """
    Check constant behavior of get_loss function of HuggingfaceLanguageModelingSignalExtractor.
    """
    batch_loss = transformers_signal_estimator.get_loss(transformers_dataset)
    assert pytest.approx(4.339467, abs=0.1) == batch_loss.sum()
    assert len(batch_loss) == 1


def test_get_logits(transformers_signal_estimator, transformers_dataset):
    """
    Check constant behavior of get_logits function of HuggingfaceLanguageModelingSignalExtractor.
    """
    batch_logits = transformers_signal_estimator.get_logits(transformers_dataset)
    assert pytest.approx(-5.1009493, abs=0.001) == batch_logits.mean()
    assert len(batch_logits) == 1


def test_get_perplexity(transformers_signal_estimator, transformers_dataset):
    """
    Check constant behavior of get_perplexity function of HuggingfaceLanguageModelingSignalExtractor.
    """

    try:
        transformers_signal_estimator.get_perplexity(transformers_dataset)
        assert False, "Error: Perplexity should return an AssertionError when used on a masked language model."
    except ValueError:
        assert True
