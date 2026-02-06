# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import random

import numpy as np
import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    tokenization_utils_base,
)

from paname.signal_extractor.huggingface_language_modeling_signal_extractor import (
    HuggingfaceBatch,
    HuggingfaceLanguageModelingSignalExtractor,
)


DEVICE = "cpu"
MODEL_NAME = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"


def get_tokenizer_and_model(model_name: str) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
    model = AutoModelForCausalLM.from_pretrained(model_name)
    # preprocessing
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


def set_seed(seed=1337):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


@pytest.fixture(name="transformers_signal_estimator")
def fixture_transformers_signal_estimator() -> HuggingfaceLanguageModelingSignalExtractor:
    set_seed()
    model, _ = get_tokenizer_and_model(MODEL_NAME)
    transformers_signal_estimator = HuggingfaceLanguageModelingSignalExtractor(model, device=DEVICE)
    return transformers_signal_estimator


@pytest.fixture(name="transformers_batch")
def fixture_transformers_batch() -> tokenization_utils_base.BatchEncoding:
    # TODO uniformize tokenization_utils_base.BatchEncoding with the Paname defined HuggingfaceBatch ?
    set_seed()
    # Text Dataset
    user_text = ["I am a test sentence."]
    _, tokenizer = get_tokenizer_and_model(MODEL_NAME)

    tokenized_text = tokenizer(user_text, truncation=True, padding="max_length", max_length=8, return_tensors="pt")
    tokenized_text["labels"] = tokenized_text["input_ids"].detach().clone()  # type: ignore

    return tokenized_text


def test_get_loss(
    transformers_signal_estimator: HuggingfaceLanguageModelingSignalExtractor, transformers_batch: HuggingfaceBatch
):
    """
    Check constant behavior of get_loss function with the first batch of the tiny-imagenet-200 dataset
    """
    batch_loss = transformers_signal_estimator.get_loss(transformers_batch)
    assert pytest.approx(11.927053, abs=0.1) == batch_loss.sum()
    assert len(batch_loss) == 1


def test_get_logits(
    transformers_signal_estimator: HuggingfaceLanguageModelingSignalExtractor, transformers_batch: HuggingfaceBatch
):
    """
    Check constant behavior of get_logits function with the first batch of the tiny-imagenet-200 dataset
    """
    batch_logits = transformers_signal_estimator.get_logits(transformers_batch)
    assert pytest.approx(-8.796639e-05, abs=0.001) == batch_logits.mean()
    assert len(batch_logits) == 1
