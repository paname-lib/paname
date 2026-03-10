# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import random

import numpy as np
import pytest
import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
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
    model.eval().to(DEVICE)  # type: ignore
    return model, tokenizer


def set_seed(seed=1337):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def get_model_last_layer(model: torch.nn.Module):
    last_layer = None
    for _, module in reversed(list(model.named_modules())):
        params = list(module.parameters(recurse=False))
        if any(p.requires_grad for p in params):  # Look for last trainable layer
            last_layer = module
            break
    if last_layer is None:
        raise ValueError("No trainable layer found in the model")
    else:
        return last_layer


def compute_last_layer_grads_using_model_backward(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizer,
    batch,
    criterion=torch.nn.CrossEntropyLoss(ignore_index=-100),
):
    model.eval()  # Set model to evaluation mode
    last_layer = get_model_last_layer(model).requires_grad_(True)
    last_layer.zero_grad()
    out = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits
    for id in tokenizer.all_special_ids:
        batch.labels[batch.labels == id] = -100
    out = out[..., :-1, :].contiguous()
    batch.labels = batch.labels[..., 1:].contiguous()
    loss = criterion(out[0], batch.labels[0])
    loss.backward(retain_graph=True)
    return last_layer.weight.grad.float().detach().clone().numpy()  # type: ignore


@pytest.fixture(name="transformers_signal_estimator")
def fixture_transformers_signal_estimator() -> HuggingfaceLanguageModelingSignalExtractor:
    set_seed()
    model, tokenizer = get_tokenizer_and_model(MODEL_NAME)
    transformers_signal_estimator = HuggingfaceLanguageModelingSignalExtractor(model, tokenizer, device=DEVICE)
    return transformers_signal_estimator


@pytest.fixture(name="transformers_dataset")
def fixture_transformers_dataset():
    set_seed()
    # Text Dataset
    user_text = ["I am a test sentence."]
    return Dataset.from_dict({"text": user_text})


def test_get_loss(transformers_signal_estimator, transformers_dataset):
    """
    Check constant behavior of get_loss function of HuggingfaceLanguageModelingSignalExtractor
    """
    batch_loss = transformers_signal_estimator.get_loss(transformers_dataset)
    assert pytest.approx(11.9290, abs=0.1) == batch_loss.sum()
    assert len(batch_loss) == 1


def test_get_logits(transformers_signal_estimator, transformers_dataset):
    """
    Check constant behavior of get_logits function of HuggingfaceLanguageModelingSignalExtractor
    """
    batch_logits = transformers_signal_estimator.get_logits(transformers_dataset)
    assert pytest.approx(-8.796639e-05, abs=0.001) == batch_logits.mean()
    assert len(batch_logits) == 1


def test_get_loss_gradient_wrt_last_layer_shape(
    transformers_signal_estimator: HuggingfaceLanguageModelingSignalExtractor, transformers_dataset: HuggingfaceBatch
):
    """
    Check shape of generated gradients with get_loss_gradient_wrt_last_layer function
    """
    batch_loss_gradient = transformers_signal_estimator.get_loss_gradient_wrt_last_layer(transformers_dataset)

    assert batch_loss_gradient.shape[0] == 1, "Gradients first dimension should match the batch size"
    assert batch_loss_gradient.shape[-1] == 8, "Gradient dimensions do not match the last layer's dimensions"


def test_get_loss_gradient_wrt_last_layer_values(
    transformers_signal_estimator: HuggingfaceLanguageModelingSignalExtractor,
    transformers_dataset: HuggingfaceBatch,
):
    """
    Check actual values of gradients computed with get_loss_gradient_wrt_last_layer function
    """
    model, tokenizer = get_tokenizer_and_model(MODEL_NAME)
    batch_loss_gradient = transformers_signal_estimator.get_loss_gradient_wrt_last_layer(transformers_dataset)
    # Adapt dataset to raw model input for backward pass
    texts = transformers_dataset["text"]
    if not isinstance(texts, list):
        texts = list(texts)  # useful when a Dataset is used as batch

    result = transformers_signal_estimator.tokenizer(
        texts, truncation=True, padding=True, max_length=transformers_signal_estimator.tokenizer.model_max_length
    )
    result_collated = transformers_signal_estimator.data_collator(result["input_ids"])
    for key in result_collated:
        result[key] = result_collated[key]
    result["attention_mask"] = torch.tensor(result["attention_mask"])

    ref_backward_values = compute_last_layer_grads_using_model_backward(model, tokenizer, result)
    assert np.allclose(batch_loss_gradient, ref_backward_values, atol=1e-6), "Gradients values do not match"


# TODO do we have to test the types of torch_signal_estimator.get_loss(batch) ??


def test_get_perplexity(transformers_signal_estimator, transformers_dataset):
    """
    Check constant behavior of get_perplexity function of HuggingfaceLanguageModelingSignalExtractor.
    """
    perplexity = transformers_signal_estimator.get_perplexity(transformers_dataset)

    assert pytest.approx(151605, abs=5) == perplexity.mean()
    assert perplexity.size == 1
