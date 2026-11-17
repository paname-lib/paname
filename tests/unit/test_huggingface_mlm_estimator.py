# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import random

import numpy as np
import pytest
import torch
from datasets import Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    BatchEncoding,
    PreTrainedModel,
    PreTrainedTokenizer,
)

from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceMaskedLMWrapper
from paname.typing import TextBatch


pytestmark = pytest.mark.huggingface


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


def get_model_last_layer(model: torch.nn.Module) -> torch.nn.Module:
    last_layer = None
    for _, module in reversed(list(model.named_modules())):
        params = list(module.parameters(recurse=False))
        if any(p.requires_grad for p in params):  # Look for last trainable layer
            last_layer = module
            break
    if last_layer is None:
        raise ValueError("No trainable layer found in the model")
    return last_layer


def compute_last_layer_grads_using_model_backward(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizer,
    batch: BatchEncoding,
    criterion: torch.nn.Module | None = None,
):
    if criterion is None:
        criterion = torch.nn.CrossEntropyLoss(reduction="mean", ignore_index=-100)

    model.eval()
    last_layer = get_model_last_layer(model)

    for p in model.parameters():
        p.requires_grad = False
    for p in last_layer.parameters():
        p.requires_grad = True

    last_layer.zero_grad()
    out = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits.float()
    labels = batch.labels.clone()
    for idx in tokenizer.all_special_ids + [tokenizer.pad_token_id]:
        labels[labels == idx] = -100

    loss = criterion(out[0], labels[0])
    loss.backward(retain_graph=False)
    backward_grad_W_ref = last_layer.weight.grad.detach().clone()  # type: ignore
    backward_grad_b_ref = last_layer.bias.grad.detach().clone()  # type: ignore
    return torch.cat((backward_grad_b_ref.unsqueeze(-1), backward_grad_W_ref), dim=-1).float().numpy()


@pytest.fixture(name="transformers_model_wrapper")
def fixture_transformers_model_wrapper() -> HuggingfaceMaskedLMWrapper:
    set_seed()
    model, tokenizer = get_tokenizer_and_model(MODEL_NAME)
    transformers_model_wrapper = HuggingfaceMaskedLMWrapper(model, tokenizer, device=DEVICE, seed=1337)
    return transformers_model_wrapper


@pytest.fixture(name="transformers_dataset")
def fixture_transformers_dataset():
    set_seed()
    # Text Dataset
    user_text = ["I am a test sentence that need to be masked."]
    return Dataset.from_dict({"text": user_text})


@pytest.fixture(name="transformer_non_wrapped_model")
def fixture_transformer_non_wrapped_model():
    model, _ = get_tokenizer_and_model(MODEL_NAME)
    model.eval().to(DEVICE)  # type: ignore
    return model


def test_get_loss(transformers_model_wrapper: HuggingfaceMaskedLMWrapper, transformers_dataset: TextBatch):
    """
    Check constant behavior of get_loss function of HuggingfaceMaskedLMWrapper.
    """
    set_seed(1337)
    batch_loss = transformers_model_wrapper.get_loss(transformers_dataset)
    assert isinstance(batch_loss, np.ndarray)
    assert np.issubdtype(batch_loss.dtype, np.floating)
    assert batch_loss.shape == (len(transformers_dataset["text"]),)
    assert pytest.approx(4.339467, abs=0.1) == batch_loss.sum()


def test_get_logits(transformers_model_wrapper, transformers_dataset):
    """
    Check constant behavior of get_logits function of HuggingfaceMaskedLMWrapper.
    """
    batch_logits = transformers_model_wrapper.get_logits(transformers_dataset)
    assert pytest.approx(-5.1009493, abs=0.001) == batch_logits.mean()
    assert len(batch_logits) == 1


def test_get_causal_logprobs_not_available(transformers_model_wrapper):
    """HuggingfaceMaskedLMWrapper should not expose get_causal_logprobs."""
    assert not hasattr(transformers_model_wrapper, "get_causal_logprobs")


def test_get_causal_logprobs_topk_not_available(transformers_model_wrapper):
    """HuggingfaceMaskedLMWrapper should not expose get_causal_logprobs_topk."""
    assert not hasattr(transformers_model_wrapper, "get_causal_logprobs_topk")


def test_get_loss_gradient_wrt_last_layer_shape(transformers_model_wrapper: HuggingfaceMaskedLMWrapper):
    """Return one last-layer gradient per text in a batch of different lengths."""
    batch = {
        "text": [
            "I am a test sentence that needs to be masked.",
            "Another sentence.",
            "This third example is longer and checks gradient extraction with padding in a batch.",
        ]
    }
    batch_loss_gradient = transformers_model_wrapper.get_loss_gradient_wrt_last_layer(batch)

    assert batch_loss_gradient.shape[0] == len(batch["text"]), "Gradients first dimension should match the batch size"

    assert batch_loss_gradient.shape[-1] == 313, "Gradient dimensions do not match the last layer's dimensions"


def test_get_loss_gradient_wrt_last_layer_values(
    transformers_model_wrapper: HuggingfaceMaskedLMWrapper,
    transformer_non_wrapped_model: PreTrainedModel,
    transformers_dataset: TextBatch,
):
    """
    Check actual values of gradients computed with get_loss_gradient_wrt_last_layer function
    """
    transformers_model_wrapper.reset_seed(42)
    batch_loss_gradient = transformers_model_wrapper.get_loss_gradient_wrt_last_layer(transformers_dataset)

    # Adapt dataset to raw model input for backward pass
    # Replay the same local masking stream for the raw model backward pass.
    transformers_model_wrapper.reset_seed(42)
    processed_batch = transformers_model_wrapper._preprocess(transformers_dataset)  # pylint: disable=protected-access
    processed_batch["attention_mask"] = torch.tensor(processed_batch["attention_mask"])

    ref_backward_values = compute_last_layer_grads_using_model_backward(
        transformer_non_wrapped_model, transformers_model_wrapper.tokenizer, processed_batch
    )
    # increase atol due to new gradient estimation optimisation which is not exact
    assert np.allclose(batch_loss_gradient[0], ref_backward_values, atol=1e-3), "Gradients computed do not match"
