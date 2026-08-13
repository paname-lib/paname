# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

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

from paname.signal_extraction.model_wrappers.base import TextSamplingParameters
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceCausalLMWrapper,
    left_aligned_tokenizer_for_generation,
)
from paname.typing import TextBatch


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
    for idx in tokenizer.all_special_ids:
        batch.labels[batch.labels == idx] = -100
    out = out[..., :-1, :].contiguous()
    batch.labels = batch.labels[..., 1:].contiguous()
    loss = criterion(out[0], batch.labels[0])
    loss.backward(retain_graph=True)
    return last_layer.weight.grad.float().detach().clone().numpy()  # type: ignore


@pytest.fixture(name="transformers_model_wrapper")
def fixture_transformers_model_wrapper() -> HuggingfaceCausalLMWrapper:
    set_seed()
    model, tokenizer = get_tokenizer_and_model(MODEL_NAME)
    transformers_model_wrapper = HuggingfaceCausalLMWrapper(model, tokenizer, device=DEVICE)
    return transformers_model_wrapper


@pytest.fixture(name="transformers_dataset")
def fixture_transformers_dataset():
    set_seed()
    # Text Dataset
    user_text = ["I am a test sentence."]
    return Dataset.from_dict({"text": user_text})


def test_get_loss(transformers_model_wrapper, transformers_dataset):
    """
    Check constant behavior of get_loss function of HuggingfaceCausalLMWrapper
    """
    batch_loss = transformers_model_wrapper.get_loss(transformers_dataset)
    assert pytest.approx(11.9290, abs=0.1) == batch_loss.sum()
    assert len(batch_loss) == 1


def test_get_logits(transformers_model_wrapper, transformers_dataset):
    """
    Check constant behavior of get_logits function of HuggingfaceCausalLMWrapper
    """
    batch_logits = transformers_model_wrapper.get_logits(transformers_dataset)
    assert pytest.approx(-8.796639e-05, abs=0.001) == batch_logits.mean()
    assert len(batch_logits) == 1


def test_get_loss_gradient_wrt_last_layer_shape(
    transformers_model_wrapper: HuggingfaceCausalLMWrapper, transformers_dataset: TextBatch
):
    """
    Check shape of generated gradients with get_loss_gradient_wrt_last_layer function
    """
    batch_loss_gradient = transformers_model_wrapper.get_loss_gradient_wrt_last_layer(transformers_dataset)

    assert batch_loss_gradient.shape[0] == 1, "Gradients first dimension should match the batch size"
    assert batch_loss_gradient.shape[-1] == 8, "Gradient dimensions do not match the last layer's dimensions"


def test_get_loss_gradient_wrt_last_layer_values(
    transformers_model_wrapper: HuggingfaceCausalLMWrapper,
    transformers_dataset: TextBatch,
):
    """
    Check actual values of gradients computed with get_loss_gradient_wrt_last_layer function
    """
    model, tokenizer = get_tokenizer_and_model(MODEL_NAME)
    batch_loss_gradient = transformers_model_wrapper.get_loss_gradient_wrt_last_layer(transformers_dataset)
    # Adapt dataset to raw model input for backward pass
    texts = transformers_dataset["text"]
    if not isinstance(texts, list):
        texts = list(texts)  # useful when a Dataset is used as batch

    result = transformers_model_wrapper.tokenizer(
        texts, truncation=True, padding=True, max_length=transformers_model_wrapper.tokenizer.model_max_length
    )
    result_collated = transformers_model_wrapper.data_collator(result["input_ids"])
    for key in result_collated:
        result[key] = result_collated[key]
    result["attention_mask"] = torch.tensor(result["attention_mask"])

    ref_backward_values = compute_last_layer_grads_using_model_backward(model, tokenizer, result)
    assert np.allclose(batch_loss_gradient, ref_backward_values, atol=1e-6), "Gradients values do not match"


# TODO do we have to test the types of torch_model_wrapper.get_loss(batch) ??


def test_get_causal_logprobs(transformers_model_wrapper, transformers_dataset):
    """
    Check constant behavior of get_causal_logprobs function of HuggingfaceCausalLMWrapper.
    """
    causal_logprobs = transformers_model_wrapper.get_causal_logprobs(transformers_dataset)
    perplexity = np.exp(-np.array(causal_logprobs).mean(axis=-1))

    assert pytest.approx(151605, rel=0.01) == perplexity.mean()
    assert perplexity.size == 1


def test_generate_text_is_deterministic(transformers_model_wrapper, transformers_dataset):

    first_text_sample = transformers_dataset[0]["text"]
    text_batch = {
        "text": [first_text_sample]
    }

    # Greedy generation
    greedy = TextSamplingParameters(num_samples=1, max_new_tokens=50, initial_temp=0, final_temp=0)
    output_text_greedy_1 = transformers_model_wrapper.generate_text(text_batch, greedy)
    output_text_greedy_2 = transformers_model_wrapper.generate_text(text_batch, greedy)
    assert output_text_greedy_1 == output_text_greedy_2


def test_generate_text(transformers_model_wrapper, transformers_dataset):

    first_text_sample = transformers_dataset[0]["text"]
    text_batch = {"text": [first_text_sample]}

    # Raise if num_samples>1 while greedy, at configuration time
    with pytest.raises(ValueError):
        TextSamplingParameters(num_samples=2, max_new_tokens=50, initial_temp=0, final_temp=0)

    sampling_parameters = TextSamplingParameters(num_samples=2, max_new_tokens=50, initial_temp=1, final_temp=1)

    # Normal case, 1 text as input, continued 2 times
    output_text = transformers_model_wrapper.generate_text(text_batch, sampling_parameters)
    assert len(output_text) == 2
    assert isinstance(output_text[0]["text"][0], str)
    assert len(output_text[0]["text"][0]) >= 1
    assert len(output_text[0]["text"][0]) <= 1000

    # Normal case, 4 different texts as input, continued 2 times each
    text_batch = {"text": ["text 1 is", "text 2 is", "text 3 is", "text 4 is"]}
    output_text = transformers_model_wrapper.generate_text(text_batch, sampling_parameters)
    assert len(output_text) == 2
    assert len(output_text[0]["text"]) == 4
    assert isinstance(output_text[0]["text"][0], str)
    assert len(output_text[0]["text"][0]) >= 1
    assert len(output_text[0]["text"][0]) <= 1000


def test_generate_text_rejects_bare_string(transformers_model_wrapper, transformers_dataset):

    first_text_sample = transformers_dataset[0]["text"]
    sampling_parameters = TextSamplingParameters(num_samples=1, max_new_tokens=10)

    # A bare string would be iterated character by character
    with pytest.raises(ValueError):
        transformers_model_wrapper.generate_text({"text": first_text_sample}, sampling_parameters)

def test_left_padding_context_restores_state():

    _, tokenizer_qwen25 = get_tokenizer_and_model(MODEL_NAME)

    assert tokenizer_qwen25.pad_token == "<|endoftext|>"
    original_padding_side = tokenizer_qwen25.padding_side
    original_truncation_side = tokenizer_qwen25.truncation_side

    with left_aligned_tokenizer_for_generation(tokenizer_qwen25) as tokenizer:
        assert tokenizer.padding_side == "left"
        assert tokenizer.truncation_side == "left"

    assert tokenizer_qwen25.pad_token == "<|endoftext|>"
    assert tokenizer_qwen25.padding_side == original_padding_side
    assert tokenizer_qwen25.truncation_side == original_truncation_side
