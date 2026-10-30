# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import random
from types import SimpleNamespace
from unittest import mock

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

from paname.signal_extraction.model_wrappers.base import (
    DEFAULT_TEXT_SAMPLING,
    FinishReasons,
    TextGenerationWrapper,
    TextSamplingParameters,
)
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceCausalLMWrapper,
    left_aligned_tokenizer_for_generation,
)
from paname.typing import TextBatch


pytestmark = pytest.mark.huggingface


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
    criterion: torch.nn.Module | None = None,
):
    if criterion is None:
        criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)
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
    assert isinstance(batch_loss, np.ndarray)
    assert np.issubdtype(batch_loss.dtype, np.floating)
    assert batch_loss.shape == (len(transformers_dataset["text"]),)
    assert pytest.approx(11.9290, abs=0.1) == batch_loss.sum()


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


def test_get_causal_logprobs(transformers_model_wrapper, transformers_dataset):
    """
    Check constant behavior of get_causal_logprobs function of HuggingfaceCausalLMWrapper.
    """
    causal_logprobs = transformers_model_wrapper.get_causal_logprobs(transformers_dataset)
    perplexity = np.exp(-np.array(causal_logprobs).mean(axis=-1))

    assert pytest.approx(151605, rel=0.01) == perplexity.mean()
    assert perplexity.size == 1


def _tokenized_input_ids(transformers_model_wrapper, transformers_dataset):
    """Reproduce the wrapper's default preprocessing (truncation to self.max_length)."""
    result = transformers_model_wrapper.tokenizer(
        list(transformers_dataset["text"]),
        truncation=True,
        padding=True,
        max_length=transformers_model_wrapper.max_length,
    )
    return torch.as_tensor(result["input_ids"], device=DEVICE), torch.as_tensor(result["attention_mask"], device=DEVICE)


def test_get_causal_logprobs_topk(transformers_model_wrapper, transformers_dataset):
    """
    Check shape and ordering of get_causal_logprobs_topk with the default top_k.
    """
    causal_logprobs = transformers_model_wrapper.get_causal_logprobs(transformers_dataset)
    topk = transformers_model_wrapper.get_causal_logprobs_topk(transformers_dataset)

    assert len(topk) == 1
    token_ids, logprobs = topk[0]
    # one position per predicted token, same length as the actual-token signal
    assert token_ids.shape[0] == len(causal_logprobs[0])
    assert token_ids.shape[1] == DEFAULT_TEXT_SAMPLING.top_k
    assert logprobs.shape == token_ids.shape
    assert np.issubdtype(token_ids.dtype, np.integer)
    assert np.issubdtype(logprobs.dtype, np.floating)
    # sorted by descending logprob
    assert (np.diff(logprobs, axis=1) <= 0).all()


def test_get_causal_logprobs_topk_values(transformers_model_wrapper, transformers_dataset):
    """
    Top-k ids/logprobs must match a manual torch.topk(log_softmax) computation.
    """
    top_k = 3
    token_ids, logprobs = transformers_model_wrapper.get_causal_logprobs_topk(
        transformers_dataset, TextSamplingParameters(top_k=top_k)
    )[0]

    input_ids, attention_mask = _tokenized_input_ids(transformers_model_wrapper, transformers_dataset)
    with torch.no_grad():
        logits = transformers_model_wrapper.model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[0, :-1, :]
    ref_indices = torch.topk(shift_logits, k=top_k, dim=-1).indices
    ref_logprobs = torch.log_softmax(shift_logits, dim=-1).gather(-1, ref_indices)

    mask = attention_mask[0, 1:].cpu().numpy() == 1
    assert mask.sum() == token_ids.shape[0]
    assert np.array_equal(token_ids, ref_indices.cpu().numpy()[mask])
    assert np.allclose(logprobs, ref_logprobs.cpu().float().numpy()[mask], atol=1e-5)


def test_get_causal_logprobs_topk_k1_is_argmax(transformers_model_wrapper, transformers_dataset):
    """
    With top_k=1 the returned token must be the argmax of the next-token distribution.
    """
    token_ids, logprobs = transformers_model_wrapper.get_causal_logprobs_topk(
        transformers_dataset, TextSamplingParameters(top_k=1)
    )[0]
    assert token_ids.shape[1] == 1

    input_ids, attention_mask = _tokenized_input_ids(transformers_model_wrapper, transformers_dataset)
    with torch.no_grad():
        logits = transformers_model_wrapper.model(input_ids=input_ids, attention_mask=attention_mask).logits
    ref_argmax = logits[0, :-1, :].argmax(dim=-1).cpu().numpy()

    mask = attention_mask[0, 1:].cpu().numpy() == 1
    assert np.array_equal(token_ids[:, 0], ref_argmax[mask])


def test_get_causal_logprobs_topk_agrees_with_causal_logprobs(transformers_model_wrapper, transformers_dataset):
    """
    Wherever the actually observed token falls in the top-k, its logprob must equal
    the value returned by get_causal_logprobs at that position.
    """
    top_k = 10
    actual_logprobs = transformers_model_wrapper.get_causal_logprobs(transformers_dataset)[0]
    token_ids, logprobs = transformers_model_wrapper.get_causal_logprobs_topk(
        transformers_dataset, TextSamplingParameters(top_k=top_k)
    )[0]
    assert len(actual_logprobs) == token_ids.shape[0]

    input_ids, _ = _tokenized_input_ids(transformers_model_wrapper, transformers_dataset)
    actual_ids = input_ids[0, 1:].cpu().numpy()

    for position, actual_id in enumerate(actual_ids):
        hits = np.where(token_ids[position] == actual_id)[0]
        if len(hits) > 0:
            assert np.allclose(logprobs[position, hits[0]], actual_logprobs[position], atol=1e-5)


def test_get_causal_logprobs_topk_invalid_top_k(transformers_model_wrapper, transformers_dataset):
    with pytest.raises(ValueError):
        transformers_model_wrapper.get_causal_logprobs_topk(transformers_dataset, TextSamplingParameters(top_k=0))
    with pytest.raises(ValueError):
        TextSamplingParameters(top_k=-1)


def test_vocab_size_falls_back_to_text_config(transformers_model_wrapper):
    """
    Multimodal models (e.g. Mistral 3) expose no top-level config.vocab_size:
    the vocabulary size lives on the nested text_config.
    """
    model_config = transformers_model_wrapper.model.config
    # Flat causal-LM configs expose vocab_size at the top level.
    assert transformers_model_wrapper._vocab_size == int(model_config.vocab_size)
    # Nested multimodal configs carry it only under text_config.
    outer_config = SimpleNamespace(text_config=model_config)
    with mock.patch.object(transformers_model_wrapper.model, "config", new=outer_config):
        assert transformers_model_wrapper._vocab_size == int(model_config.vocab_size)


def test_generate_text_is_deterministic(transformers_model_wrapper, transformers_dataset):

    first_text_sample = transformers_dataset[0]["text"]
    text_batch = {"text": [first_text_sample]}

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
    generated_batches, finish_reasons = transformers_model_wrapper.generate_text(text_batch, sampling_parameters)
    assert len(generated_batches) == 1
    assert len(generated_batches[0]["text"]) == 2
    assert isinstance(generated_batches[0]["text"][0], str)
    assert len(generated_batches[0]["text"][0]) >= 1
    assert len(generated_batches[0]["text"][0]) <= 1000
    # One finish reason per generated row (FIX #21682).
    assert len(finish_reasons) == 2
    assert all(isinstance(reason, FinishReasons) for reason in finish_reasons)

    # Normal case, 4 different texts as input, continued 2 times each
    text_batch = {"text": ["text 1 is", "text 2 is", "text 3 is", "text 4 is"]}
    generated_batches, finish_reasons = transformers_model_wrapper.generate_text(text_batch, sampling_parameters)
    assert len(generated_batches) == 4
    assert len(generated_batches[0]["text"]) == 2
    assert isinstance(generated_batches[0]["text"][0], str)
    assert len(generated_batches[0]["text"][0]) >= 1
    assert len(generated_batches[0]["text"][0]) <= 1000
    assert len(finish_reasons) == 8
    assert all(isinstance(reason, FinishReasons) for reason in finish_reasons)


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


def test_check_sampling_parameters_default_raises_not_implemented(transformers_model_wrapper):
    """A backend inheriting check_sampling_parameters without overriding
    it must fail loudly instead of silently accepting every sampling option."""

    class _ForgetsToOverride(TextGenerationWrapper):
        # pylint: disable=abstract-method
        pass

    with pytest.raises(NotImplementedError):
        _ForgetsToOverride().check_sampling_parameters(TextSamplingParameters())  # type: ignore[reportAbstractUsage]

    # The HF backend explicitly declares support for the full parameter space (no-op).
    transformers_model_wrapper.check_sampling_parameters(TextSamplingParameters())


def test_generate_text_truncates_at_wrapper_max_length():
    """Generation must truncate to the wrapper's own context budget
    (self.max_length - max_new_tokens), not the tokenizer's model_max_length
    (as it was in earlier version of the code)."""

    model, tokenizer = get_tokenizer_and_model(MODEL_NAME)
    # The tiny model reports model_max_length=131072; force a small wrapper budget.
    wrapper = HuggingfaceCausalLMWrapper(model, tokenizer, max_length=512, device=DEVICE)
    assert wrapper.max_length == 512

    max_new_tokens = 64
    text_batch = {"text": ["sentence " * 500, "sentence " * 500]}  # > max_length tokens each

    captured = {}

    def fake_generate(**gen_kwargs):
        prompt_ids = gen_kwargs["input_ids"]
        captured["prompt_length"] = prompt_ids.shape[1]
        # Append a single plausible continuation token so batch_decode has something.
        b, _ = prompt_ids.shape
        return torch.cat([prompt_ids, torch.full((b, 1), 1, dtype=torch.long)], dim=1)

    with mock.patch.object(model, "generate", fake_generate):
        wrapper.generate_text(
            text_batch,
            TextSamplingParameters(num_samples=1, max_new_tokens=max_new_tokens, initial_temp=0, final_temp=0),
        )

    # Truncated to self.max_length - max_new_tokens (not 131072 - max_new_tokens).
    assert captured["prompt_length"] == max(1, 512 - max_new_tokens)


def test_generate_text_seed_restores_rng_state(transformers_model_wrapper, transformers_dataset):
    """A seeded generate_text must not leak call-order dependent randomness
    into the rest of the process (global torch RNG restored)."""

    first_text_sample = transformers_dataset[0]["text"]
    text_batch = {"text": [first_text_sample]}
    sampling = TextSamplingParameters(num_samples=1, max_new_tokens=5, initial_temp=1.0, final_temp=1.0, seed=42)

    prev_state = torch.get_rng_state()
    transformers_model_wrapper.generate_text(text_batch, sampling)
    next_state = torch.get_rng_state()

    assert torch.equal(prev_state, next_state)


def test_pad_as_eos_left_padding_is_safe():
    """When a tokenizer has no dedicated pad token, generation pads with
    EOS on the LEFT. Those pad-as-EOS tokens sit at the row start, so they must not
    cause false early-stopping of the shorter (padded) row."""

    model, tokenizer = get_tokenizer_and_model(MODEL_NAME)
    # Drop the dedicated pad token so left_aligned_tokenizer_for_generation falls back
    # to padding with EOS.
    tokenizer.pad_token = None
    tokenizer.pad_token_id = None
    model.config.pad_token_id = model.config.eos_token_id
    wrapper = HuggingfaceCausalLMWrapper(model, tokenizer, device=DEVICE)

    # Different-length prompts force the first (shorter) row to be left-padded.
    prompts = ["hello", "a much longer prompt that forces the first row to be padded"]
    sampling = TextSamplingParameters(num_samples=1, max_new_tokens=20, initial_temp=0, final_temp=0)
    generated_batches, finish_reasons = wrapper.generate_text({"text": prompts}, sampling)

    continuations = [generated_batches[0]["text"][0], generated_batches[1]["text"][0]]
    assert len(continuations) == 2
    # The shorter, left-padded row must produce a real continuation, not be
    # early-stopped/empty because its padding tokens equal the EOS token.
    assert continuations[0] != ""
    assert continuations[1] != ""
    assert len(finish_reasons) == 2


def test_generate_text_finish_reasons_hf(transformers_model_wrapper):
    """Generate_text reports one FinishReasons per generated row: EOS when
    the last generated token is the EOS id, max_tokens otherwise. The mapping is
    checked by controlling the generation output directly."""

    model = transformers_model_wrapper.model
    eos_id = transformers_model_wrapper.tokenizer.eos_token_id
    text_batch = {"text": ["hello", "hello"]}
    sampling = TextSamplingParameters(num_samples=1, max_new_tokens=10, initial_temp=0, final_temp=0)

    original_generate = model.generate

    def fake_generate(**gen_kwargs):
        prompt_ids = gen_kwargs["input_ids"]  # [2, L]
        continuations = torch.tensor([[111, eos_id], [222, eos_id + 1]], dtype=torch.long)
        return torch.cat([prompt_ids, continuations], dim=1)  # row 0 ends on EOS, row 1 does not

    model.generate = fake_generate
    try:
        generated_batches, finish_reasons = transformers_model_wrapper.generate_text(text_batch, sampling)
    finally:
        model.generate = original_generate

    assert finish_reasons == [
        FinishReasons.finishes_because_of_eos,
        FinishReasons.finishes_because_of_max_tokens,
    ]
    assert len(finish_reasons) == sum(len(batch["text"]) for batch in generated_batches)


def test_generate_text_finish_reasons_distinct_pad_token(transformers_model_wrapper):
    """EOS detection stays correct when the tokenizer has a dedicated pad token
    distinct from EOS. HF right-pads EOS-stopped rows with pad_token_id, so the
    last slot of an early-stopped row holds the pad token, not the EOS id."""
    model = transformers_model_wrapper.model
    tokenizer = transformers_model_wrapper.tokenizer
    eos_id = tokenizer.eos_token_id

    text_batch = {"text": ["hello", "hello"]}
    sampling = TextSamplingParameters(num_samples=1, max_new_tokens=6, initial_temp=0, final_temp=0)

    original_generate = model.generate
    original_pad_token = tokenizer.pad_token
    original_config_pad_id = model.config.pad_token_id

    # Register a real dedicated pad token distinct from EOS, as a class of
    # tokenizers has. (Model.generate is stubbed below, so no embedding resize needed.)
    tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    pad_id = tokenizer.pad_token_id
    assert pad_id != eos_id
    assert tokenizer.pad_token is not None  # keeps the left-alignment pad logic from resetting it
    model.config.pad_token_id = pad_id

    def fake_generate(**gen_kwargs):
        prompt_ids = gen_kwargs["input_ids"]  # [2, L]
        max_new = sampling.max_new_tokens
        # row 0: stops on EOS, remaining slots right-padded with the pad token
        row0 = torch.tensor([eos_id] + [pad_id] * (max_new - 1), dtype=torch.long)
        # row 1: never emits EOS, reaches max_new_tokens
        row1 = torch.tensor([eos_id + 1] * max_new, dtype=torch.long)
        return torch.cat([prompt_ids, torch.stack([row0, row1])], dim=1)

    model.generate = fake_generate
    try:
        generated_batches, finish_reasons = transformers_model_wrapper.generate_text(text_batch, sampling)
    finally:
        model.generate = original_generate
        tokenizer.pad_token = original_pad_token
        model.config.pad_token_id = original_config_pad_id

    assert finish_reasons == [
        FinishReasons.finishes_because_of_eos,
        FinishReasons.finishes_because_of_max_tokens,
    ]
    assert len(finish_reasons) == sum(len(batch["text"]) for batch in generated_batches)
