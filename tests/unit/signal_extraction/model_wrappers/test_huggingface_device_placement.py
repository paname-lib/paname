# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Unit tests for HuggingFace wrapper device placement (unsharded and hf_device_map)."""

import logging
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch
from accelerate import dispatch_model
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    PreTrainedModel,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)

from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper


def _make_tiny_gpt2_and_tokenizer() -> tuple[GPT2LMHeadModel, PreTrainedTokenizer]:
    vocab = {"[UNK]": 0, "[PAD]": 1, "hello": 2, "world": 3}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()  # type: ignore[assignment]
    tokenizer = cast(
        PreTrainedTokenizer,
        PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]"),
    )
    config = GPT2Config.from_dict(
        {
            "vocab_size": len(vocab),
            "n_embd": 8,
            "n_head": 1,
            "n_layer": 1,
            "bos_token_id": None,
            "eos_token_id": None,
        }
    )
    model = GPT2LMHeadModel(config)
    return model, tokenizer


def test_unsharded_model_auto_device_cpu_inference(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    model, tokenizer = _make_tiny_gpt2_and_tokenizer()

    wrapper = HuggingfaceCausalLMWrapper(model, tokenizer, device="auto")

    assert wrapper.device == torch.device("cpu")
    assert next(wrapper.model.parameters()).device == torch.device("cpu")
    losses = wrapper.get_loss({"text": ["hello world"]})
    assert losses.shape == (1,)
    assert np.isfinite(losses).all()


@pytest.mark.parametrize(
    ("cuda_available", "mps_available", "expected_device"),
    [
        (True, False, torch.device("cuda")),
        (False, True, torch.device("mps")),
    ],
)
def test_unsharded_model_auto_device_calls_model_to(monkeypatch, cuda_available, mps_available, expected_device):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps_available)
    model, tokenizer = _make_tiny_gpt2_and_tokenizer()

    with patch.object(model, "to", return_value=model) as mock_to:
        wrapper = HuggingfaceCausalLMWrapper(model, tokenizer, device="auto")

    assert wrapper.device == expected_device
    mock_to.assert_called_once_with(expected_device)


def test_dispatched_single_device_hf_device_map_preserves_placement(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model, tokenizer = _make_tiny_gpt2_and_tokenizer()
    dispatched = cast(PreTrainedModel, dispatch_model(model, device_map={"": "cpu"}))

    with patch.object(dispatched, "to", return_value=dispatched) as mock_to:
        wrapper = HuggingfaceCausalLMWrapper(dispatched, tokenizer, device="auto")

    mock_to.assert_not_called()
    assert wrapper.device == torch.device("cpu")
    losses = wrapper.get_loss({"text": ["hello world"]})
    assert losses.shape == (1,)
    assert np.isfinite(losses).all()


def test_dispatched_model_ignores_explicit_device_and_warns(caplog):
    model, tokenizer = _make_tiny_gpt2_and_tokenizer()
    dispatched = cast(PreTrainedModel, dispatch_model(model, device_map={"": "cpu"}))

    with (
        caplog.at_level(logging.WARNING),
        patch.object(dispatched, "to", return_value=dispatched) as mock_to,
    ):
        wrapper = HuggingfaceCausalLMWrapper(dispatched, tokenizer, device="cuda")

    mock_to.assert_not_called()
    assert wrapper.device == torch.device("cpu")
    assert "hf_device_map" in caplog.text
    losses = wrapper.get_loss({"text": ["hello world"]})
    assert losses.shape == (1,)
    assert np.isfinite(losses).all()


@pytest.mark.parametrize(
    ("execution_device", "expected_device"),
    [
        (1, torch.device("cuda:1")),
        ("cuda:0", torch.device("cuda:0")),
        ("cpu", torch.device("cpu")),
    ],
)
def test_dispatched_model_with_hf_hook_uses_execution_device(monkeypatch, execution_device, expected_device):
    model, tokenizer = _make_tiny_gpt2_and_tokenizer()
    monkeypatch.setattr(model, "hf_device_map", {"transformer.wte": execution_device, "lm_head": "cpu"}, raising=False)
    monkeypatch.setattr(model, "_hf_hook", SimpleNamespace(execution_device=execution_device), raising=False)

    with patch.object(model, "to", return_value=model) as mock_to:
        wrapper = HuggingfaceCausalLMWrapper(model, tokenizer, device="auto")

    mock_to.assert_not_called()
    assert wrapper.device == expected_device


@pytest.mark.skipif(
    not (torch.cuda.is_available() or torch.backends.mps.is_available()),
    reason="requires real CUDA or MPS hardware",
)
def test_unsharded_model_auto_device_real_accelerator_inference():
    model, tokenizer = _make_tiny_gpt2_and_tokenizer()

    wrapper = HuggingfaceCausalLMWrapper(model, tokenizer, device="auto")

    assert next(wrapper.model.parameters()).device.type == wrapper.device.type
    losses = wrapper.get_loss({"text": ["hello world"]})
    assert losses.shape == (1,)
    assert np.isfinite(losses).all()
