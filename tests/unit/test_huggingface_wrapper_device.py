# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Device placement behaviour of the HuggingFace language model wrapper.

Covers the multi-GPU contract: a model already distributed across several
devices (e.g. loaded with ``device_map="auto"``) must be used in place with
``device="auto"``, while a single-device model keeps being moved on demand.
All models are tiny and randomly initialized; no download is required.
"""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceCausalLMWrapper


requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
requires_two_gpus = pytest.mark.skipif(
    torch.cuda.device_count() < 2,
    reason="requires two CUDA devices",
)


@pytest.fixture(name="tiny_clm")
def make_tiny_clm():
    words = ["[PAD]", "[BOS]", "[EOS]"] + [chr(97 + i) for i in range(26)]
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token=None))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        model_max_length=64,
    )
    model = GPT2LMHeadModel(
        GPT2Config.from_dict(
            dict(
                vocab_size=len(words),
                n_embd=8,
                n_layer=1,
                n_head=2,
                n_positions=64,
                bos_token_id=tokenizer.bos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                # Untied embeddings so that lm_head can be sharded independently.
                tie_word_embeddings=False,
            )
        )
    )
    return model, tokenizer


@requires_cuda
def test_auto_moves_cpu_model_to_first_gpu(tiny_clm):
    model, tokenizer = tiny_clm

    wrapper = HuggingfaceCausalLMWrapper(model, tokenizer)

    assert wrapper.device == torch.device("cuda:0")
    assert all(param.device.type == "cuda" for param in model.parameters())
    losses = wrapper.get_loss({"text": ["a b c d", "e f g"]})
    assert losses.shape == (2,)


@requires_cuda
def test_auto_keeps_model_already_on_gpu(tiny_clm):
    model, tokenizer = tiny_clm
    model.to("cuda:0")
    first_ptr = next(model.parameters()).data_ptr()

    wrapper = HuggingfaceCausalLMWrapper(model, tokenizer)

    assert wrapper.device == torch.device("cuda:0")
    assert next(model.parameters()).data_ptr() == first_ptr


@requires_two_gpus
def test_unindexed_cuda_keeps_current_gpu(tiny_clm):
    model, tokenizer = tiny_clm
    model.to("cuda:1")

    wrapper = HuggingfaceCausalLMWrapper(model, tokenizer, device="cuda")

    assert wrapper.device == torch.device("cuda:1")
    assert next(model.parameters()).device == torch.device("cuda:1")


@requires_cuda
def test_sharded_model_is_used_in_place(tiny_clm):
    model, tokenizer = tiny_clm
    model.to("cuda:0")
    model.lm_head.to("cpu")  # Simulate a device_map-sharded model

    wrapper = HuggingfaceCausalLMWrapper(model, tokenizer)

    assert {param.device for param in model.parameters()} == {torch.device("cuda:0"), torch.device("cpu")}
    assert wrapper.device == torch.device("cuda:0")


@requires_cuda
def test_sharded_model_with_explicit_device_raises(tiny_clm):
    model, tokenizer = tiny_clm
    model.to("cuda:0")
    model.lm_head.to("cpu")

    with pytest.raises(ValueError, match="distributed across devices"):
        HuggingfaceCausalLMWrapper(model, tokenizer, device="cuda")


@requires_cuda
def test_dispatched_model_is_used_in_place(tiny_clm, tmp_path):
    model, tokenizer = tiny_clm
    model.save_pretrained(tmp_path)
    # Explicit multi-device map: genuine sharding even on a single-GPU machine
    # (the offloaded lm_head parameters are parked on the meta device).
    dispatched = AutoModelForCausalLM.from_pretrained(
        str(tmp_path), device_map={"lm_head": "cpu", "transformer": "cuda:0"}
    )
    assert dispatched.hf_device_map == {"lm_head": "cpu", "transformer": "cuda:0"}

    wrapper = HuggingfaceCausalLMWrapper(dispatched, tokenizer)

    assert wrapper.device == torch.device("cuda:0")
    assert {param.device for param in dispatched.parameters()} == {torch.device("cuda:0"), torch.device("meta")}
    losses = wrapper.get_loss({"text": ["a b c d"]})
    assert losses.shape == (1,)
    # Gradient path: logits come back on cuda:0 while the captured last-layer
    # inputs live on the offloaded layer's execution device (cpu).
    gradients = wrapper.get_loss_gradient_wrt_last_layer({"text": ["a b c d"]})
    assert gradients.shape[0] == 1
