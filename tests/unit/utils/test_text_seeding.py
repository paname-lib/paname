# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Offline seeding checks with tiny randomly initialized language models."""

from unittest.mock import patch

import numpy as np
import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertForMaskedLM, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from paname.extraction_techniques.mia.neighborhood import NeighborhoodMIA
from paname.io.huggingface import make_mia_inputs_huggingface
from paname.perturbators.text_neighbors import TextNeighborPerturbator
from paname.signal_extraction.model_wrappers.base import ModelWrapperBase
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceCausalLMWrapper,
    HuggingfaceMaskedLMWrapper,
)
from paname.signal_extraction.model_wrappers.text_sampling import TextSamplingParameters


@pytest.fixture(name="tiny_mlm")
def make_tiny_mlm():
    words = ["[PAD]", "[UNK]", "[MASK]", "[BOS]", "[EOS]"] + [chr(97 + i) for i in range(26)]
    backend = Tokenizer(WordLevel({word: i for i, word in enumerate(words)}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        mask_token="[MASK]",
        bos_token="[BOS]",
        eos_token="[EOS]",
        model_max_length=64,
    )
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(7).get_state())
        model = BertForMaskedLM(
            BertConfig.from_dict(
                dict(
                    vocab_size=len(words),
                    hidden_size=8,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    intermediate_size=16,
                    max_position_embeddings=64,
                )
            )
        )
    return model, tokenizer


def test_mlm_random_masking_uses_local_seed(tiny_mlm):
    model, tokenizer = tiny_mlm
    # Enough tokens to exercise random masking reliably, including seed=0.
    batch = {"text": ["a b c d e f g h i j k l m n o p q r s t"] * 4}

    def mask_inputs(seed):
        wrapper = HuggingfaceMaskedLMWrapper(model, tokenizer, device="cpu", seed=seed)
        captured = []
        hook = model.register_forward_pre_hook(
            lambda module, args, kwargs: captured.append(kwargs["input_ids"].clone()), with_kwargs=True
        )
        try:
            wrapper.get_logits(batch)
            wrapper.get_logits(batch)
            wrapper.reset_seed(seed)
            wrapper.get_logits(batch)
        finally:
            hook.remove()
        assert len(captured) == 3
        return tuple(captured)

    state = torch.get_rng_state().clone()
    first, second, reset = mask_inputs(0)
    replay, _, _ = mask_inputs(0)
    different, _, _ = mask_inputs(1)
    assert torch.equal(first, replay)
    assert torch.equal(first, reset)
    assert not torch.equal(first, second)
    assert not torch.equal(first, different)
    assert torch.equal(state, torch.get_rng_state())


class _TextLossWrapper(ModelWrapperBase):
    def get_causal_logprobs(self, batch):
        raise NotImplementedError

    def get_loss(self, batch):
        return np.array([sum(ord(char) for char in text) for text in batch["text"]], dtype=float)


def test_neighborhood_reseeds_used_generator_without_random_mlm_masking(tiny_mlm):
    model, tokenizer = tiny_mlm
    batch = {"text": ["a b c d e f g h i j k l"]}

    def scores(seed):
        with (
            patch("paname.perturbators.text_neighbors.AutoTokenizer.from_pretrained", return_value=tokenizer),
            patch("paname.perturbators.text_neighbors.AutoModelForMaskedLM.from_pretrained", return_value=model),
        ):
            generator = TextNeighborPerturbator(seed=999, max_tokens_to_mask=4, device="cpu")
        generator.perturbate(batch, num_perturb=3)
        mia = NeighborhoodMIA(_TextLossWrapper(), custom_neighbor_perturbator=generator, num_neighbor=3, seed=seed)
        dataset, builder = make_mia_inputs_huggingface(Dataset.from_dict(batch))
        return mia.compute_mia_score(dataset, builder)

    state = torch.get_rng_state().clone()
    np.testing.assert_array_equal(scores(0), scores(0))
    assert not np.array_equal(scores(0), scores(1))
    assert torch.equal(state, torch.get_rng_state())


def test_causal_generation_replays_and_restores_rng_on_success_and_error(tiny_mlm):
    _, tokenizer = tiny_mlm
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(7).get_state())
        model = GPT2LMHeadModel(
            GPT2Config.from_dict(
                dict(
                    vocab_size=len(tokenizer),
                    n_embd=8,
                    n_layer=1,
                    n_head=2,
                    n_positions=64,
                    bos_token_id=tokenizer.bos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            )
        )
    wrapper = HuggingfaceCausalLMWrapper(model, tokenizer, device="cpu")
    batch = {"text": ["a b c"]}
    sampling = TextSamplingParameters(seed=0, max_new_tokens=8, top_k=0)
    state = torch.get_rng_state().clone()
    first = wrapper.generate_text(batch, sampling)
    assert wrapper.generate_text(batch, sampling) == first
    assert wrapper.generate_text(batch, TextSamplingParameters(seed=1, max_new_tokens=8, top_k=0)) != first
    assert torch.equal(state, torch.get_rng_state())

    def broken_generate(**_kwargs):
        torch.rand(3)
        raise RuntimeError("generation failed")

    with patch.object(model, "generate", side_effect=broken_generate), pytest.raises(RuntimeError, match="failed"):
        wrapper.generate_text(batch, sampling)
    assert torch.equal(state, torch.get_rng_state())
