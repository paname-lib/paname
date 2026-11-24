# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Masked language model energy signal, on a tiny randomly initialized BERT (no download)."""

import random

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import BertConfig, BertForMaskedLM, PreTrainedTokenizerFast

from paname.signal_extraction.extractors import MaskedLMEnergyExtractor
from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceMaskedLMWrapper


VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "a", "cat", "dog", "sat", "ran", "on", "mat", "big"]
SHORT_TEXT = "the cat sat"
LONG_TEXT = "a big dog ran on the mat the cat sat on a big mat"


def set_seed(seed=1337):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


@pytest.fixture(name="tokenizer", scope="module")
def fixture_tokenizer() -> PreTrainedTokenizerFast:
    # Word-level tokenizer built in memory, with BERT special tokens
    word_ids = {word: idx for idx, word in enumerate(VOCAB)}
    backend = Tokenizer(models.WordLevel(vocab=word_ids, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()  # type: ignore
    backend.post_processor = processors.TemplateProcessing(  # type: ignore
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", word_ids["[CLS]"]), ("[SEP]", word_ids["[SEP]"])]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )


@pytest.fixture(name="model", scope="module")
def fixture_model() -> BertForMaskedLM:
    set_seed()
    config = BertConfig(
        vocab_size=len(VOCAB),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    return BertForMaskedLM(config)


@pytest.fixture(name="wrapper", scope="module")
def fixture_wrapper(model, tokenizer) -> HuggingfaceMaskedLMWrapper:
    return HuggingfaceMaskedLMWrapper(model, tokenizer, device="cpu")


def test_energy_shape_and_finite(wrapper):
    energies = wrapper.get_masked_lm_energy({"text": [SHORT_TEXT, LONG_TEXT]}, n_masks=3)

    assert energies.shape == (2,)
    assert np.all(np.isfinite(energies))
    assert np.all(energies > 0)


def test_same_seed_gives_same_energy(wrapper):
    batch = {"text": [SHORT_TEXT, LONG_TEXT]}

    first = wrapper.get_masked_lm_energy(batch, n_masks=5, seed=1)
    second = wrapper.get_masked_lm_energy(batch, n_masks=5, seed=1)

    np.testing.assert_array_equal(first, second)


def test_full_masking_matches_manual_computation(wrapper, model, tokenizer):
    # With mask_ratio=1, every pattern masks all the non-special tokens, so the energy is deterministic.
    energy = wrapper.get_masked_lm_energy({"text": [SHORT_TEXT]}, n_masks=3, mask_ratio=1.0)

    input_ids = tokenizer([SHORT_TEXT], return_tensors="pt")["input_ids"]
    masked_input_ids = input_ids.clone()
    masked_input_ids[0, 1:-1] = tokenizer.mask_token_id  # all tokens but [CLS] and [SEP]
    with torch.no_grad():
        log_probs = torch.log_softmax(model(input_ids=masked_input_ids).logits, dim=-1)
    positions = torch.arange(1, input_ids.shape[1] - 1)
    expected = -log_probs[0, positions, input_ids[0, positions]].sum().item()

    np.testing.assert_allclose(energy[0], expected, rtol=1e-5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_masks": 0}, "n_masks"),
        ({"mask_ratio": 0.0}, "mask_ratio"),
        ({"mask_ratio": 1.5}, "mask_ratio"),
    ],
)
def test_invalid_parameters_raise(wrapper, kwargs, match):
    with pytest.raises(ValueError, match=match):
        wrapper.get_masked_lm_energy({"text": [SHORT_TEXT]}, **kwargs)


def test_extractor_matches_wrapper(wrapper):
    batch = {"text": [SHORT_TEXT, LONG_TEXT]}
    extractor = MaskedLMEnergyExtractor(n_masks=4, mask_ratio=0.3, seed=7)

    np.testing.assert_array_equal(
        extractor.extract(wrapper, batch),
        wrapper.get_masked_lm_energy(batch, n_masks=4, mask_ratio=0.3, seed=7),
    )
