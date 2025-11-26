# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from paname.attacks.mia.loss_attack import LossMIA
from paname.attacks.mia.mink_mia import MinKMIA
from paname.attacks.mia.reference_model_attack import ReferenceModelMIA
from paname.estimator.huggingface_clm import HuggingfaceCLM
from paname.io.dataset import OnMemoryDataset


@pytest.fixture(name="get_llm_loss_mia_inputs")
def fixture_get_llm_loss_mia_inputs():
    # User Inputs

    # Model

    model_name = "distilgpt2"
    model = AutoModelForCausalLM.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Dataset
    dataset_audit = [
        "bonjour",
        "comment ça va ?",
        "Bien et toi ?",
        "zblurbfdsj jfdsjfds jfds",
        "bbbbbbbbbbbbb",
        "aaaaaa",
    ]
    dataset_audit = OnMemoryDataset(dataset_audit)

    def text_collate_fn(batch):
        # batch is list of (text, label) tuples from UserDataset
        texts = [item[0] for item in batch]

        if all([item[1] is None for item in batch]):
            labels = None
        else:
            labels = torch.tensor([item[1] for item in batch])

        # Tokenize ? Apriori not needed as we use the model to tokenize
        # tokenized = tokenizer(texts, return_tensors="pt", padding=True)
        # Or if labels are None:
        # return tokenized["input_ids"], None

        return texts, labels

    dataset_audit = DataLoader(dataset_audit, batch_size=4, collate_fn=text_collate_fn)

    return model, tokenizer, dataset_audit


def test_llm_loss_mia(get_llm_loss_mia_inputs):

    # Load inputs
    model, tokenizer, dataset_audit = get_llm_loss_mia_inputs

    myhuggingfacemodel = HuggingfaceCLM(model)

    loss_mia = LossMIA(myhuggingfacemodel)
    loss_mia.predict(dataset_audit)


def test_llm_mink_mia(get_llm_loss_mia_inputs):

    # Load inputs
    model, tokenizer, dataset_audit = get_llm_loss_mia_inputs

    myhuggingfacemodel = HuggingfaceCLM(model)

    loss_mia = MinKMIA(myhuggingfacemodel)
    with pytest.raises(NotImplementedError):
        loss_mia.predict(dataset_audit)


def test_llm_reference_model_mia(get_llm_loss_mia_inputs):

    # Load inputs
    model, tokenizer, dataset_audit = get_llm_loss_mia_inputs

    reference_model = AutoModelForCausalLM.from_pretrained("arnir0/Tiny-LLM")

    myhuggingfacemodel = HuggingfaceCLM(model)
    myreferencehuggingfacemodel = HuggingfaceCLM(reference_model)

    reference_model_mia = ReferenceModelMIA(myhuggingfacemodel, myreferencehuggingfacemodel)
    reference_model_mia.predict(dataset_audit)
