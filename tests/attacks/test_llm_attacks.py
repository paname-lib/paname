# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import pytest
from transformers import AutoModelForCausalLM, AutoTokenizer

from paname.attacks.mia.loss_attack import LossMIA
from paname.attacks.mia.mink_mia import MinKMIA
from paname.attacks.mia.reference_model_attack import ReferenceModelMIA
from paname.estimator.huggingface_clm import HuggingfaceCLM


@pytest.fixture
def get_llm_loss_mia_inputs():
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
    loss_mia.predict(dataset_audit)


def test_llm_reference_model_mia(get_llm_loss_mia_inputs):

    # Load inputs
    model, tokenizer, dataset_audit = get_llm_loss_mia_inputs

    reference_model = AutoModelForCausalLM.from_pretrained("arnir0/Tiny-LLM")

    myhuggingfacemodel = HuggingfaceCLM(model)
    myreferencehuggingfacemodel = HuggingfaceCLM(reference_model)

    reference_model_mia = ReferenceModelMIA(myhuggingfacemodel, myreferencehuggingfacemodel)
    reference_model_mia.predict(dataset_audit)
