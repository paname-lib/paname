# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from paname.zoo.entries.bert_imdb_mlm import bert_imdb_mlm
from paname.zoo.entries.cifar10_mobilenet import cifar10_mobilenet
from paname.zoo.entries.cifar10_mobilenet_onnx import cifar10_mobilenet_onnx
from paname.zoo.entries.gpt2_imdb_clm import gpt2_imdb_clm
from paname.zoo.entries.gpt2_wikitext_clm import gpt2_wikitext
from paname.zoo.entries.pythia_wikitext_clm import pythia_wikitext
from paname.zoo.entries.synthetic_classification_rf import synthetic_classification_randomforest
from paname.zoo.entries.synthetic_regression_rf import synthetic_regression_randomforest


ZOO_ENTRIES = {
    "synthetic-classification-rf": synthetic_classification_randomforest,
    "synthetic-regression-rf": synthetic_regression_randomforest,
    "pythia-70m-wikitext": pythia_wikitext,
    "gpt2-wikitext": gpt2_wikitext,
    "gpt2-imdb-clm": gpt2_imdb_clm,
    "cifar10-mobilenet-v3": cifar10_mobilenet,
    "cifar10-mobilenet-v3-onnx": cifar10_mobilenet_onnx,
    "bert-base-cased-imdb-mlm": bert_imdb_mlm,
}

__all__ = [
    "synthetic_classification_randomforest",
    "synthetic_regression_randomforest",
    "pythia_wikitext",
    "gpt2_wikitext",
    "gpt2_imdb_clm",
    "cifar10_mobilenet",
    "cifar10_mobilenet_onnx",
    "bert_imdb_mlm",
    "ZOO_ENTRIES",
]
