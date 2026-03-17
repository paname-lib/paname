from paname.zoo.entries.cifar10_mobilenet import cifar10_mobilenet

# from paname.zoo.entries.pythia_wikitext_clm import pythia_wikitext
from paname.zoo.entries.synthetic_classification_rf import synthetic_classification_randomforest
from paname.zoo.entries.synthetic_regression_rf import synthetic_regression_randomforest


ZOO_ENTRIES = {
    "synthetic-classification-rf": synthetic_classification_randomforest,
    "synthetic-regression-rf": synthetic_regression_randomforest,
    # "pythia-70m-wikitext": pythia_wikitext,
    "cifar10-mobilenet-v3": cifar10_mobilenet,
}

__all__ = [
    "synthetic_classification_randomforest",
    "synthetic_regression_randomforest",
    # "pythia_wikitext",
    "cifar10_mobilenet",
    "ZOO_ENTRIES",
]
