# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

"""Wrapper around target models to abstract signal computation."""

from paname.signal_extraction.model_wrappers.huggingface_lm import HuggingfaceLanguageModelingWrapper
from paname.signal_extraction.model_wrappers.onnx_classifier import ONNXWrapper
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper, ScikitRegressorWrapper
from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper


__all__ = [
    "HuggingfaceLanguageModelingWrapper",
    "ONNXWrapper",
    "ScikitClassifierWrapper",
    "ScikitRegressorWrapper",
    "TorchClassifierWrapper",
]
