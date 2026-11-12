# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Signal selection and transformation with wrapper doubles only."""

from unittest.mock import Mock

import numpy as np
import pytest

from paname.signal_extraction.extractors import (
    ActualCausalLogProbsExtractor,
    EmbeddingsExtractor,
    LastLayerGradientExtractor,
    LogitsExtractor,
    LossExtractor,
    PredictedLabelExtractor,
    TextGenerationExtractor,
    TopKCausalLogProbsExtractor,
    TrueClassLogitExtractor,
    TrueLabelExtractor,
)
from paname.signal_extraction.model_wrappers.base import (
    ActualCausalLogProbsWrapper,
    EmbeddingsModelWrapper,
    FinishReasons,
    LogitsAndTrueLabelModelWrapper,
    LogitsModelWrapper,
    LossGradientModelWrapper,
    LossModelWrapper,
    PredictedLabelModelWrapper,
    TextGenerationWrapper,
    TopKCausalLogProbsWrapper,
    TrueLabelModelWrapper,
)
from paname.signal_extraction.model_wrappers.text_sampling import TextSamplingParameters


@pytest.mark.parametrize(
    "extractor, protocol, method, signal",
    [
        (TrueLabelExtractor(), TrueLabelModelWrapper, "get_true_labels", np.array([1, 0])),
        (PredictedLabelExtractor(), PredictedLabelModelWrapper, "get_predicted_labels", np.array([0, 0])),
        (LossExtractor(), LossModelWrapper, "get_loss", np.array([0.5, 2.0])),
        (LogitsExtractor(), LogitsModelWrapper, "get_logits", np.array([[1.0, 2.0], [3.0, 4.0]])),
        (EmbeddingsExtractor(), EmbeddingsModelWrapper, "get_embeddings", np.array([[1.0], [2.0]])),
        (
            LastLayerGradientExtractor(),
            LossGradientModelWrapper,
            "get_loss_gradient_wrt_last_layer",
            np.array([[[1.0, 2.0]], [[3.0, 4.0]]]),
        ),
        (
            ActualCausalLogProbsExtractor(),
            ActualCausalLogProbsWrapper,
            "get_causal_logprobs",
            [np.array([-1.0]), np.array([-2.0, -3.0])],
        ),
    ],
    ids=["true-label", "predicted-label", "loss", "logits", "embeddings", "gradient", "ragged-logprobs"],
)
def test_extractor_delegates_to_wrapper_without_changing_signal(extractor, protocol, method, signal):
    wrapper = Mock(spec=protocol)
    operation = getattr(wrapper, method)
    operation.return_value = signal
    batch = {"text": ["first", "second"]}

    assert extractor.extract(wrapper, batch) is signal
    operation.assert_called_once_with(batch)


def test_true_class_logits_follow_labels_and_sample_order():
    wrapper = Mock(spec=LogitsAndTrueLabelModelWrapper)
    wrapper.get_logits.return_value = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]])
    wrapper.get_true_labels.return_value = np.array([2, 0])
    batch = Mock()

    signal = TrueClassLogitExtractor().extract(wrapper, batch)

    np.testing.assert_array_equal(signal, [30.0, 40.0])
    wrapper.get_logits.assert_called_once_with(batch)
    wrapper.get_true_labels.assert_called_once_with(batch)


def test_topk_extractor_forwards_sampling_parameters():
    wrapper = Mock(spec=TopKCausalLogProbsWrapper)
    signal = [(np.array([[1, 2]]), np.array([[-0.1, -0.2]]))]
    wrapper.get_causal_logprobs_topk.return_value = signal
    batch = {"text": ["prompt"]}
    parameters = TextSamplingParameters(top_k=2)

    assert TopKCausalLogProbsExtractor().extract(wrapper, batch, parameters) is signal
    wrapper.get_causal_logprobs_topk.assert_called_once_with(batch, sampling_parameters=parameters)


def test_text_generation_validates_before_generating_and_forwards_results():
    wrapper = Mock(spec=TextGenerationWrapper)
    result = ([{"text": ["completion"]}], [[FinishReasons.finishes_because_of_eos]])
    wrapper.generate_text.return_value = result
    parameters = TextSamplingParameters(max_new_tokens=3)
    batch = {"text": ["prompt"]}

    assert TextGenerationExtractor().extract(wrapper, batch, parameters) is result
    assert [call[0] for call in wrapper.mock_calls] == ["check_sampling_parameters", "generate_text"]
    wrapper.check_sampling_parameters.assert_called_once_with(parameters)
    wrapper.generate_text.assert_called_once_with(batch=batch, sampling_parameters=parameters)


def test_text_generation_rejects_unsupported_parameters_before_generating():
    wrapper = Mock(spec=TextGenerationWrapper)
    wrapper.check_sampling_parameters.side_effect = ValueError("unsupported sampling")

    with pytest.raises(ValueError, match="unsupported sampling"):
        TextGenerationExtractor().extract(wrapper, {"text": ["prompt"]})

    wrapper.generate_text.assert_not_called()
