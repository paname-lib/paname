# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Check questionnaire signal assumptions with tiny offline models."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sklearn.linear_model import LinearRegression, LogisticRegression
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import BatchEncoding, PreTrainedTokenizerFast
from transformers.modeling_outputs import CausalLMOutput

from paname.extraction_techniques.mia.attack_model import DirectAttackModelMIA
from paname.extraction_techniques.mia.loss import LossMIA
from paname.signal_extraction.extractors import LastLayerGradientExtractor, LogitsExtractor, LossExtractor
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceCausalLMWrapper,
    HuggingfaceMaskedLMWrapper,
)
from paname.signal_extraction.model_wrappers.huggingface_token_classification import (
    HuggingfaceTokenClassificationWrapper,
)
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper, ScikitRegressorWrapper
from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper


class ToyTokenModel(torch.nn.Module):
    """An embedding and a linear head, with the public HF output convention."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=6)
        self.embeddings = torch.nn.Embedding(6, 4)
        self.head = torch.nn.Linear(4, 6)

    def forward(self, input_ids, attention_mask=None):
        del attention_mask
        return CausalLMOutput(logits=self.head(self.embeddings(input_ids)))


@pytest.fixture(name="token_batch")
def fixture_token_batch():
    ids = torch.tensor([[2, 3, 4], [3, 4, 2]])
    return BatchEncoding({"input_ids": ids, "labels": ids, "attention_mask": torch.ones_like(ids)})


@pytest.fixture(
    name="token_wrapper",
    params=[HuggingfaceCausalLMWrapper, HuggingfaceMaskedLMWrapper, HuggingfaceTokenClassificationWrapper],
)
def fixture_token_wrapper(request, token_batch):
    vocabulary = {"[PAD]": 0, "[MASK]": 1, "a": 2, "b": 3, "c": 4, "[UNK]": 5}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocabulary, unk_token="[UNK]")),
        pad_token="[PAD]",
        mask_token="[MASK]",
        unk_token="[UNK]",
        model_max_length=8,
    )
    return request.param(ToyTokenModel(), tokenizer, custom_preprocess_batch=lambda _: token_batch, device="cpu")


def test_huggingface_token_signals_are_not_classification_vectors(token_wrapper):
    batch = {"text": ["a b c", "b c a"]}
    logits = LogitsExtractor().extract(token_wrapper, batch)
    losses = LossExtractor().extract(token_wrapper, batch)
    gradients = LastLayerGradientExtractor().extract(token_wrapper, batch)
    assert logits.shape == (2, 3, 6)
    assert losses.shape == (2,)
    assert gradients.shape == (2, 6, 5)
    assert np.isfinite(losses).all()
    np.testing.assert_array_equal(LossMIA.compute_mia_score_from_signals(losses), -losses)
    # These gradients have a fixed feature shape despite variable token lengths.
    classifier = LogisticRegression().fit(gradients.reshape(2, -1), [0, 1])
    scores = DirectAttackModelMIA.compute_mia_score_from_signals(gradients, classifier)
    assert scores.shape == (2,)
    assert np.isfinite(scores).all()


def test_torch_classifier_provides_class_scores_and_label_methods():
    wrapper = TorchClassifierWrapper(torch.nn.Linear(2, 3), torch.nn.CrossEntropyLoss(reduction="none"))
    batch = (torch.tensor([[0.0, 1.0], [1.0, 0.0]]), torch.tensor([0, 1]))
    logits = wrapper.get_logits(batch)
    assert logits.shape == (2, 3)
    assert wrapper.get_loss(batch).shape == (2,)
    np.testing.assert_array_equal(wrapper.get_true_labels(batch), [0, 1])
    np.testing.assert_array_equal(wrapper.get_predicted_labels(batch), logits.argmax(axis=1))


def test_scikit_classifier_log_probabilities_are_usable_class_scores():
    features = np.array([[0.0, 1.0], [1.0, 0.0], [0.1, 0.9], [0.9, 0.1]])
    labels = np.array([0, 1, 0, 1])
    model = LogisticRegression().fit(features, labels)
    wrapper = ScikitClassifierWrapper(model)
    batch = (features, labels)
    logits = wrapper.get_logits(batch)
    assert logits.shape == (4, 2)
    probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(probabilities, model.predict_proba(features))
    np.testing.assert_allclose(wrapper.get_loss(batch), -logits[np.arange(4), labels])
    np.testing.assert_array_equal(wrapper.get_predicted_labels(batch), logits.argmax(axis=1))


def test_scikit_regressor_exposes_scalar_loss_features():
    features = np.array([[0.0], [1.0], [2.0]])
    labels = np.array([0.0, 1.0, 4.0])
    model = LinearRegression().fit(features, labels)
    wrapper = ScikitRegressorWrapper(model)
    losses = wrapper.get_loss((features, labels))
    assert losses.shape == (3,)
    np.testing.assert_allclose(losses, (labels - model.predict(features)) ** 2)


def test_onnx_loss_and_logits_work_without_label_extraction_methods():
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    # pylint: disable=import-outside-toplevel
    from paname.signal_extraction.model_wrappers.onnx_classifier import ONNXWrapper

    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("Identity", ["input"], ["output"])],
        "class-scores",
        [onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [None, 2])],
        [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [None, 2])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 13)], ir_version=7)
    with pytest.warns(UserWarning, match="default processing"):
        wrapper = ONNXWrapper(model, providers=["CPUExecutionProvider"])
    batch = {"input": np.array([[1.0, 2.0], [3.0, 1.0]], dtype=np.float32), "output": np.array([1, 0])}
    assert wrapper.get_logits(batch).shape == (2, 2)
    assert wrapper.get_loss(batch).shape == (2,)
    assert not hasattr(wrapper, "get_true_labels")
    assert not hasattr(wrapper, "get_predicted_labels")
