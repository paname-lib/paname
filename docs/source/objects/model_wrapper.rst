..
   SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense

Model wrappers
==============

A model wrapper adapts a target model to the capabilities required by an
extraction technique. It exposes operations such as per-sample loss, logits,
gradients, or generation without requiring the attack to depend on a particular
model backend. Signal extractors call these operations on batches supplied by a
dataloader; see :doc:`data` and :doc:`signal_extractor`.

Choosing a wrapper
------------------

Choose a wrapper for the model's backend and check that it provides the
capabilities required by the attack. For example, ``LossMIA`` needs a wrapper
that implements ``get_loss``. A wrapper that supports generation is not
necessarily able to provide loss or gradients.

The batch format must also match the wrapper: for example, the scikit-learn and
PyTorch classifier wrappers expect supervised ``(x, y)`` batches, whereas the
default Hugging Face language-model preprocessing expects a batch with a
``text`` field. Some wrappers accept custom preprocessing or collation.
The Hugging Face example in :doc:`extraction_techniques` shows a wrapper used
with a dataset, dataloader builder, and attack.

Wrapper capabilities
--------------------

Capabilities are described by protocols in
:mod:`paname.signal_extraction.model_wrappers.base`. A wrapper can implement
one or several protocols; an attack or signal extractor declares the ones it
needs. Examples include:

* :class:`~paname.signal_extraction.model_wrappers.base.LossModelWrapper`:
  ``get_loss`` returns one loss per sample.
* :class:`~paname.signal_extraction.model_wrappers.base.LogitsModelWrapper`:
  ``get_logits`` returns model outputs for each sample.
* :class:`~paname.signal_extraction.model_wrappers.base.TrueLabelModelWrapper`
  and :class:`~paname.signal_extraction.model_wrappers.base.PredictedLabelModelWrapper`:
  provide true and predicted labels.
* :class:`~paname.signal_extraction.model_wrappers.base.LossGradientModelWrapper`
  and :class:`~paname.signal_extraction.model_wrappers.base.AllParametersGradientModelWrapper`:
  provide gradients of the loss with respect to the last layer or all
  parameters, respectively.
* :class:`~paname.signal_extraction.model_wrappers.base.ActualCausalLogProbsWrapper`
  and :class:`~paname.signal_extraction.model_wrappers.base.TopKCausalLogProbsWrapper`:
  provide observed-token or top-k causal log-probabilities.
* :class:`~paname.signal_extraction.model_wrappers.base.MaskedLMEnergyModelWrapper`:
  provides masked language-model energy.
* :class:`~paname.signal_extraction.model_wrappers.base.TextGenerationWrapper`
  and :class:`~paname.signal_extraction.model_wrappers.base.ImageGenerationWrapper`:
  provide text or image generation.

Combined protocols, such as
:class:`~paname.signal_extraction.model_wrappers.base.LogitsAndTrueLabelModelWrapper`,
group capabilities needed together by an attack. White-box reconstruction
protocols also cover parameters, input shapes, and gradient reconstruction errors.
See the API reference for the complete protocol signatures.

Adding a custom model wrapper
-----------------------------

1. Identify the attack's required wrapper protocols and the batch format
   produced by the dataloader.
2. Implement the required protocol methods for the target model. By
   convention, explicitly inherit from the protocols and parameterize them
   with the batch type; no common concrete wrapper base class is required.
3. Return signals in the shapes expected by the protocols, preserving sample
   order. For example, ``get_loss`` returns a one-dimensional array with one
   value per sample. Configure inference deterministically where appropriate,
   while retaining gradient access for gradient-based techniques.
4. Test the wrapper with representative batches and the intended extractor or
   attack.

See :doc:`../adding_attack` for an implementation example and the
``examples/cookbook/quickstart/4.custom_wrapper_example.ipynb`` notebook for a
custom wrapper walkthrough.


Available wrappers
------------------

These concrete wrappers can be imported from
``paname.signal_extraction.model_wrappers``. The first group uses core
dependencies; the second requires an optional extra.

Hugging Face language models
~~~~~~~~~~~~~~~~~~~~~~~~~~~

HuggingfaceCausalLMWrapper
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: paname.signal_extraction.model_wrappers.huggingface_lm.HuggingfaceCausalLMWrapper
   :no-members:
   :no-index:

HuggingfaceMaskedLMWrapper
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: paname.signal_extraction.model_wrappers.huggingface_lm.HuggingfaceMaskedLMWrapper
   :no-members:
   :no-index:

HuggingfaceTokenClassificationWrapper
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: paname.signal_extraction.model_wrappers.huggingface_token_classification.HuggingfaceTokenClassificationWrapper
   :no-members:
   :no-index:

scikit-learn
~~~~~~~~~~~~

SklearnClassifierWrapper
^^^^^^^^^^^^^^^^^^^^^^^^

Wraps a classifier providing ``predict`` and ``predict_proba``. It exposes
loss, log-probability-based logits, true labels, and predicted labels.

.. autoclass:: paname.signal_extraction.model_wrappers.sklearn.SklearnClassifierWrapper
   :no-members:
   :no-index:

SklearnRegressorWrapper
^^^^^^^^^^^^^^^^^^^^^^^

Wraps a regressor providing ``predict`` and exposes per-sample squared error.

.. autoclass:: paname.signal_extraction.model_wrappers.sklearn.SklearnRegressorWrapper
   :no-members:
   :no-index:

PyTorch
~~~~~~~

TorchClassifierWrapper
^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: paname.signal_extraction.model_wrappers.torch_classifier.TorchClassifierWrapper
   :no-members:
   :no-index:

OpenAI-compatible APIs
~~~~~~~~~~~~~~~~~~~~~~

OpenAICompatibleLLMWrapper
^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: paname.signal_extraction.model_wrappers.online_api_lm.OpenAICompatibleLLMWrapper
   :no-members:
   :no-index:

Other backends
~~~~~~~~~~~~~~~~~

PANAME gives access to other wrappers compatible with additionnal supports. 
These wrappers are imported lazily. Install the relevant extra before 
importing or using one; see :doc:`../installation`.

ONNXWrapper
^^^^^^^^^^^

The :class:`~paname.signal_extraction.model_wrappers.onnx.ONNXWrapper` runs ONNX
models through ONNX Runtime and provides loss and logits. Requires ``onnx-cpu``
or ``onnx-gpu``.

DiffusersTextToImageWrapper
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The :class:`~paname.signal_extraction.model_wrappers.huggingface_diffusers.DiffusersTextToImageWrapper`
generates images from prompts using a Hugging Face diffusion pipeline. Requires
``diffusion``.

GGUFModelWrapper
^^^^^^^^^^^^^^^^

The :class:`~paname.signal_extraction.model_wrappers.gguf_lm.GGUFModelWrapper`
uses llama.cpp for GGUF language models, providing loss, causal logits and
log-probabilities, and text generation. Requires ``gguf-llm``.

VllmModelWrapper
^^^^^^^^^^^^^^^^

The :class:`~paname.signal_extraction.model_wrappers.vllm_offline_lm.VllmModelWrapper`
uses vLLM for offline language-model inference, providing loss, causal
log-probabilities, and text generation. Requires ``vllm-llm``; the extra is not
directly available on macOS or CPU.
