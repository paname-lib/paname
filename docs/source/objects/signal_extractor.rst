..
   SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense
   
Signal extractors
=================

Signal extractors obtain information from a model wrapper for an extraction
technique. A signal can be a loss, a prediction, a gradient, or another
model-dependent quantity. The attack then uses these signals to compute its
own scores or generate candidates; a signal is not necessarily an attack score.

Using an extractor
------------------

Most extractors implement ``SignalExtractor.extract(model_wrapper, batch)``.
The wrapper must provide the capability required by the extractor, and the
batch must have the format expected by that wrapper. The dataloader determines
the order in which samples are processed. See :doc:`model_wrapper` and
:doc:`data` for these interfaces.

For example, using the ``wrapper``, ``audit_dataset``, and
``dataloader_builder`` from the Hugging Face example in
:doc:`extraction_techniques`:

.. code-block:: python

   from paname.signal_extraction.extractors import LossExtractor

   batch = next(iter(dataloader_builder(audit_dataset)))
   losses = LossExtractor().extract(wrapper, batch)
   print(losses)

This returns one loss per sample in that batch. ``LossMIA`` uses the negative
of the loss as its membership score. To process a whole dataset directly,
iterate over its dataloader and preserve batch order when combining results.

.. autoclass:: paname.signal_extraction.extractors.SignalExtractor
   :members: extract
   :no-index:

``ParameterExtractor`` is different: it inherits from
``ModelOnlySignalExtractor`` and takes only a wrapper, not a batch.

.. autoclass:: paname.signal_extraction.extractors.ModelOnlySignalExtractor
   :members: extract
   :no-index:

Adding an extractor
-------------------

Reuse an existing extractor when it already provides the needed signal.
Otherwise, subclass ``SignalExtractor`` and implement ``extract`` against an
appropriate wrapper protocol rather than a concrete backend. Return the signal
in the shape expected by the consumer and preserve sample order. For an
extractor that needs only the model, use ``ModelOnlySignalExtractor``.
See :doc:`../adding_attack` for an example.

Available extractors
--------------------

The extractors below are available from
``paname.signal_extraction.extractors``. The listed wrapper operations
identify the capabilities needed to use each extractor.

Labels and predictions
~~~~~~~~~~~~~~~~~~~~~~

TrueLabelExtractor
^^^^^^^^^^^^^^^^^^

Returns true labels from the batch using ``get_true_labels``.

.. autoclass:: paname.signal_extraction.extractors.TrueLabelExtractor
   :no-members:
   :no-index:

PredictedLabelExtractor
^^^^^^^^^^^^^^^^^^^^^^^

Returns model predictions using ``get_predicted_labels``.

.. autoclass:: paname.signal_extraction.extractors.PredictedLabelExtractor
   :no-members:
   :no-index:

LossExtractor
^^^^^^^^^^^^^

Returns a per-sample loss using ``get_loss``.

.. autoclass:: paname.signal_extraction.extractors.LossExtractor
   :no-members:
   :no-index:

LogitsExtractor
^^^^^^^^^^^^^^^

Returns model logits using ``get_logits``.

.. autoclass:: paname.signal_extraction.extractors.LogitsExtractor
   :no-members:
   :no-index:

TrueClassLogitExtractor
^^^^^^^^^^^^^^^^^^^^^^^

Requires both ``get_logits`` and ``get_true_labels``.

.. autoclass:: paname.signal_extraction.extractors.TrueClassLogitExtractor
   :no-members:
   :no-index:

Language-model signals and generation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

ActualCausalLogProbsExtractor
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Requires ``get_causal_logprobs``.

.. autoclass:: paname.signal_extraction.extractors.ActualCausalLogProbsExtractor
   :no-members:
   :no-index:

TopKCausalLogProbsExtractor
^^^^^^^^^^^^^^^^^^^^^^^^^^^

Requires ``get_causal_logprobs_topk``. Its ``extract`` method also accepts
``sampling_parameters`` to configure the top-k signal.

.. autoclass:: paname.signal_extraction.extractors.TopKCausalLogProbsExtractor
   :no-members:
   :no-index:

MaskedLMEnergyExtractor
^^^^^^^^^^^^^^^^^^^^^^^

Computes masked language-model energy through ``get_masked_lm_energy``. Its
constructor configures the number of masks, mask ratio, and seed.

.. autoclass:: paname.signal_extraction.extractors.MaskedLMEnergyExtractor
   :no-members:
   :no-index:

TextGenerationExtractor
^^^^^^^^^^^^^^^^^^^^^^^

Checks the sampling parameters and calls ``generate_text``. It returns
generated text batches and their finish reasons.

.. autoclass:: paname.signal_extraction.extractors.TextGenerationExtractor
   :no-members:
   :no-index:

Gradients and model information
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

LastLayerGradientExtractor
^^^^^^^^^^^^^^^^^^^^^^^^^^

Returns per-sample loss gradients with respect to the last layer using
``get_loss_gradient_wrt_last_layer``.

.. autoclass:: paname.signal_extraction.extractors.LastLayerGradientExtractor
   :no-members:
   :no-index:

AllParametersGradientExtractor
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Returns per-sample loss gradients with respect to all parameters using
``get_loss_gradient_wrt_all_params``.

.. autoclass:: paname.signal_extraction.extractors.AllParametersGradientExtractor
   :no-members:
   :no-index:

AllParametersGradientReconstructionErrorExtractor
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Calls ``get_loss_gradient_reconstruction_error`` with target gradients and a
reconstruction loss. It can also return gradients of that error with respect
to the input.

.. autoclass:: paname.signal_extraction.extractors.AllParametersGradientReconstructionErrorExtractor
   :no-members:
   :no-index:

ParameterExtractor
^^^^^^^^^^^^^^^^^^

Returns model parameters using ``get_parameters``. Its ``extract`` method
takes only the model wrapper.

.. autoclass:: paname.signal_extraction.extractors.ParameterExtractor
   :no-members:
   :no-index:

InputShapeExtractor
^^^^^^^^^^^^^^^^^^^

Requires ``get_input_shape``.

.. autoclass:: paname.signal_extraction.extractors.InputShapeExtractor
   :no-members:
   :no-index:

EmbeddingsExtractor
^^^^^^^^^^^^^^^^^^^

Returns embeddings using ``get_embeddings``.

.. autoclass:: paname.signal_extraction.extractors.EmbeddingsExtractor
   :no-members:
   :no-index:

