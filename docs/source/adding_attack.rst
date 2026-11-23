..
   SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
..
   SPDX-License-Identifier: LicenseRef-PanameLicense

Adding a new attack
===================

This guide describes how to implement a new metric-based Membership Inference Attack (MIA) in PANAME, i.e. an attack deriving from :class:`~paname.extraction_techniques.mia.base.SignalBasedAbstractMIA`.

What are the ingredients of an MIA?
-----------------------------------
A metric-based MIA computes a score ``score(x)`` for each input sample ``x``: the higher the score, the more likely ``x`` belongs to the training set.

Scores are computed from *signals*, i.e. quantities obtained from the model on each sample (loss values, logits, gradients...). Implementing an attack therefore involves three objects:

* a **model wrapper**, which exposes a capability of the audited model (e.g. computing a per-sample loss);
* a **signal extractor**, which uses this capability to compute a signal on a batch;
* the **attack class**, which turns the signals into membership scores.

A more extensive presentation of MIAs is given in :doc:`theory`.

1. Providing the signal
-----------------------
First, check in ``src/paname/signal_extraction/extractors.py`` whether an extractor already provides the signal needed by your attack. Many attacks share the same signal: for instance, Perplexity, Min-k% and Z-lib all rely on the log-probabilities of the actual tokens. If a suitable extractor exists, go directly to :ref:`adding-attack-wrapper` to check that the wrappers of the models you want to audit implement the protocol it requires.

1.1 Adding a signal extractor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Otherwise, add a new extractor in ``extractors.py``. A signal extractor is a subclass of :class:`~paname.signal_extraction.extractors.SignalExtractor` implementing :meth:`~paname.signal_extraction.extractors.SignalExtractor.extract`, which returns the signal for each sample of the ``batch``. The returned signal is one of the types in :data:`~paname.typing.SignalBatch` (e.g. :data:`~paname.typing.ScalarSignalBatch`, :data:`~paname.typing.ArraySignalBatch`, :data:`~paname.typing.TopKLogProbsSignalBatch`), whose first dimension is the batch.

The extractor does not depend on a concrete model class, but on a protocol describing the capability it needs (in the example below, ``LossModelWrapper``, see :ref:`adding-attack-protocol`).

.. code-block:: python
   :caption: Example: loss extractor

   class LossExtractor(SignalExtractor[BatchT, LossModelWrapper]):
       def extract(self, model_wrapper: LossModelWrapper[BatchT], batch: BatchT) -> ScalarSignalBatch:
           return model_wrapper.get_loss(batch)

.. _adding-attack-protocol:

1.2 Preparing the protocol
~~~~~~~~~~~~~~~~~~~~~~~~~~
The capability required by the extractor is described by a protocol (a subclass of ``typing.Protocol``) in ``src/paname/signal_extraction/model_wrappers/base.py``. If the capability already exists (loss, logits, labels...), reuse the existing protocol and go to :ref:`adding-attack-wrapper`.

A protocol only declares the methods a model wrapper must provide. Any wrapper implementing them can be used by the extractor, whatever the underlying model (scikit-learn, PyTorch, Hugging Face...), and the type checker reports a wrapper lacking the required method before the attack is run. Each protocol describes a single capability, so that a wrapper only implements what its model can actually provide.

.. code-block:: python
   :caption: Example: protocol for the loss capability

   class LossModelWrapper(Protocol[BatchT_contra]):
       """Protocol for loss model wrappers."""

       def get_loss(self, batch: BatchT_contra) -> ScalarSignalBatch:
           """Compute the loss for each sample in the batch, as a 1D array."""
           ...

.. _adding-attack-wrapper:

1.3 Implementing the protocol in model wrappers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The model wrappers of the models you want to audit must then implement the method declared by the protocol. Wrappers are grouped by backend in ``src/paname/signal_extraction/model_wrappers/`` (``scikit_learn.py``, ``huggingface_lm.py``...). Only the wrappers for which the capability makes sense need to implement it; if your model type has no wrapper yet, create one.

By convention, a wrapper explicitly inherits from the protocols it implements, parametrized by the batch type it accepts. The type checker then verifies the implementation as soon as the class is defined.

.. code-block:: python
   :caption: Example: scikit-learn regressor wrapper implementing the loss capability

   class ScikitRegressorWrapper(LossModelWrapper[ScikitBatch]):
       def __init__(self, model: SklearnRegressor):
           self.model = model

       def get_loss(self, batch: ScikitBatch) -> ScalarSignalBatch:
           """Compute the squared error for each sample in the batch, as a 1D array."""
           x, y = batch
           y_hat = self.model.predict(x)
           return (y - y_hat) ** 2

A wrapper can provide several capabilities by inheriting from several protocols, e.g. ``ScikitClassifierWrapper`` implements both ``LogitsModelWrapper`` and ``LossModelWrapper``.

.. _define-attack-class:

2. Defining the attack class
----------------------------
An attack class is a subclass of :class:`~paname.extraction_techniques.mia.base.SignalBasedAbstractMIA`, parametrized by the protocol its model wrapper must implement. Signal extraction and scoring are split into two methods, so that signals can be cached and scoring can be tested without any model:

* ``_acquire_signals`` extracts the signals over the MIA dataset;
* ``compute_mia_score_from_signals`` is a ``@staticmethod`` turning these signals into one score per sample (higher meaning more likely member).

``_acquire_signals`` must return a ``NamedTuple`` whose field names match the parameters of ``compute_mia_score_from_signals``, as ``LossSignals`` in the example below. Hyperparameters (e.g. ``k`` for Min-k%) are exposed through the ``_parameters`` property.

``fit_mia`` must also be implemented: attacks that need no calibration set ``requires_fitting = False`` and leave it empty, as in the example below.

.. code-block:: python
   :caption: Example: loss-based attack

   class LossSignals(NamedTuple):
       """Signals extracted by LossMIA._acquire_signals."""

       target_model_loss: ScalarSignal


   class LossMIA(SignalBasedAbstractMIA[LossModelWrapper, DataT]):
       """Membership Inference Attack (MIA) based on the loss of the target model."""

       requires_fitting: bool = False

       _loss_extractor = LossExtractor()

       def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> None: ...

       def _acquire_signals(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[DataT]) -> LossSignals:
           """Acquire the loss signals of the target model on the audited dataset."""
           loss = [self._loss_extractor.extract(self._model_wrapper, batch) for batch in dataloader_builder(mia_dataset)]
           return LossSignals(target_model_loss=np.concat(loss))

       @staticmethod
       def compute_mia_score_from_signals(target_model_loss: ScalarSignal) -> MIAScore:
           """Compute the MIA score from a precomputed loss signal."""
           return -target_model_loss

.. code-block:: python
   :caption: Example: using the attack

   mia = LossMIA(model_wrapper)
   scores = mia.compute_mia_score(mia_dataset, dataloader_builder)

   # What compute_mia_score does internally
   signals = mia._acquire_signals(mia_dataset, dataloader_builder)  # LossSignals(target_model_loss=...)
   scores = LossMIA.compute_mia_score_from_signals(**signals._asdict())

3. Registering the attack
-------------------------
To run the attack with ``paname run-mia``, add its name to ``MIAName`` and an entry to ``MIA_REGISTRY`` in ``src/paname/scripts/run_mia.py``, with the default arguments of its constructor (e.g. ``"Min-k-prob": (MinKProbMIA, {"k": 10})``).

4. Contributing your attack
---------------------------
To get your attack merged into PANAME, follow the guidelines in `CONTRIBUTING.md <https://code.peren.gouv.fr/peren/2025-paname/paname/-/blob/main/CONTRIBUTING.md>`_
(issue, branch, tests, code quality checks and merge request).

