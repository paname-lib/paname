..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

Adding a new extraction technique
=================================

This guide describes how to implement a new metric-based Membership Inference Attack (MIA) in PANAME, i.e. an extraction technique deriving from :class:`~paname.extraction_techniques.mia.base.SignalBasedAbstractMIA`.

What are the ingredients of an MIA?
-----------------------------------
A metric-based MIA computes a score ``score(x)`` for each input sample ``x``: the higher the score, the more likely ``x`` belongs to the training set.

Scores are computed from *signals*, i.e. quantities obtained from the model on each sample (loss values, logits, gradients...). Implementing an extraction technique therefore involves three objects:

* a **model wrapper**, which exposes a capability of the audited model (e.g. computing a per-sample loss);
* a **signal extractor**, which uses this capability to compute a signal on a batch;
* the **technique class**, which turns the signals into membership scores.

A more extensive presentation of MIAs is given in :doc:`theory`.

1. Providing the signal
-----------------------
First, check in ``src/paname/signal_extraction/extractors.py`` whether an extractor already provides the signal needed by your extraction technique. Many techniques share the same signal: for instance, Perplexity, Min-k% and Z-lib all rely on the log-probabilities of the actual tokens. If a suitable extractor exists, go directly to :ref:`adding-technique-wrapper` to check that the wrappers of the models you want to audit implement the protocol it requires.

1.1 Adding a signal extractor
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Otherwise, add a new extractor in ``extractors.py``. A signal extractor is a subclass of :class:`~paname.signal_extraction.extractors.SignalExtractor` implementing :meth:`~paname.signal_extraction.extractors.SignalExtractor.extract`, which returns the signal for each sample of the ``batch``. The returned signal is one of the types in :data:`~paname.typing.SignalBatch` (e.g. :data:`~paname.typing.ScalarSignalBatch`, :data:`~paname.typing.ArraySignalBatch`, :data:`~paname.typing.TopKLogProbsSignalBatch`), whose first dimension is the batch.

The extractor does not depend on a concrete model class, but on a protocol describing the capability it needs (in the example below, ``LossModelWrapper``, see :ref:`adding-technique-protocol`).

.. code-block:: python
   :caption: Example: loss extractor

   class LossExtractor(SignalExtractor[BatchT, LossModelWrapper]):
       def extract(self, model_wrapper: LossModelWrapper[BatchT], batch: BatchT) -> ScalarSignalBatch:
           return model_wrapper.get_loss(batch)

.. _adding-technique-protocol:

1.2 Preparing the protocol
~~~~~~~~~~~~~~~~~~~~~~~~~~
The capability required by the extractor is described by a protocol (a subclass of ``typing.Protocol``) in ``src/paname/signal_extraction/model_wrappers/base.py``. If the capability already exists (loss, logits, labels...), reuse the existing protocol and go to :ref:`adding-technique-wrapper`.

A protocol only declares the methods a model wrapper must provide. Any wrapper implementing them can be used by the extractor, whatever the underlying model (scikit-learn, PyTorch, Hugging Face...), and the type checker reports a wrapper lacking the required method before the extraction technique is run. Each protocol describes a single capability, so that a wrapper only implements what its model can actually provide. Every capability protocol also subclasses the :class:`~paname.signal_extraction.model_wrappers.base.EvaluableModelWrapper` protocol, which is described in :ref:`adding-technique-eval-lifecycle`.

.. code-block:: python
   :caption: Example: protocol for the loss capability

   class LossModelWrapper(EvaluableModelWrapper, Protocol[BatchT_contra]):
       """Protocol for loss model wrappers."""

       def get_loss(self, batch: BatchT_contra) -> ScalarSignalBatch:
           """Compute the loss for each sample in the batch, as a 1D array."""
           ...

.. _adding-technique-wrapper:

1.3 Implementing the protocol in model wrappers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
The model wrappers of the models you want to audit must then implement the method declared by the protocol. Wrappers are grouped by backend in ``src/paname/signal_extraction/model_wrappers/`` (``sklearn.py``, ``huggingface_lm.py``...). Only the wrappers for which the capability makes sense need to implement it; if your model type has no wrapper yet, create one.

By convention, a wrapper inherits from :class:`~paname.signal_extraction.model_wrappers.base.ModelWrapperBase` *and* from the capability protocols it implements, parametrized by the batch type it accepts. The type checker then verifies the implementation as soon as the class is defined.

.. code-block:: python
   :caption: Example: scikit-learn regressor wrapper implementing the loss capability

   class SklearnRegressorWrapper(ModelWrapperBase, LossModelWrapper[SklearnBatch]):
       def __init__(self, model: SklearnRegressor):
           self.model = model

       def get_loss(self, batch: SklearnBatch) -> ScalarSignalBatch:
           """Compute the squared error for each sample in the batch, as a 1D array."""
           x, y = batch
           y_hat = self.model.predict(x)
           return (y - y_hat) ** 2

A wrapper can provide several capabilities by inheriting from several protocols, e.g. ``SklearnClassifierWrapper`` implements both ``LogitsModelWrapper`` and ``LossModelWrapper``.

.. _adding-technique-eval-lifecycle:

1.4 The ``eval()`` lifecycle
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Model wrappers can declare an eval-time lifecycle through :class:`~paname.signal_extraction.model_wrappers.base.ModelWrapperBase`, the base class concrete wrappers inherit from. It exposes a context-manager, ``eval()``, declared by the :class:`~paname.signal_extraction.model_wrappers.base.EvaluableModelWrapper` protocol:

.. code-block:: python

   class EvaluableModelWrapper(Protocol):
       @contextmanager
       def eval(self) -> Iterator[Self]: ...

Entering the block runs :meth:`~paname.signal_extraction.model_wrappers.base.ModelWrapperBase.pre_evaluation` and leaving it runs :meth:`~paname.signal_extraction.model_wrappers.base.ModelWrapperBase.post_evaluation`. Think of these two hooks as a place to do the *before* and *after* bookkeeping around model evaluation — the hook runs whenever extraction code wraps its model queries in ``with ... eval() as model:``. This is useful for a range of MLOps needs, of which PANAME's lazy loading is just one example:

* load and release a model from disk around inference;
* switch a backend (or a GPU device) in and out of evaluation mode;
* open and close a remote connection or authenticate before and after a session.

``eval()`` **yields the wrapper itself** (typed as ``Self``), so extraction code keeps full static knowledge of the wrapped model's capabilities inside the ``with`` block. Every capability protocol and :class:`~paname.signal_extraction.model_wrappers.base.ModelWrapperBase` implement it; ``ModelWrapperBase`` defaults ``pre_evaluation`` to returning ``self`` and ``post_evaluation`` to a no-op, so a plain wrapper such as the example above needs nothing extra to support ``eval()``.

Lazy loading: ``LazyLoadModelWrapper``
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
The lazy loader is one concrete use of these hooks. When the wrapped model must be loaded on demand (e.g. a model read from disk), PANAME ships :class:`~paname.signal_extraction.model_wrappers.base.LazyLoadModelWrapper`. It overrides ``pre_evaluation``/``post_evaluation`` to defer materializing the model, and takes a zero-argument ``model_loader`` that produces the raw model plus a ``model_wrapper`` callable that turns it into a concrete wrapper:

.. code-block:: python
   :caption: Example: lazily loading a shadow model inside its ``eval()`` block

   lazy = LazyLoadModelWrapper(
       model_loader=lambda: pickle.load(open("model.pkl", "rb")),
       model_wrapper=SklearnRegressorWrapper,
   )

   with lazy.eval() as model:
       signals = extractor.extract(model, batch)

The raw model is loaded and wrapped the **first** time it is needed inside an ``eval()`` block, and released once the reference count returns to zero (i.e. after the last nested ``eval()`` block exits). Repeated blocks each reload from source. :class:`~paname.extraction_techniques.mia.shadow_model_pool.local_model.LocalModelShadowModelPool` uses a :class:`LazyLoadModelWrapper` per shadow model so shadow models are loaded through the same ``eval()`` lifecycle as the target model.

The ``eval()`` route is not forced
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Not every caller runs a wrapper through ``eval()`` first. An extraction technique, a test, or user code may call a wrapper's capability methods (e.g. ``get_loss``) directly on the wrapper *without* entering an eval block. PANAME projects use ``eval()`` consistently, but you should not assume the caller does.

As a wrapper author, decide which codepaths your wrapper supports outside an ``eval()`` block, and fail loudly for the rest. For example, a `LazyLoadModelWrapper` ``model_wrapper`` has no underlying model until ``pre_evaluation`` loads it, so its capability methods should raise a clear ``RuntimeError`` (not ``AttributeError``) if called without a preceding ``eval()`` block. Callers that do support direct use (such as the in-memory ``ModelWrapperBase`` default) simply work either way — the hooks only run when a caller opts into ``eval()``.

.. _define-technique-class:

2. Defining the extraction technique class
------------------------------------------
An extraction technique class is a subclass of :class:`~paname.extraction_techniques.mia.base.SignalBasedAbstractMIA`, parametrized by the protocol its model wrapper must implement. Signal extraction and scoring are split into two methods, so that signals can be cached and scoring can be tested without any model:

* ``_acquire_signals`` extracts the signals over the MIA dataset;
* ``compute_mia_score_from_signals`` is a ``@staticmethod`` turning these signals into one score per sample (higher meaning more likely member).

``_acquire_signals`` must return a ``NamedTuple`` whose field names match the parameters of ``compute_mia_score_from_signals``, as ``LossSignals`` in the example below. Hyperparameters (e.g. ``k`` for Min-k%) are exposed through the ``_parameters`` property.

``fit_mia`` must also be implemented: extraction techniques that need no calibration set ``requires_fitting = False`` and leave it empty, as in the example below.

.. code-block:: python
   :caption: Example: loss-based extraction technique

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
   :caption: Example: using the technique

   mia = LossMIA(model_wrapper)
   scores = mia.compute_mia_score(mia_dataset, dataloader_builder)

   # What compute_mia_score does internally
   signals = mia._acquire_signals(mia_dataset, dataloader_builder)  # LossSignals(target_model_loss=...)
   scores = LossMIA.compute_mia_score_from_signals(**signals._asdict())

3. Registering the extraction technique
---------------------------------------
To run the extraction technique with ``paname mia run``, add its name to ``MIAName`` and an entry to ``MIA_REGISTRY`` in ``src/paname/cli/mia.py``, with the default arguments of its constructor (e.g. ``"Min-k-prob": (MinKProbMIA, {"k": 10})``).

4. Contributing your extraction technique
-----------------------------------------
To get your extraction technique merged into PANAME, follow the guidelines in `CONTRIBUTING.md`
(issue, branch, tests, code quality checks and merge request).

