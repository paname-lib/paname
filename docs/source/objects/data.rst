..
   SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
..
   SPDX-License-Identifier: MIT

Dataset & Dataloader
====================

PANAME separates the dataset containing audit samples from the dataloader
builder that turns those samples into batches for a model wrapper. Both are
passed to an extraction technique; see the example in
:doc:`extraction_techniques`.

PanameDataset
-------------

``PanameDataset`` wraps a Hugging Face or PyTorch dataset. For membership
inference, it exposes one binary ``membership`` label per sample: ``True`` for
members of the target model's training set and ``False`` for non-members.
The labels must reflect the target model's actual training data; a dataset's
own train/test split does not establish membership by itself.

The wrapper logs a warning if labels are missing or invalid at construction.
Accessing ``membership`` validates them and raises ``InvalidMembershipError``
if they are invalid. The wrapped dataset must also provide the inputs expected
by the model wrapper, such as text or supervised ``(x, y)`` samples.

.. autoapiclass:: paname.io.dataset.PanameDataset
   :no-members:
   :no-index:

Calibration and audit splits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Some attacks need a calibration dataset as well as an audit dataset. The
following helper splits each membership group in order, without shuffling,
into separate calibration and audit sets. It requires a Hugging Face-backed
``PanameDataset``.

.. autoapifunction:: paname.io.dataset.split_calibration_and_audit
   :no-index:

Dataloader builders
-------------------

A ``DataloaderBuilder`` is a callable that takes a ``PanameDataset`` and
returns an iterable of batches. Each batch must have the format expected by
the model wrapper. For membership inference, the loader must preserve the
dataset order and include every sample exactly once, so scores remain aligned
with membership labels. The supplied builders use ``shuffle=False`` and
``drop_last=False``.

.. note::

   The supplied builders use PANAME's :class:`~paname.io.dataset.DataLoader`,
   a PyTorch dataloader that displays a ``tqdm`` progress bar during iteration.

.. autoapiclass:: paname.io.dataset.DataloaderBuilder
   :no-members:
   :no-index:

The following helper checks for a random sampler and dropped batches on a
PyTorch dataloader. It cannot verify custom dataset, transform, or collation
behaviour, and rejects non-PyTorch dataloaders.

.. autoapifunction:: paname.io.dataset.raise_if_non_deterministic_dataloader
   :no-index:

Backend helpers
---------------

These helpers create membership-labelled datasets, dataloader builders, or
both. Their train inputs must contain actual target-model members and their
test inputs must contain actual non-members.

Hugging Face
~~~~~~~~~~~~

.. autoapifunction:: paname.io.huggingface.make_mia_dataset_huggingface
   :no-index:

.. autoapifunction:: paname.io.huggingface.make_dataloader_builder_huggingface
   :no-index:

.. autoapifunction:: paname.io.huggingface.make_mia_inputs_huggingface
   :no-index:

scikit-learn
~~~~~~~~~~~~

.. autoapifunction:: paname.io.sklearn.make_mia_dataset_sklearn
   :no-index:

.. autoapifunction:: paname.io.sklearn.make_dataloader_builder_sklearn
   :no-index:

.. autoapifunction:: paname.io.sklearn.make_mia_inputs_sklearn
   :no-index:

PyTorch
~~~~~~~

The PyTorch helpers accept supervised ``(x, y)`` datasets. Hugging Face
datasets can also be adapted to this format by specifying their input and
target columns.

.. autoapifunction:: paname.io.torch.make_mia_dataset_torch
   :no-index:

.. autoapifunction:: paname.io.torch.make_dataloader_builder_torch
   :no-index:

.. autoapifunction:: paname.io.torch.make_mia_inputs_torch
   :no-index:

.. autoapiclass:: paname.io.torch.HuggingFaceTorchDataset
   :no-members:
   :no-index:
