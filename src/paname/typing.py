# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT


"""Shared type aliases for datasets, batches and signals.

This module centralizes the type aliases used across PANAME for model inputs
(``DataT``, ``TextData``, ...), batches (``TorchBatch``, ``SklearnBatch``, ...)
and extracted signals (``ScalarSignal``, ``ArraySignal``, ...), so that all
components agree on the data types flowing between them.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt
import torch
from datasets import Dataset


BatchT = TypeVar("BatchT")
BatchT_co = TypeVar("BatchT_co", covariant=True)
BatchT_contra = TypeVar("BatchT_contra", contravariant=True)
ImageBatchT = TypeVar("ImageBatchT", covariant=True)

DatasetLike: TypeAlias = Iterable[Mapping[str, Any]] | Mapping[str, Any]

TorchBatch: TypeAlias = tuple[torch.Tensor, torch.Tensor]
SklearnBatch: TypeAlias = tuple[np.ndarray, np.ndarray]
TorchBatchLabels: TypeAlias = np.ndarray
TextBatch: TypeAlias = Dataset | dict[str, Any]
ONNXBatch: TypeAlias = dict[str, np.ndarray | torch.Tensor]
BatchMask: TypeAlias = np.ndarray | torch.Tensor

DataT = TypeVar("DataT")
TorchData: TypeAlias = tuple[torch.Tensor, torch.Tensor]
SklearnData: TypeAlias = tuple[np.ndarray, np.ndarray]
TorchLabelData: TypeAlias = np.ndarray
TextData: TypeAlias = Dataset | dict[str, Any]
ONNXData: TypeAlias = dict[str, np.ndarray | torch.Tensor]
DataMask: TypeAlias = np.ndarray | torch.Tensor

MIAScore: TypeAlias = np.ndarray
ReconstructionScore = np.ndarray

if TYPE_CHECKING:
    from paname.signal_extraction.model_wrappers.base import EvaluableModelWrapper

# Any model wrapper is expected to expose an ``eval()`` lifecycle so extraction
# code can wrap signal calls in ``with wrapper.eval() as model:`` blocks.
ModelWrapperT = TypeVar("ModelWrapperT", bound="EvaluableModelWrapper")

LabelSignalBatch: TypeAlias = npt.NDArray[np.integer]
# shape: (batch,); one label (as int) per batch element
ScalarSignalBatch: TypeAlias = npt.NDArray[np.floating]
# shape: (batch,); one value per batch element
ArraySignalBatch: TypeAlias = npt.NDArray[np.floating]
# shape: (batch, *signal_shape); each element is a fixed-shape ndarray of arbitrary dimensionality
RaggedArraySignalBatch: TypeAlias = list[npt.NDArray[np.floating]]
# len: batch; element i shape: (*signal_shape_i,)
TopKLogProbsSequence: TypeAlias = tuple[npt.NDArray[np.integer], npt.NDArray[np.floating]]
# (token_ids, logprobs), each of shape (n_positions, top_k), sorted by descending logprob
TopKLogProbsSignalBatch: TypeAlias = list[TopKLogProbsSequence]
# len: batch; element i is the (token_ids, logprobs) pair of sequence i
SignalBatch: TypeAlias = (
    LabelSignalBatch | ScalarSignalBatch | ArraySignalBatch | RaggedArraySignalBatch | TopKLogProbsSignalBatch
)
SignalBatchT = TypeVar(
    "SignalBatchT",
    LabelSignalBatch,
    ScalarSignalBatch,
    ArraySignalBatch,
    RaggedArraySignalBatch,
    TopKLogProbsSignalBatch,
)

LabelSignal: TypeAlias = npt.NDArray[np.integer]
# shape: (,); one label (as int) per  element
ScalarSignal: TypeAlias = npt.NDArray[np.floating]
# shape: (,); one value per  element
ArraySignal: TypeAlias = npt.NDArray[np.floating]
# shape: (, *signal_shape); each element is a fixed-shape ndarray of arbitrary dimensionality
RaggedArraySignal: TypeAlias = list[npt.NDArray[np.floating]]
# len: ; element i shape: (*signal_shape_i,)
ModelSignal: TypeAlias = LabelSignal | ScalarSignal | ArraySignal | RaggedArraySignal
ModelSignalT = TypeVar("ModelSignalT", LabelSignal, ScalarSignal, ArraySignal, RaggedArraySignal)
OtherSignal: TypeAlias = np.ndarray | Sequence

DeviceT = TypeVar("DeviceT", bound=torch.device | str)
