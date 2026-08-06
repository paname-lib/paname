# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


from typing import Any, TypeAlias, TypeVar

import numpy as np
import numpy.typing as npt
import torch
from datasets import Dataset


BatchT = TypeVar("BatchT")
BatchT_co = TypeVar("BatchT_co", covariant=True)
BatchT_contra = TypeVar("BatchT_contra", contravariant=True)

TorchBatch: TypeAlias = tuple[torch.Tensor, torch.Tensor]
ScikitBatch: TypeAlias = tuple[np.ndarray, np.ndarray]
TorchBatchLabels: TypeAlias = np.ndarray
TextBatch = Dataset | dict[str, Any]

BatchMask: TypeAlias = np.ndarray | torch.Tensor

ONNXBatch: TypeAlias = dict[str, np.ndarray | torch.Tensor]

MIAScore: TypeAlias = np.ndarray
ReconstructionScore = np.ndarray

ModelWrapperT = TypeVar("ModelWrapperT")

LabelSignalBatch: TypeAlias = npt.NDArray[np.integer]
# shape: (batch,); one label (as int) per batch element
ScalarSignalBatch: TypeAlias = npt.NDArray[np.floating]
# shape: (batch,); one value per batch element
ArraySignalBatch: TypeAlias = npt.NDArray[np.floating]
# shape: (batch, *signal_shape); each element is a fixed-shape ndarray of arbitrary dimensionality
RaggedArraySignalBatch: TypeAlias = list[npt.NDArray[np.floating]]
# len: batch; element i shape: (*signal_shape_i,)
SignalBatch: TypeAlias = LabelSignalBatch | ScalarSignalBatch | ArraySignalBatch | RaggedArraySignalBatch
SignalBatchT = TypeVar("SignalBatchT", LabelSignalBatch, ScalarSignalBatch, ArraySignalBatch, RaggedArraySignalBatch)
