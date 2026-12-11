# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Model wrapper for ONNX classification models.

This module provides :class:`ONNXWrapper`, which runs an ONNX model through
onnxruntime and adapts it to the PANAME model-wrapper protocols (loss and
logits) for ``ONNXBatch`` inputs.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypeAlias, overload

import numpy as np
import torch


try:
    import onnx  # pyright: ignore[reportMissingImports]
    import onnxruntime as ort  # pyright: ignore[reportMissingImports]
except ImportError as e:
    raise ImportError(
        "`onnx` or `onnxruntime` is not available, install project with right extras including "
        "`--extra onnx-cpu` or `--extra onnx-gpu`"
    ) from e

from paname.signal_extraction.model_wrappers.base import (
    LogitsModelWrapper,
    LossModelWrapper,
    ModelWrapperBase,
)
from paname.typing import ArraySignalBatch, ONNXBatch, ScalarSignalBatch


logger = logging.getLogger(__name__)


ONNXModelLike: TypeAlias = "str | Path | onnx.ModelProto | ort.InferenceSession"


def _default_input_process(input_dict):
    return input_dict


def _default_output_process(y, y_hat):
    return (torch.from_numpy(y), torch.from_numpy(y_hat))


DEFAULT_INPUT_PROCESS = _default_input_process
DEFAULT_OUTPUT_PROCESS = _default_output_process


class ONNXWrapper(
    ModelWrapperBase,
    LossModelWrapper[ONNXBatch],
    LogitsModelWrapper[ONNXBatch],
):
    """Standardized access to signal extractors for ONNX models.

    Parameters
    ----------

    model : ONNXModelLike
        Either an onnxruntime.InferenceSession or a path to an ONNX model.
    providers : list of str or None, optional
        Execution providers for the ONNX session (e.g., "CUDAExecutionProvider").
    target_key : str, default="output"
        Targeted output on which criterion will be computed.
    criterion : Callable
        Loss function used to compute the loss. Necessary if not a classifier model
    input_process_fn : Callable
        Input processing function (e.g., normalization). Should take a dictionary
        of numpy arrays and return a dictionary of numpy arrays.
    output_process_fn : Callable
        Output processing function (e.g., shifts in outputs for causal language
        generation tasks). Should take the target y and the output y_hat and return
        the processed target and output.
    """

    def __init__(
        self,
        model: ONNXModelLike,
        providers: list[str] | None = None,
        target_key: str = "output",
        criterion: Callable | None = None,
        input_process_fn: Callable = DEFAULT_INPUT_PROCESS,
        output_process_fn: Callable = DEFAULT_OUTPUT_PROCESS,
    ):
        if criterion is None:
            logger.warning(
                "Using default cross-entropy (`torch.nn.CrossEntropyLoss`) not suitable it not classification model"
            )
            criterion = torch.nn.CrossEntropyLoss(reduction="none")
        self.model_session = self._load_model(model, providers, load_session=True)  # type: ignore
        self.target_key = target_key
        self.criterion = criterion
        self.input_process_fn = input_process_fn
        self.output_process_fn = output_process_fn
        # Cache input names at initialization to avoid pybind11 overhead during inference
        self._input_names = [i.name for i in self.model_session.get_inputs()]

        if input_process_fn == DEFAULT_INPUT_PROCESS or output_process_fn == DEFAULT_OUTPUT_PROCESS:
            logger.warning("Using default processing functions. Please specify custom functions if needed.")

        # NOTE: no self.model

    # Helper method to safely and efficiently handle memory conversions
    def _to_numpy(self, val: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(val, torch.Tensor):
            return val.detach().cpu().numpy()
        return np.asarray(val)  # Zero-copy if already a NumPy array

    @overload
    def _load_model(
        self, model: ONNXModelLike, providers: list[str] | None = None, load_session: Literal[True] = True
    ) -> ort.InferenceSession: ...

    @overload
    def _load_model(
        self, model: ONNXModelLike, providers: list[str] | None, load_session: Literal[False]
    ) -> onnx.ModelProto: ...

    def _load_model(
        self, model: ONNXModelLike, providers: list[str] | None = None, load_session: bool = True
    ) -> ort.InferenceSession | onnx.ModelProto:
        if providers is None:
            providers = ort.get_available_providers()

        if isinstance(model, ort.InferenceSession):
            if load_session:
                return model
            else:
                raise TypeError(
                    "Expected an onnx.ModelProto, or a path to an ONNX file when load_session is set to False,",
                    " but got an onnxruntime.InferenceSession",
                )

        elif isinstance(model, onnx.ModelProto):
            if load_session:
                return ort.InferenceSession(model.SerializeToString(), providers=providers)  # type: ignore
            else:
                return model

        elif isinstance(model, (str, Path)):
            model_path = Path(model)
            if not model_path.exists():
                raise FileNotFoundError(f"ONNX model was not found in the following location: {model_path}")

            if load_session:
                return ort.InferenceSession(str(model_path), providers=providers)
            else:
                return onnx.load(str(model_path))

        else:
            raise TypeError("Expected an onnxruntime.InferenceSession, an onnx.ModelProto, or a path to an ONNX file")

    def get_logits(self, batch: ONNXBatch) -> ArraySignalBatch:
        """Compute logits for each sample in the batch.

        Parameters
        ----------

        batch : ONNXBatch
            Input batch. Dict keys must correspond to the session's input/output names.

        Returns
        -------

        logits : ArraySignalBatch
            Logits of the model for each sample in the input batch.
        """

        # Zero-copy conversion where possible
        x = self.input_process_fn({k: self._to_numpy(batch[k]) for k in self._input_names})

        # Ask ONNX Runtime to ONLY compute the target_key.
        # This completely skips computing hidden_states/attentions/etc. and saves massive memory.
        [y_hat] = self.model_session.run([self.target_key], x)

        return np.asarray(y_hat)

    def get_loss(self, batch: ONNXBatch) -> ScalarSignalBatch:
        """Compute the loss for each sample in the batch.

        Parameters
        ----------

        batch : ONNXBatch
            Input batch. Dict keys must correspond to the session's input/output names.

        Returns
        -------

        loss : ScalarSignalBatch
            Loss for each sample in the input batch.
        """

        # Zero-copy conversion where possible
        x = self.input_process_fn({k: self._to_numpy(batch[k]) for k in self._input_names})

        y = batch[self.target_key]

        # Only compute the target_key.
        [y_hat] = self.model_session.run([self.target_key], x)

        y, y_hat = self.output_process_fn(y, y_hat)
        loss = self.criterion(y_hat, y)

        # Ensure loss is safely converted to numpy if the criterion returned a tensor
        return self._to_numpy(loss)
