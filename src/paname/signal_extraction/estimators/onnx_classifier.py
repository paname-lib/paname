# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Union

import numpy as np
import onnx
import onnxruntime as ort
import torch

from paname.signal_extraction.estimators.base import LogitsEstimator, LossEstimator, LossGradientEstimator


ONNXBatch = dict[str, Union[np.ndarray, torch.Tensor]]
ONNXBatchLoss = np.ndarray
ONNXBatchLogits = np.ndarray
ONNXBatchLossGradient = np.ndarray
ONNXModelLike = Union[str, Path, onnx.ModelProto, ort.InferenceSession]

DEFAULT_INPUT_PROCESS = lambda input_dict: input_dict
DEFAULT_OUTPUT_PROCESS = lambda y, y_hat: (torch.from_numpy(y), torch.from_numpy(y_hat))


class ONNXWrapper(
    LossEstimator[ONNXBatch, ONNXBatchLoss],
    LogitsEstimator[ONNXBatch, ONNXBatchLogits],
    LossGradientEstimator[ONNXBatch, ONNXBatchLossGradient],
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
        Loss function used to compute the loss.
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
        criterion: Callable = torch.nn.CrossEntropyLoss(reduction="none"),
        input_process_fn: Callable = DEFAULT_INPUT_PROCESS,
        output_process_fn: Callable = DEFAULT_OUTPUT_PROCESS,
    ):
        self.model_session = self._load_model(model, providers, load_session=True)  # type: ignore
        self.target_key = target_key
        self.criterion = criterion
        self.input_process_fn = input_process_fn
        self.output_process_fn = output_process_fn

        if input_process_fn == DEFAULT_INPUT_PROCESS or output_process_fn == DEFAULT_OUTPUT_PROCESS:
            warnings.warn("Using default processing functions. Please specify custom functions if needed.", UserWarning)

    def _load_model(self, model: ONNXModelLike, providers: list[str] | None = None, load_session: bool = True):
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
                return ort.InferenceSession(model.SerializeToString(), providers=providers)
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

    def get_loss_gradient_wrt_last_layer(self, batch: ONNXBatch) -> ONNXBatchLossGradient:
        """Compute the gradient of the loss w.r.t. the last layer.

        Parameters
        ----------

        batch : ONNXBatch
            Input batch. Dict keys must correspond to the session's input/output names.

        Returns
        -------

        loss_gradient : ONNXBatchLossGradient
            Loss gradient for each sample in the input batch.
        """

        raise NotImplementedError("ONNX models exported for inference might not support gradient computation")

    def get_logits(self, batch: ONNXBatch) -> ONNXBatchLogits:
        """Compute logits for each sample in the batch.

        Parameters
        ----------

        batch : ONNXBatch
            Input batch. Dict keys must correspond to the session's input/output names.

        Returns
        -------

        logits : ONNXBatchLogits
            Logits of the model for each sample in the input batch.
        """

        input_names = [i.name for i in self.model_session.get_inputs()]  # type: ignore
        output_names = [i.name for i in self.model_session.get_outputs()]  # type: ignore

        # process inputs
        x = self.input_process_fn({k: np.array(batch[k]) for k in input_names})

        # forward pass
        outputs = self.model_session.run(None, x)  # type: ignore
        outputs_dict = dict(zip(output_names, outputs))
        return np.array(outputs_dict[self.target_key])

    def get_loss(self, batch: ONNXBatch) -> ONNXBatchLoss:
        """Compute the loss for each sample in the batch.

        Parameters
        ----------

        batch : ONNXBatch
            Input batch. Dict keys must correspond to the session's input/output names.

        Returns
        -------

        loss : ONNXBatchLoss
            Loss for each sample in the input batch.
        """

        input_names = [i.name for i in self.model_session.get_inputs()]  # type: ignore
        output_names = [i.name for i in self.model_session.get_outputs()]  # type: ignore

        # process inputs
        x = self.input_process_fn({k: np.array(batch[k]) for k in input_names})

        # process targets
        y = batch[self.target_key]

        # forward pass
        outputs = self.model_session.run(None, x)  # type: ignore
        outputs_dict = dict(zip(output_names, outputs))
        y_hat = outputs_dict[self.target_key]  # Extract the relevant output for the loss computation

        y, y_hat = self.output_process_fn(y, y_hat)
        loss = self.criterion(y_hat, y)  # type: ignore

        return np.array(loss)
