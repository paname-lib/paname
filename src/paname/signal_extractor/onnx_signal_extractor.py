# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from pathlib import Path
from typing import Dict, Union

import numpy as np
import onnx
import onnxruntime as ort
import torch

from paname.signal_extractor.base import LogitsEstimator, LossEstimator


ONNXBatch = Dict[str, np.ndarray]
ONNXBatchLoss = np.ndarray
ONNXBatchLogits = np.ndarray
ONNXModelLike = Union[str, Path, onnx.ModelProto, ort.InferenceSession]


class ONNXSignalExtractor(LossEstimator[ONNXBatch, ONNXBatchLoss], LogitsEstimator[ONNXBatch, ONNXBatchLogits]):
    """
    Standarized access to signal extractors for ONNX models.

    :param model : either onnxruntime.InferenceSession or path to ONNX model
    :param providers : used device for the ONNX session
    :param target key: targeted output on which criterion will be computed (default is labels for classification tasks)
    :param criterion: loss function used to compute loss
    :param output_process_fn: an output processing funct eg., shifts in outputs for casual lang gen
    (default is identity funct)
    """

    def __init__(
        self,
        model: ONNXModelLike,
        providers: str = "auto",
        target_key="labels",
        criterion=torch.nn.CrossEntropyLoss(),
        output_process_fn=lambda y, y_hat: (y, y_hat),
        requires_grads=False,
    ):
        self.model = self._load_model(model, providers)
        self.target_key = target_key
        self.criterion = criterion
        self.output_process_fn = output_process_fn
        self.requires_grads = requires_grads

    def _load_model(self, model: ONNXModelLike, providers: str = "auto"):
        if isinstance(model, ort.InferenceSession):
            return model

        if providers == "auto":
            providers = ort.get_available_providers()

        if isinstance(model, (str, Path)):
            model_path = Path(model)

            if not model_path.exists():
                raise FileNotFoundError(f"ONNX model was not found in the following location: {model_path}")

            return ort.InferenceSession(str(model_path), providers=providers)

        if isinstance(model, onnx.ModelProto):
            return ort.InferenceSession(model.SerializeToString(), providers=providers)

        else:
            raise TypeError(
                "modle must be an onnxruntime.InferenceSession, an onnx.ModelProto, or a path to an ONNX file"
            )

    def get_logits(self, batch: ONNXBatch) -> ONNXBatchLogits:
        """
        Standardized access to the logits

        :param batch: input batch (Generic batch that depend on the model's expected input)
        :type batch: ONNXBatchLoss
        :return: logits of the model for each feature in the input batch
        :rtype: ONNXBatchLogits
        """

        input_names = [i.name for i in self.model.get_inputs()]
        output_names = [i.name for i in self.model.get_outputs()]

        x = {k: np.array(batch[k]) for k in input_names}

        # forward pass
        outputs = self.model.run(None, x)
        outputs_dict = dict(zip(output_names, outputs))
        return np.array(outputs_dict[self.target_key])

    def get_loss(self, batch: ONNXBatch) -> ONNXBatchLoss:
        """
        Standardized access to the loss

        :param batch: input batch (Generic batch that depend on the model's expected input)
        :type batch: ONNXBatch (dict keys must correspond to the session's input/output names)
        :param target_key: targeted output on which criterion will be computed
        :return: loss (self.criterion) for each individual item (features) in the input batch
        :rtype: ONNXBatchLoss
        """

        input_names = [i.name for i in self.model.get_inputs()]
        output_names = [i.name for i in self.model.get_outputs()]

        x = {k: np.array(batch[k]) for k in input_names}
        y = {k: np.array(batch[k]) for k in output_names}
        y = y[self.target_key]

        # forward pass
        outputs = self.model.run(None, x)
        outputs_dict = dict(zip(output_names, outputs))
        y_hat = outputs_dict[self.target_key]

        y, y_hat = self.output_process_fn(y, y_hat)
        loss = self.criterion(y_hat, y)

        return np.array(loss)


# TODO ONNX models exported for inference might not support gradient computation ?
