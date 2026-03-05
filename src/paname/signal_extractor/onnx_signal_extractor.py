# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import warnings
from pathlib import Path
from typing import Union

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx2pytorch import ConvertModel

from paname.signal_extractor.base import LogitsEstimator, LossEstimator, LossGradientEstimator
from paname.signal_extractor.torch_classifier_signal_extractor import TorchClassifierSignalExtractor


ONNXBatch = dict[str, Union[np.ndarray, torch.Tensor]]
ONNXBatchLoss = np.ndarray
ONNXBatchLogits = np.ndarray
ONNXBatchLossGradient = np.ndarray
ONNXModelLike = Union[str, Path, onnx.ModelProto, ort.InferenceSession]


class ONNXSignalExtractor(
    LossEstimator[ONNXBatch, ONNXBatchLoss],
    LogitsEstimator[ONNXBatch, ONNXBatchLogits],
    LossGradientEstimator[ONNXBatch, ONNXBatchLossGradient],
):
    """
    Standarized access to signal extractors for ONNX models.

    :param model : either onnxruntime.InferenceSession or path to ONNX model
    :param providers : used device for the ONNX session
    :param target key: targeted output on which criterion will be computed (default is output for ONNX models)
    :param criterion: loss function used to compute loss
    :param input_process_fn: an input processing function eg., normalization in inputs for classification,
     should take as input a dictionnary of numpy arrays and return a dictionary of numpy arrays
     (default is identity function)
    :param output_process_fn: an output processing function (eg., shifts in outputs for casual language
     generation tasks), suhould take as input the target y and the output y_hat and return the processed
     target and output (default is identity function)
    (default is identity function)
    :param model_task: a string that specifies the type of model
     (eg., "torch_classifier_model", "causal_language_model", "masking_language_model"),
     used to adapt the loss gradient computation to the model architecture (default is None)
    """

    def __init__(
        self,
        model: ONNXModelLike,
        providers: list[str] | None = None,
        target_key="output",
        criterion=torch.nn.CrossEntropyLoss(reduction="none"),
        input_process_fn=lambda dictionary: dictionary,
        output_process_fn=lambda y, y_hat: (y, y_hat),
        model_task: str = None,  # type: ignore
    ):
        self.model = model  # Conserve this in case we need to call get_loss_gradient_wrt_last_layer
        self.model_session = self._load_model(model, providers, load_session=True)  # type: ignore
        self.target_key = target_key
        self.criterion = criterion
        self.input_process_fn = input_process_fn
        self.output_process_fn = output_process_fn
        self.model_task = model_task

        if model_task is None:
            warnings.warn(
                "If you want to compute get_loss_gradient_wrt_last_layer from this model,"
                " you must specify 'model_task'. ",
                UserWarning,
            )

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
        """
        Standardized access to the loss gradient

        :param batch: input batch (Generic batch that depends on the model's expected input)
        :type batch: ONNXBatch (dict keys must correspond to the session's input/output names)
        :return: loss gradient for each individual item (features) in the input batch
        :rtype: ONNXBatchLossGradient
        """
        model_proto = self._load_model(self.model, load_session=False)
        torch_model = ConvertModel(model_proto)  # type: ignore

        if self.model_task == "torch_classifier_model":
            wrapped_model = TorchClassifierSignalExtractor(torch_model, self.criterion)

            input_names = [i.name for i in self.model_session.get_inputs()]  # type: ignore

            # process inputs
            if len(input_names) == 1:
                x = np.array([batch[k] for k in input_names], dtype=np.float32)
                x = torch.tensor(self.input_process_fn(x[0]))
            else:
                raise NotImplementedError(
                    "get_loss_gradient_wrt_last_layer is currently only implemented for ONNX models",
                    f"with a single input, but got {len(input_names)} inputs.",
                )
            # process targets
            y = torch.tensor(batch[self.target_key])
            return wrapped_model.get_loss_gradient_wrt_last_layer((x, y))
        elif self.model_task in ["causal_language_model", "masking_language_model"]:
            raise NotImplementedError(
                f"get_loss_gradient_wrt_last_layer is not implemented yet for {self.model_task}",
            )
        else:
            raise ValueError(
                "model_task should be either 'torch_classifier_model'",
                f"'causal_language_model', or 'masking_language_model', but got {self.model_task}",
            )

        raise NotImplementedError("ONNX models exported for inference might not support gradient computation")

    def get_logits(self, batch: ONNXBatch) -> ONNXBatchLogits:
        """
        Standardized access to the logits

        :param batch: input batch (Generic batch that depends on the model's expected input)
        :type batch: ONNXBatch, dict keys must correspond to the session's input/output names
         (dict can be obtained from the model using get_inputs and get_outputs methods)
        :return: logits of the model for each feature in the input batch
        :rtype: ONNXBatchLogits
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
        """
        Standardized access to the loss

        :param batch: input batch (Generic batch that depends on the model's expected input)
        :type batch: ONNXBatch (dict keys must correspond to the session's input/output names)
        :return: loss (self.criterion) for each individual item (features) in the input batch
        :rtype: ONNXBatchLoss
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
