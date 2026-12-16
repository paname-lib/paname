# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Training data reconstruction for classifiers and regressors trained with gradient descent."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable

import datasets
import numpy as np
from sklearn.utils import check_random_state

from paname.extraction_techniques.reconstruction.base import AbstractReconstruction
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.extractors import (
    AllParametersGradientExtractor,
    AllParametersGradientReconstructionErrorExtractor,
    InputShapeExtractor,
    ParameterExtractor,
    TrueLabelExtractor,
)
from paname.signal_extraction.model_wrappers.base import InformedAdversaryModelWrapper
from paname.typing import ArraySignalBatch, ReconstructionScore


class AbstractRegularizer(ABC):
    """
    Base class for regularizers.
    A regularizer must implement two methods: the __call__ dunder method takes as
    input a batch of candidate samples and returns the regularization term for each sample;
    the gradient method takes the same input and returns the gradient of the regularization
    term w.r.t. each sample.
    """

    @abstractmethod
    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        """
        Returns the regularization term for each input sample.

        Parameters
        ----------
        inputs : np.ndarray, shape=(n_samples, dim_1, dim_2, ...)
            Input samples.

        Returns
        -------
        regularization : np.ndarray, shape=(n_samples,)
            Regularization term for each input sample.
        """
        ...

    @abstractmethod
    def gradient(self, inputs: np.ndarray) -> np.ndarray:
        """
        Returns the gradient of the regularization term w.r.t. the input samples.

        Parameters
        ----------
        inputs : np.ndarray, shape=(n_samples, dim_1, dim_2, ...)
            Input samples.

        Returns
        -------
        gradients : np.ndarray, shape=(n_samples, dim_1, dim_2, ...)
            Gradient of the regularization term w.r.t. the input samples.
        """
        ...


class CombinedRegularizer(AbstractRegularizer):
    """
    Combines several regularizers into one by summing their outputs and gradients.

    Parameters
    ----------
    regularizers : Iterable[AbstractRegularizer]
        Regularizers to combine.
    """

    def __init__(self, regularizers: Iterable[AbstractRegularizer]):
        self.regularizers = regularizers

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        return sum((reg(inputs) for reg in self.regularizers), start=np.zeros(inputs.shape[0]))

    def gradient(self, inputs: np.ndarray) -> np.ndarray:
        """Return the sum of the individual regularizers' gradients.

        The gradient of a combined regularizer is the element-wise sum of the
        gradients of its components, evaluated at the same input.
        """
        return sum((reg.gradient(inputs) for reg in self.regularizers), start=np.zeros_like(inputs))


class MinMaxRegularizer(AbstractRegularizer):
    r"""
    Penalizes values that fall outside a predefined range.
    The regularization term for a sample :math:`x=(x_1,\ldots,x_m)` is
    :math:`\sum_{i=1}^{m}w\max\{max(0,v_1-x_i),max(0,x_i-v_2)\}`, where :math:`w` is the
    strength of the regularization and :math:`v_1` (resp. :math:`v_2`) is the minimum (resp.
    maximum) desired value.

    Parameters
    ----------
    min_value : float
        Minimum value.
    max_value : float
        Maximum value.
    weight : float, default=1
        Weight of the regularization term.
    """

    def __init__(self, min_value: float, max_value: float, weight: float = 1):
        self.min_value = min_value
        self.max_value = max_value
        self.weight = weight

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        return self.weight * np.fmax(
            np.fmax(self.min_value - inputs, np.zeros_like(inputs)),
            np.fmax(inputs - self.max_value, np.zeros_like(inputs)),
        ).sum(1)

    def gradient(self, inputs: np.ndarray) -> np.ndarray:
        """Return the gradient of the min-max penalty.

        Each entry equals ``+weight`` when the value exceeds ``max_value``,
        ``-weight`` when it is below ``min_value``, and ``0`` otherwise (i.e.
        when it lies inside the allowed range).
        """
        return self.weight * ((inputs > self.max_value).astype(int) - (inputs < self.min_value).astype(int))


class TotalVariationRegularizer(AbstractRegularizer):
    """
    Penalizes the squared differences between adjacent features of each sample, arranged as a fixed two-dimensional
    grid.
    This class only handles flattened inputs, i.e., batches of shape (n_samples, n_features).
    The features are assumed to be ordered C-style: X[i * width + j] corresponds to row i and column j.

    Parameters
    ----------
    size : tuple[int, int]
        Dimensions (width, height) of the grid.
    weight : float, default=1e-3
        Strength of the regularization.
    """

    def __init__(self, size, weight=1e-3):
        self.size = size
        self.weight = weight

        width, height = size
        length = width * height
        # Build the graph Laplacian corresponding to the 2D grid
        self.laplacian = np.zeros((length, length))
        for i in range(length):
            if i % width != 0:
                # Not the first cell in a row
                self.laplacian[i, i - 1] = -1
            if i % width != width - 1:
                # Not the last cell in a row
                self.laplacian[i, i + 1] = -1
            if i // width != 0:
                # Not the first cell in a column
                self.laplacian[i, i - width] = -1
            if i // width != height - 1:
                # Not the last cell in a column
                self.laplacian[i, i + width] = -1
        deg = -self.laplacian.sum(1)
        self.laplacian[np.arange(length), np.arange(length)] = deg

    def __call__(self, inputs: np.ndarray) -> np.ndarray:
        self._check_inputs(inputs)
        return self.weight * (inputs * (inputs @ self.laplacian)).sum(1)

    def _check_inputs(self, inputs: np.ndarray):
        if len(inputs.shape) > 2:
            raise ValueError(
                "The inputs to a TotalVariationRegularizer must be flattened; "
                f"got inputs of shape {inputs.shape[1:]} instead."
            )

    def gradient(self, inputs: np.ndarray) -> np.ndarray:
        """Return the gradient of the total-variation penalty.

        The input must be a batch of flattened grids of shape
        ``(n_samples, width * height)``; the result has the same shape as the
        input.
        """
        self._check_inputs(inputs)
        return 2 * self.weight * inputs @ self.laplacian


class AdamOptimizer:
    """
    Simple NumPy implementation of the Adam algorithm.

    Parameters
    ----------
    targets : np.array
        Target arrays to optimize, where the first axis indexes the targets and the
        remaining axes hold each target's values (e.g. (n_targets, n_features) for
        flat vectors).
    lr : float, default=1e-3
        Learning rate.
    beta_1 : float, default=.9
        Coefficient used in the running average of the gradient.
    beta_2 : float, default=.999
        Coefficient used in the running average of the squared gradient.
    eps : float, default=1e-8
        Term added to the denominator for numerical stability.

    References
    ----------
    D. Kingma, J. Ba, "Adam: A method for stochastic optimization", ICLR 2015

    """

    def __init__(
        self, targets: np.ndarray, lr: float = 1e-3, beta_1: float = 0.9, beta_2: float = 0.999, eps: float = 1e-8
    ):
        self.lr = lr
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.eps = eps

        self.first_moment = np.zeros_like(targets)
        self.second_moment = np.zeros_like(targets)
        self.n_steps = np.zeros(len(targets))

    def step(self, gradient: np.ndarray, index: Iterable[int] | None = None) -> np.ndarray:
        """
        Applies first- and second-moment corrections to the input gradients, then returns the corrected gradients.

        Parameters
        ----------
        gradient : np.ndarray
            Input gradients.
        index : Iterable[int], default=None
            Indices of the targets corresponding to the input gradients.
            If None, it is assumed that gradients are provided for all targets.

        Returns
        -------
        corrected_gradient : np.ndarray
            Input gradients corrected using Adam.
        """
        index = np.arange(len(self.n_steps)) if index is None else np.array(list(index))
        self.n_steps[index] += 1
        self.first_moment[index] = self.beta_1 * self.first_moment[index] + (1 - self.beta_1) * gradient
        self.second_moment[index] = self.beta_2 * self.second_moment[index] + (1 - self.beta_2) * gradient**2
        first_moment = self.first_moment[index] / (1 - self.beta_1 ** self.n_steps[index, np.newaxis])
        second_moment = self.second_moment[index] / (1 - self.beta_2 ** self.n_steps[index, np.newaxis])
        return self.lr * first_moment / (np.sqrt(second_moment) + self.eps)


class InformedAdversaryReconstruction(AbstractReconstruction):
    r"""
    Targeted reconstruction for classifiers and regressors.

    This method relies on the "informed adversary" threat model introduced by Balle
    et al., where the adversary knows all but one training samples and tries to
    infer the missing sample.
    However, it is different from Balle et al.'s method; instead of training a neural
    network to predict the missing sample from the model parameters, it uses an
    optimization-based strategy similar to Buzaglo et al.'s.

    **Overview**

    Following Buzaglo et al., it is assumed that the target model has been
    trained until near convergence, so that the total gradient of the loss (plus
    regularization terms) w.r.t. its parameters is near zero.
    Therefore, the gradient for the missing sample can be estimated from the gradients
    for all the other (known) samples.
    A gradient inversion attack is then performed against this estimate.

    .. note::
        **References:**

        Balle, B., Cherubin, G., & Hayes, J. (2022).
        *Reconstructing training data with informed adversaries*.
        `IEEE S&P <https://arxiv.org/abs/2201.04845>`_

        Buzaglo, G., Haim, N., Yehudai, G., Vardi, G., Oz, Y., Nikankin, Y.,
        & Irani, M. (2023).
        *Deconstructing data reconstruction: multiclass, weight decay and general losses*.
        `NeurIPS <https://arxiv.org/abs/2307.01827>`_

    **Mathematical Principle**

    1. **Gradient estimation**:
       given the model parameters :math:`w`, training examples :math:`(x_1,y_1),\ldots,(x_n,y_n)`, and training
       objective :math:`J(w;x,y)`, assuming that the model was trained to (or near) convergence implies

       .. math::
          \sum_{i=1}^{n}\nabla_{w}J(w;x_i,y_i) \approx 0

       Thus the gradient for the :math:`n`-th sample can be estimated as

       .. math::
          \nabla_{w}J(w;x_n,y_n) \approx -\sum_{i=1}^{n-1}\nabla_{w}J(w;x_i,y_i)

    2. **Gradient inversion**: given the estimated gradient :math:`\nabla_{w}J(w;x_n,y_n)`
       for the :math:`n`-th sample and its label :math:`y_n`, the input sample :math:`x_n`
       can be estimated as

       .. math::
          \hat{x}_n = \text{argmin}_{x}d(\nabla_{w}J(w;x,y_n),\nabla_{w}J(w;x_n,y_n))

       where :math:`d` is some distance function.

    **Threat Model**

    +-----------------------+--------------------------------------------------------+
    | Attribute             | Description                                            |
    +=======================+========================================================+
    | **Knowledge**         | White-box (Model parameters)                           |
    +-----------------------+--------------------------------------------------------+
    | **Signal**            | Loss gradient w.r.t. all model parameters              |
    +-----------------------+--------------------------------------------------------+
    | **Computation**       | Medium (Many gradient computations for a few samples)  |
    +-----------------------+--------------------------------------------------------+
    | **Data Requirements** | All but one training samples                           |
    +-----------------------+--------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : InformedAdversaryModelWrapper
        ModelWrapper providing model parameters and gradients, as well as true labels
        and input dimensions.
    loss : callable
        Reconstruction loss used for gradient inversion.
    dataset_slicer : callable
        Function that takes as input a PanameDataset and an iterable containing
        sample indices, and returns a new PanameDataset containing only the samples
        with the required indices.
    array_constructor : callable
        Function that takes as input a NumPy array and returns the same array cast
        into a type that can be taken as input by the model.
    batch_constructor : callable
        Function that takes as input two NumPy arrays representing inputs and targets
        for a batch of samples, respectively, and returns them as a batch that can
        be taken as input by the signal extractors.
    regularizer : AbstractRegularizer, default=None
        Regularizer for the gradient inversion loss.
    weight_decay : float, default=0
        Weight decay coefficient used to train the target model.
        This parameter is only necessary if the weight decay term is not included
        in the loss function exposed by the model wrapper.
    n_epochs : int, default=10000
        Number of iterations for the gradient inversion step.
    lr : float, default=1e-4
        Learning rate to use in the gradient inversion step.
    random_init_std : float, default=1e-3
        Standard deviation of the normal distribution used to initialize the
        reconstructed samples.
    dtype : np.dtype, default=np.float32
        Data type to use for the reconstructed samples.
    random_state : int or np.random.RandomState, default=None
        Random state used to initialize the reconstructed samples.
    """

    def __init__(
        self,
        model_wrapper: InformedAdversaryModelWrapper,
        loss: Callable,
        dataset_slicer: Callable,
        array_constructor: Callable,
        batch_constructor: Callable,
        regularizer: AbstractRegularizer | None = None,
        weight_decay: float = 0,
        n_epochs: int = 10000,
        lr: float = 1e-4,
        random_init_std: float = 1e-3,
        dtype: type | np.dtype = np.float32,
        random_state: int | np.random.RandomState | None = None,
    ):
        self._model_wrapper = model_wrapper
        self.loss = loss
        self._dataset_slicer = dataset_slicer
        self._array_constructor = array_constructor
        self._batch_constructor = batch_constructor
        self.regularizer = regularizer
        self.weight_decay = weight_decay
        self.n_epochs = n_epochs
        self.lr = lr
        self.random_init_std = random_init_std
        self.dtype = dtype
        self.random_state = random_state

        self._shape_extractor = InputShapeExtractor()
        self._true_labels_extractor = TrueLabelExtractor()
        self._loss_gradient_extractor = AllParametersGradientExtractor()
        self._reconstruction_error_extractor = AllParametersGradientReconstructionErrorExtractor()
        self._parameter_extractor = ParameterExtractor()

    def _estimate_gradients(
        self, training_dataset: PanameDataset, dataloader_builder: DataloaderBuilder, target_samples: np.ndarray
    ) -> ArraySignalBatch:
        """
        Estimates the gradient of the loss w.r.t. all parameters for each target sample.
        Estimation relies on the assumption that the sum of all training samples' gradients is approximately zero,
        allowing the gradient of a single sample to be estimated based on all other samples.

        Parameters
        ----------
        training_dataset : PanameDataset
            Full training dataset.
        dataloader_builder : DataloaderBuilder
            Dataloader builder for the training dataset.
        target_samples : np.ndarray
            Indices of the samples to reconstruct in the training dataset.

        Returns
        -------
        estimated_gradients : ArraySignalBatch
            Estimated gradients of the loss w.r.t. all model parameters for the target samples.
        """
        with self._model_wrapper.eval() as model:
            loader = dataloader_builder(training_dataset)
            # Compute the sum of the gradients of the loss w.r.t. all parameters over all training samples
            true_gradient_sum = sum(
                self._loss_gradient_extractor.extract(model, batch).sum(0, keepdims=True) for batch in loader
            )
            if self.weight_decay > 0:
                coef = len(training_dataset) * self.weight_decay
                true_gradient_sum += coef * self._parameter_extractor.extract(model)
            # Compute the gradient of the loss w.r.t. all parameters for each targeted sample
            true_gradients = []
            target_dataset = self._dataset_slicer(training_dataset, target_samples)
            for batch in dataloader_builder(target_dataset):
                true_gradients.append(self._loss_gradient_extractor.extract(model, batch))
            true_gradients = np.concatenate(true_gradients)
        # At the end of training, total gradient is near zero, so we can estimate each
        # gradient knowing all others as g_hat(x_i) = -sum[j != i] g(x_j) = g(x_i) - sum[j] g(x_j)
        gradient_estimates = true_gradients - true_gradient_sum
        # Convert to the target data type before returning
        return self._array_constructor(gradient_estimates)

    def _generate_candidate(  # type: ignore
        self,
        training_dataset: PanameDataset,
        dataloader_builder: DataloaderBuilder,
        target_samples: Iterable[int] | None = None,
    ) -> PanameDataset:
        """
        Generates one candidate reconstruction for each target sample (if no target sample is provided, all training
        samples are targeted).

        Parameters
        ----------
        training_dataset : PanameDataset
            Full training dataset.
        dataloader_builder : DataloaderBuilder
            Dataloader builder for the training dataset.
        target_samples : Iterable[int], default=None
            Indices of the samples to reconstruct in the training dataset.
            If None, all training samples are targeted.

        Returns
        -------
        candidates : PanameDataset
            Candidate samples.
        """
        if target_samples is None:
            # By default, try to reconstruct all samples
            target_samples = range(len(training_dataset))
        target_samples = np.array(target_samples)
        # Initialize candidates and estimate loss gradient w.r.t. all parameters for each targeted sample
        candidates, gradients = self._make_candidates_and_targets(training_dataset, dataloader_builder, target_samples)
        # Build helpers: optimizer for the candidates, dataloader for the gradients and labels
        optimizer = AdamOptimizer(candidates, lr=self.lr)
        loader = dataloader_builder(self._dataset_slicer(training_dataset, target_samples))
        with self._model_wrapper.eval() as model:
            for _epoch in range(self.n_epochs):
                offset = 0
                for batch in loader:
                    labels = self._true_labels_extractor.extract(model, batch)
                    # Get candidates and convert them to the desired data type
                    start, end = offset, offset + len(labels)
                    candidate_batch = self._batch_constructor(candidates[start:end], labels)
                    # Get target gradients
                    gradient_batch = gradients[start:end]
                    # Compute gradient of the reconstruction error w.r.t. candidates
                    error_result = self._reconstruction_error_extractor.extract(
                        model, candidate_batch, gradient_batch, self.loss, return_gradients=True
                    )
                    assert isinstance(error_result, tuple)
                    _, grad = error_result
                    # Add regularization
                    grad += self._regularizer_gradient(candidates[start:end])
                    # Update candidates
                    candidates[start:end] -= optimizer.step(grad, index=range(start, end))
                    offset += len(labels)
        # Make PanameDataset before returning
        dataset = datasets.Dataset.from_dict({"data": candidates, "membership": [False] * len(target_samples)})
        return PanameDataset(dataset)

    def _initialize_candidates(self, n_samples: int, sample_shape: tuple[int, ...]) -> np.ndarray:
        """
        Randomly initializes candidate reconstructed samples.

        Parameters
        ----------
        n_samples : int
            Number of target samples.
        sample_shape : tuple[int, ...]
            Shape of each target sample (e.g. (3, 64, 64) for an RGB image).

        Returns
        -------
        candidates : np.ndarray
            Candidate samples.
        """
        rnd = check_random_state(self.random_state)
        candidates = rnd.normal(0, self.random_init_std, size=(n_samples, *sample_shape)).astype(self.dtype)
        return candidates

    def _make_candidates_and_targets(
        self, training_dataset: PanameDataset, dataloader_builder: DataloaderBuilder, target_samples: np.ndarray
    ) -> tuple[np.ndarray, ArraySignalBatch]:
        """
        Returns the initialized candidate reconstructed samples and gradients of the loss
        w.r.t. all parameters for the target samples.

        Parameters
        ----------
        training_dataset : PanameDataset
            Full training dataset.
        dataloader_builder : DataloaderBuilder
            Dataloader builder for the training dataset.
        target_samples : np.ndarray
            Indices of the samples to reconstruct in the training dataset.

        Returns
        -------
        candidates : np.ndarray
            Candidate samples.
        gradients : ArraySignalBatch
            Target gradients.
        """
        gradients = self._estimate_gradients(training_dataset, dataloader_builder, target_samples)
        sample_shape: tuple[int, ...] | None = None
        with self._model_wrapper.eval() as model:
            for batch in dataloader_builder(training_dataset):
                sample_shape = tuple(self._shape_extractor.extract(model, batch))
                break
        if sample_shape is None:
            raise ValueError("Cannot infer the input shape: the training dataloader yields no batches.")
        n_samples = len(target_samples)
        candidates = self._initialize_candidates(n_samples, sample_shape)
        return candidates, gradients

    def _regularizer_gradient(self, candidates: np.ndarray) -> np.ndarray | float:
        """
        Returns the gradient of the regularization function w.r.t. the input candidates.
        If no regularizer was specified at construction, this method returns 0.

        Parameters
        ----------
        candidates : np.ndarray
            Candidate reconstructed samples.

        Returns
        -------
        regularizer_gradient : np.ndarray or float
            Gradient of the regularization term w.r.t. the input samples.
        """
        if self.regularizer is None:
            return 0
        return self.regularizer.gradient(candidates)

    def _score_candidates(self, dataset: PanameDataset) -> ReconstructionScore:
        """
        Returns uniform confidence scores for the reconstructed samples (implemented for API consistency only).

        Parameters
        ----------
        dataset : PanameDataset
            Candidate samples.

        Returns
        -------
        scores : ReconstructionScore
            Confidence scores, all set to 1 by convention.
        """
        return np.ones(len(dataset))
