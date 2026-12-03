# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT


"""Multi-Target HopSkipJump label-only Membership Inference Attack.

This module provides :class:`MultiTargetHSJA`, a label-only (black-box) MIA that
infers membership from the distance of an input to the model's decision
boundaries, estimated with the HopSkipJump adversarial attack.
"""

import logging
import math
from typing import Literal

import numpy as np
import torch
from sklearn.exceptions import NotFittedError
from tqdm import tqdm

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.perturbators.hsja import HopSkipJumpPerturbator
from paname.signal_extraction.model_wrappers.base import PredictedLabelModelWrapper
from paname.typing import MIAScore, SklearnBatch, SklearnData, TorchBatch, TorchData
from paname.utils.device import resolve_user_specified_device
from paname.utils.lp import lp_distance


logger = logging.getLogger(__name__)


class MultiTargetHSJA(AbstractMIA[PredictedLabelModelWrapper, TorchData | SklearnData]):
    r"""
    Label-Only Membership Inference Attack based on decision-boundary distance (Multi-Target HopSkipJump).

    This extraction technique operates in a strictly **label-only** black-box setting: the adversary may
    only query the model's predicted class label, with no access to parameters, gradients,
    losses, logits or probabilities. It infers membership from how far an input lies from the
    model's decision boundaries, estimated with the HopSkipJump adversarial attack.

    Note: this MIA is not divided into signal acquisition and computation like other
    `SignalBasedAbstractMIA` due to its complexity and lack of reusability of extracted signals

    **Overview**

    The technique estimates, for each sample, the minimal perturbation (boundary distance)
    needed to flip its prediction toward each of the *other* classes. The underlying
    robustness hypothesis is that training examples tend to live in “flatter”,
    more robust regions of the decision boundary and therefore require a **larger**
    perturbation to be misclassified than unseen (non-member) examples. By measuring the
    distance to the *nearest* wrong-class boundary, the technique turns this intuition into a
    membership score while querying only hard labels.

    Optionally, the absolute boundary distance can be *calibrated* against the distances of
    slightly translated “neighbours” of the same input, yielding a relative score that is
    more robust to samples that are naturally close to a boundary for everyone.

    .. note::
        **References:**
        Chen, J., Jordan, M. I., & Wainwright, M. J. (2020).
        *HopSkipJumpAttack: A Query-Efficient Decision-Based Attack*.
        `arXiv:1904.02144 <https://arxiv.org/abs/1904.02144>`_

        Choquette-Choo, C. A., Tramer, F., Carlini, N., & Papernot, N. (2021).
        *Label-Only Membership Inference Attacks*. ICLR.
        `arXiv:2007.14321 <https://arxiv.org/abs/2007.14321>`_

    **Mathematical Principle**

    Given a sample :math:`x` and a norm :math:`\|\cdot\|` (:math:`\ell_2` or
    :math:`\ell_{\infty}`), the technique runs a targeted adversarial search toward each
    class :math:`c \neq \hat{f}(x)` (where :math:`\hat{f}(x)` is the model's predicted
    label), seeded by one adversarial example per class collected during
    :meth:`fit_mia` (:math:`D_{aux}`). The **absolute boundary distance** is the
    smallest perturbation found over all target classes:

    .. math::
       d(x) = \min_{c \neq \hat{f}(x)} \, \| x_{adv}^{(c)} - x \|

    A larger :math:`d(x)` suggests the sample lies far from every decision boundary, i.e. is
    robust and therefore more likely a member.


    When :math:`N` neighbour shifts :math:`(\delta_1, \dots, \delta_N)` are configured,
    the **relative boundary distance** is used instead:

    .. math::
       s(x) = d(x) - \frac{1}{N} \sum_{i=1}^{N} d(x + \delta_i)

    so that :math:`s(x)` is the difference between the sample's own boundary distance and the
    average boundary distance of its translated neighbours. A high :math:`s(x)` indicates the
    sample is unusually far from the boundary compared to its surroundings. If none of the
    neighbour attacks succeeds, the implementation falls back to the absolute distance
    :math:`d(x)`.

    **Threat Model**

    +------------------------+-------------------------------------------------------------+
    | Attribute              | Description                                                 |
    +========================+=============================================================+
    | **Knowledge**          | Label-Only (hard predicted labels only)                     |
    +------------------------+-------------------------------------------------------------+
    | **Signal**             | Decision-boundary distance (absolute or relative)           |
    +------------------------+-------------------------------------------------------------+
    | **Computation**        | High (many label queries: HSJA iterations ×                 |
    |                        | target classes × neighbours)                                |
    +------------------------+-------------------------------------------------------------+
    | **Data Requirements**  | Auxiliary seed pool covering every class (`fit_mia` must be |
    |                        | called)                                                     |
    +------------------------+-------------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : PredictedLabelModelWrapper
        The model wrapper providing hard predicted labels via ``get_predicted_labels``.
    n_classes : int
        Number of classes of the classification problem. ``fit_mia`` must be able to find
        at least one seed sample predicted as each of these classes.
    n_iter : int, default=64
        Number of outer HopSkipJump iterations run toward each target class.
    filter_period : int, default=10
        Every this-many iterations, the candidate target classes are pruned by boundary
        distance to limit computation while the technique is still only approximate.
    filter_keep_ratio : float, default=0.5
        Fraction of the closest candidate target classes kept at each ``filter_period`` step
        (at least one is always kept).
    neighbour_shifts : list | None, default=None
        Optional list of ``(row_delta, col_delta)`` pixel translations used to build the
        translated neighbours for the relative boundary-distance score. When ``None``, the
        absolute boundary distance is returned instead.
    norm : Literal["l2", "linf"], default="l2"
        Norm used to measure the boundary distance (and to constrain the HopSkipJump search).
    device : str | torch.device | None, default=None
        Device on which the model queries are run.
    **hsja_kwargs
        Additional keyword arguments forwarded to
        :class:`~paname.perturbators.hsja.HopSkipJumpPerturbator` (e.g. ``verbose``,
        ``initial_num_evals``, ``max_num_evals``, ``n_binary_search_steps``,
        ``clip_min``/``clip_max``).

    See Also
    --------
    :class:`paname.extraction_techniques.mia.noise_label_only.NoiseLabelOnlyMIA`
        Another label-only technique, based on resistance of the predicted label to Gaussian noise.
    :class:`paname.extraction_techniques.mia.loss_mia.LossMIA`
        A much cheaper loss-based baseline, for when loss/logits are available.
    """

    requires_fitting: bool = True  # fit_mia()'s D_aux seed tensors are needed for scoring
    _model_wrapper: PredictedLabelModelWrapper

    def __init__(
        self,
        model_wrapper: PredictedLabelModelWrapper,
        n_classes: int,
        n_iter: int = 64,
        filter_period: int = 10,
        filter_keep_ratio: float = 0.5,
        neighbour_shifts: list | None = None,
        norm: Literal["l2", "linf"] = "l2",
        device: str | torch.device | None = None,
        seed: int | None = None,
        **hsja_kwargs,
    ):

        super().__init__(model_wrapper)
        self.n_classes = n_classes
        self.n_iter = n_iter
        self.filter_period = filter_period
        self.filter_keep_ratio = filter_keep_ratio
        self.neighbour_shifts = neighbour_shifts
        self.norm: Literal["l2", "linf"] = norm
        self.device = resolve_user_specified_device(device)
        self.seed = seed
        self.hsja_kwargs = hsja_kwargs
        self.verbose = hsja_kwargs.get("verbose", False)

    def fit_mia(
        self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[TorchData | SklearnData]
    ) -> None:
        """Build the per-class seed examples used by the boundary-distance attacks.

        This MIA requires fitting before scoring: the extraction technique needs one ``seed`` tensor
        per class (``self.D_aux``) to use as the starting point of the targeted
        HopSkipJump searches toward each wrong class. The seeds are picked by scanning
        the dataset through the provided dataloader and keeping, for each class, the
        first sample the model wrapper predicts as that class.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset used to pick the per-class seed examples.
        dataloader_builder : DataloaderBuilder[TorchData | SklearnData]
            A callable that returns an iterable dataloader over the dataset.

        Raises
        ------
        ValueError
            If no sample predicted as some class is found among the whole dataset
            (i.e. fewer than ``n_classes`` distinct predictions are observed).
        """
        self.D_aux = self._create_one_target_per_class_dict(mia_dataset, dataloader_builder)

    @property
    def is_fitted(self) -> bool:
        """Whether the extraction technique is ready to score.

        ``True`` once :meth:`fit_mia` has been called and produced a complete per-class
        seed set (i.e. ``self.D_aux`` holds exactly one seed per ``n_classes``).
        """
        return hasattr(self, "D_aux") and len(self.D_aux) == self.n_classes

    def _create_one_target_per_class_dict(
        self, dataset: PanameDataset, dataloader_builder: DataloaderBuilder[TorchData | SklearnData]
    ) -> list:
        """Build a list of seed tensors (one per class) by iterating the dataset via the dataloader
        and picking the first sample predicted as each class by the model wrapper."""
        class_to_seed: dict[int, torch.Tensor | np.ndarray] = {}
        for batch in dataloader_builder(dataset):
            x, _ = batch
            preds = self._model_wrapper.get_predicted_labels((x, None))
            for i, pred in enumerate(preds):
                c = pred.item()
                if c not in class_to_seed:
                    class_to_seed[c] = x[i : i + 1].copy() if isinstance(x, np.ndarray) else x[i : i + 1].clone()
            if len(class_to_seed) == self.n_classes:
                break

        missing = set(range(self.n_classes)) - set(class_to_seed.keys())
        if missing:
            raise ValueError(
                f"Could not find seed examples for classes {missing}. "
                "Check that the dataset contains at least one example per class "
                "and/ or that the model wrapper's predictions are correct."
            )
        return [class_to_seed[c] for c in range(self.n_classes)]

    def _filter_best_master_candidate(self, candidates: list) -> list:
        """Keep only the best ``filter_keep_ratio`` master candidates by boundary distance.

        Sort the in-progress candidates by their current boundary distance and drop
        the worst ones, so that HopSkipJump iterations focus on the classes whose
        decision boundary is closest. This caps the computational cost of the repeated
        gradient steps over the remaining classes.

        Parameters
        ----------
        candidates : list
            The list of candidate ``{"class", "x_adv", "dist"}`` dicts to prune.

        Returns
        -------
        list
            The pruned candidates, keeping at least one (the nearest) and at most
            ``ceil(len(candidates) * filter_keep_ratio)`` of the best ones.
        """
        candidates.sort(key=lambda c: c["dist"])
        keep = max(1, math.ceil(len(candidates) * self.filter_keep_ratio))
        candidates = candidates[:keep]
        return candidates

    def compute_mia_score(
        self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[TorchData | SklearnData]
    ) -> MIAScore:
        """Compute MIA scores over the dataset using the multi-target HSJA boundary distance.

        Each sample is scored individually via :meth:`compute_sample_mia_score`
        (only batch size 1 is supported for now).

        Requires :meth:`fit_mia` to have been called first, so the per-class seed tensors
        (``self.D_aux``) used by :meth:`compute_sample_mia_score` are available.

        Parameters
        ----------
        mia_dataset : PanameDataset
            The dataset to score.
        dataloader_builder : DataloaderBuilder[TorchData | SklearnData]
            A callable that returns an iterable dataloader over the dataset.

        Returns
        -------
        mia_scores : np.ndarray
            A 1D array of MIA scores, one per sample. Higher = more likely a member.
        """
        # Scoring needs the per-class seed tensors built by fit_mia(). MultiTargetHSJA
        # overrides is_fitted() below to report whether these are present and complete.
        if not self.is_fitted:
            raise NotFittedError(
                f"{self.__class__.__name__} must be fitted first: call fit_mia() to build the "
                "per-class seed examples used by the boundary-distance attacks."
            )

        # User provided dataloader builder for arrow table dataset
        dataloader = dataloader_builder(mia_dataset)

        # compute mia score per sample (batch size 1 per sample for now)
        mia_scores = []
        with tqdm(total=len(mia_dataset.ds), desc="MultiTargetHSJA") as pbar:  # type: ignore
            for x, y in dataloader:
                for i in range(len(x)):
                    sample_batch = (x[i : i + 1], y[i : i + 1] if y is not None else None)
                    mia_scores.append(self.compute_sample_mia_score(sample_batch))  # type: ignore[arg-type]
                    pbar.update(1)

        return np.array(mia_scores)

    def compute_sample_mia_score(self, batch: TorchBatch | SklearnBatch) -> float:
        """Compute the multi-target HopSkipJump boundary-distance MIA score for one sample.

        For each class other than the sample's predicted label, a targeted HopSkipJump
        search is run toward that class, starting from the corresponding per-class seed
        of ``self.D_aux`` (built by :meth:`fit_mia`). Repeated gradient steps shrink the
        boundary distance of the most promising candidates until :meth:`compute_mia_score`
        returns the smallest distance found.

        When ``neighbour_shifts`` is configured, the score is the *relative* boundary
        distance ``d(x) - E[d(x_neighbours)]`` (Eq. 5/6): the sample's minimum distance
        minus the average distance of its translated neighbours, providing a calibrated
        membership signal. Otherwise the absolute distance ``d(x)`` is returned.

        Parameters
        ----------
        batch : TorchBatch | SklearnBatch
            A single-sample batch ``(x, y)``. Only batch size 1 is supported.

        Returns
        -------
        score : float
            The per-sample MIA score. A smaller boundary distance (or relative
            distance) suggests a higher likelihood of membership.

        Raises
        ------
        ValueError
            If ``batch`` does not contain exactly one sample.

        Notes
        -----
        Requires :meth:`fit_mia` to have been called so that ``self.D_aux`` holds the
        per-class seed tensors used to seed the targeted HopSkipJump searches.
        """
        x, _ = batch
        if len(x) != 1:
            raise ValueError("Only batch size 1 is supported for compute_sample_mia_score.")

        candidates = []
        orig_label = self._model_wrapper.get_predicted_labels(batch)

        for c in range(self.n_classes):
            if c == orig_label:
                continue
            candidates.append(
                {
                    "class": c,
                    "x_adv": self.D_aux[c].copy() if isinstance(self.D_aux[c], np.ndarray) else self.D_aux[c].clone(),
                    "dist": float("inf"),
                }
            )

        perturbator = HopSkipJumpPerturbator(
            model=self._model_wrapper,
            norm=self.norm,
            targeted=True,
            n_iter=1,
            device=self.device,
            seed=self.seed,
            **self.hsja_kwargs,
        )

        for t in range(1, self.n_iter + 1):
            for cand in candidates:
                perturb_result = perturbator.perturbate(
                    batch,  # type: ignore
                    x_seed=cand["x_adv"],
                    target_label=cand["class"],
                    t_start=t,
                    skip_final_search=(t < self.n_iter),
                )
                # New datasetwise API: a single perturbation (x_adv, None) plus a mask.
                (x_adv, _) = perturb_result.perturbations[0]
                cand["x_adv"] = x_adv
                cand["dist"] = lp_distance(x_adv, x, norm=self.norm, batched=False)

            # Only keep candidates whose decision boundary dist drops fast along the gradient to reduce
            # computation overload
            if t % self.filter_period == 0 and len(candidates) > 1:
                candidates = self._filter_best_master_candidate(candidates)

        best = min(candidates, key=lambda c: c["dist"])

        # relative boundary distance  (Eq. 5/6)
        relative_dist = None

        if self.neighbour_shifts is not None:
            neighbour_dists = []
            for shift in self.neighbour_shifts:
                x_nb = self._translate(batch[0], shift)
                nb_perturbator = HopSkipJumpPerturbator(
                    model=self._model_wrapper,
                    norm=self.norm,  # type: ignore
                    targeted=True,
                    n_iter=self.n_iter,
                    device=self.device,
                    seed=self.seed,
                    **self.hsja_kwargs,
                )
                nb_result = nb_perturbator.perturbate(
                    data=(x_nb, None),  # type: ignore
                    x_seed=(
                        self.D_aux[best["class"]].copy()
                        if isinstance(self.D_aux[best["class"]], np.ndarray)
                        else self.D_aux[best["class"]].clone()
                    ),
                    target_label=best["class"],
                )
                # New datasetwise API: a single variation (x_adv, None) plus a mask.
                (x_adv, _) = nb_result.perturbations[0]
                success_mask = nb_result.masks[0]
                nb_success = bool(success_mask.item())
                if nb_success:
                    dist = lp_distance(x_adv, x_nb, norm=self.norm, batched=False)
                    if isinstance(dist, torch.Tensor):
                        dist = dist.item()
                    neighbour_dists.append(dist)
            if self.verbose:
                logger.debug("Successful neighbours: %s/%s", len(neighbour_dists), len(self.neighbour_shifts))
            if neighbour_dists:
                # s_ours(x) = d(x) − E[d(X_neighbours)]   (Eq. 5)
                relative_dist = best["dist"] - float(np.mean(neighbour_dists))
                return relative_dist
        else:
            logger.warning("Relative distance score is None. Using absolute distance as MIA score instead.")
        return best["dist"]

    def _translate(self, x: torch.Tensor | np.ndarray, shift: tuple) -> np.ndarray | torch.Tensor:
        """
        Translate an image by (row_delta, col_delta) pixels using np.roll or torch.roll.
        Handles (H, W), (H, W, C), and (C, H, W) layouts.
        """
        x = x.copy() if isinstance(x, np.ndarray) else x.clone()
        dr, dc = shift
        if len(x.shape) == 2:
            if isinstance(x, np.ndarray):
                x = np.roll(x, dr, axis=0)
                x = np.roll(x, dc, axis=1)
            else:
                x = torch.roll(x, shifts=dr, dims=0)
                x = torch.roll(x, shifts=dc, dims=1)

        elif len(x.shape) == 3:
            if x.shape[0] in (1, 3):  # (C, H, W)
                if isinstance(x, np.ndarray):
                    x = np.roll(x, dr, axis=1)
                    x = np.roll(x, dc, axis=2)
                else:
                    x = torch.roll(x, dr, dims=1)
                    x = torch.roll(x, dc, dims=2)
            else:  # (H, W, C)
                if isinstance(x, np.ndarray):
                    x = np.roll(x, dr, axis=0)
                    x = np.roll(x, dc, axis=1)
                else:
                    x = torch.roll(x, dr, dims=0)
                    x = torch.roll(x, dc, dims=1)
        return x
