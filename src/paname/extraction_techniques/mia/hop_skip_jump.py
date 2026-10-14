# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense


import logging
import math
from typing import Literal

import numpy as np
import torch
from sklearn.exceptions import NotFittedError

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.perturbators.hsja import HopSkipJumpPerturbator
from paname.signal_extraction.model_wrappers.base import PredictedLabelModelWrapper
from paname.typing import MIAScore, ScikitBatch, ScikitData, TorchBatch, TorchData
from paname.utils.lp import lp_distance


logger = logging.getLogger(name="paname")


class MultiTargetHSJA(AbstractMIA[PredictedLabelModelWrapper, TorchData | ScikitData]):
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
        device: Literal["cpu", "cuda", "auto"] = "auto",
        **hsja_kwargs,
    ):

        super().__init__(model_wrapper)
        self.n_classes = n_classes
        self.n_iter = n_iter
        self.filter_period = filter_period
        self.filter_keep_ratio = filter_keep_ratio
        self.neighbour_shifts = neighbour_shifts
        self.norm: Literal["l2", "linf"] = norm
        self.device: Literal["cpu", "cuda", "auto"] = device
        self.hsja_kwargs = hsja_kwargs
        self.verbose = hsja_kwargs.get("verbose", False)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[TorchData | ScikitData]) -> None:
        self.D_aux = self._create_one_target_per_class_dict(mia_dataset, dataloader_builder)

    def _create_one_target_per_class_dict(
        self, dataset: MIADataset, dataloader_builder: DataloaderBuilder[TorchData | ScikitData]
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

    @property
    def is_fitted(self) -> bool:
        return hasattr(self, "D_aux") and len(self.D_aux) == self.n_classes

    def _filter_best_master_candidate(self, candidates: list) -> list:
        candidates.sort(key=lambda c: c["dist"])
        keep = max(1, math.ceil(len(candidates) * self.filter_keep_ratio))
        candidates = candidates[:keep]
        return candidates

    def compute_mia_score(
        self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[TorchData | ScikitData]
    ) -> MIAScore:
        """Compute MIA scores over the dataset using the multi-target HSJA boundary distance.

        This merges the (now abstract) base per-batch loop with the former
        :meth:`compute_batch_mia_score` logic: each sample is scored individually via
        :meth:`compute_sample_mia_score` (only batch size 1 is supported for now).

        Requires :meth:`fit_mia` to have been called first, so the per-class seed tensors
        (``self.D_aux``) used by :meth:`compute_sample_mia_score` are available.

        Parameters
        ----------
        mia_dataset : MIADataset
            The dataset to score.
        dataloader_builder : DataloaderBuilder[TorchData | ScikitData]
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
        for x, y in dataloader:
            for i in range(len(x)):
                sample_batch = (x[i : i + 1], y[i : i + 1] if y is not None else None)
                mia_scores.append(self.compute_sample_mia_score(sample_batch))  # type: ignore[arg-type]

        return np.array(mia_scores)

    def compute_sample_mia_score(self, batch: TorchBatch | ScikitBatch) -> float:
        # TODO  does not support batching (it uses a loop instead) --> further optimization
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
                # New datasetwise API: a single variation (x_adv, None) plus a mask.
                (x_adv, _) = perturb_result.variations[0]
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
                (x_adv, _) = nb_result.variations[0]
                success_mask = nb_result.masks[0]
                nb_success = bool(success_mask.item())
                if nb_success:
                    dist = lp_distance(x_adv, x_nb, norm=self.norm, batched=False)
                    if isinstance(dist, torch.Tensor):
                        dist = dist.item()
                    neighbour_dists.append(dist)
            if self.verbose:
                print(f"Successful neighbours: {len(neighbour_dists)}/{len(self.neighbour_shifts)}")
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
        # TODO: Implement a more general class of transformations (rotations, scaling, etc.)
        # to generate more diverse neighbours for the relative distance score.
        # Include with function that generates neighbours for neighbourhood attack?!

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
