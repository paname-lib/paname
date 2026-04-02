# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

import math
import warnings
from typing import List, Optional, TypeVar, Union

import numpy as np
import torch

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.perturbator.hsja_perturbation import HopSkipJumpAttack
from paname.perturbator.utils.lp import lp_distance
from paname.signal_extraction.model_wrappers.base import PredictedLabelModelWrapper


BatchT = TypeVar("BatchT")
MIAScore = np.ndarray


class MultiTargetHSJA(AbstractMIA[BatchT]):

    requires_fitting: bool = False
    _model_wrapper: PredictedLabelModelWrapper

    def __init__(
        self,
        model_wrapper: PredictedLabelModelWrapper,
        D_aux: dict,
        n_classes: int,
        n_iter: int = 64,
        filter_period: int = 10,
        filter_keep_ratio: float = 0.5,
        neighbour_shifts: Optional[List] = None,
        norm: str = "l2",
        device: Optional[str] = "auto",
        **hsja_kwargs,
    ):

        super().__init__(model_wrapper)
        self.D_aux = D_aux
        self.n_classes = n_classes
        self.n_iter = n_iter
        self.filter_period = filter_period
        self.filter_keep_ratio = filter_keep_ratio
        self.neighbour_shifts = neighbour_shifts
        self.norm = norm
        self.device = device
        self.hsja_kwargs = hsja_kwargs

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        pass

    def compute_batch_mia_score(self, batch):
        # For now, we only support batch size 1 for simplicity
        mia_scores = np.zeros(len(batch[0]))  # type: ignore

        for i, b in enumerate(batch):  # type: ignore
            mia_scores[i] = self.compute_sample_mia_score(b)

        return mia_scores

    def compute_sample_mia_score(self, batch: BatchT) -> MIAScore:  # type: ignore

        if len(batch[0]) != 1:  # type: ignore
            raise ValueError("Batch size must be 1 for now")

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

        perturbator = HopSkipJumpAttack(
            model=self._model_wrapper,
            norm=self.norm,
            targeted=True,
            n_iter=1,
            device=self.device,
            **self.hsja_kwargs,
        )

        for t in range(1, self.n_iter + 1):
            for cand in candidates:
                x_adv, _ = perturbator.perturbate(
                    batch,  # type: ignore
                    x_seed=cand["x_adv"],
                    target_label=cand["class"],
                    t_start=t,
                )
                cand["x_adv"] = x_adv
                cand["dist"] = lp_distance(x_adv, batch[0], norm=self.norm, batched=False)  # type: ignore

            # Only keep candidates whose decision boundary dist drops fast along the gradient to reduce
            # computation overload
            if t % self.filter_period == 0 and len(candidates) > 1:
                candidates.sort(key=lambda c: c["dist"])
                keep = max(1, math.ceil(len(candidates) * self.filter_keep_ratio))
                candidates = candidates[:keep]
        best = min(candidates, key=lambda c: c["dist"])

        # relative boundary distance  (Eq. 5/6)
        relative_dist = None

        if self.neighbour_shifts is not None:
            neighbour_dists = []
            for shift in self.neighbour_shifts:
                x_nb = self._translate(batch[0], shift)  # type: ignore
                nb_perturbator = HopSkipJumpAttack(
                    model=self._model_wrapper,
                    norm=self.norm,
                    targeted=True,
                    n_iter=self.n_iter,
                    device=self.device,
                    **self.hsja_kwargs,
                )
                nb_adv, nb_success = nb_perturbator.perturbate(
                    batch=(x_nb, None),
                    x_seed=(
                        self.D_aux[best["class"]].copy()
                        if isinstance(self.D_aux[best["class"]], np.ndarray)
                        else self.D_aux[best["class"]].clone()
                    ),
                    target_label=best["class"],
                )
                if nb_success:
                    dist = lp_distance(nb_adv, x_nb, norm=self.norm, batched=False)  # type: ignore
                    if isinstance(dist, torch.Tensor):
                        dist = dist.item()
                    neighbour_dists.append(dist)

            print(f"Successful neighbours: {len(neighbour_dists)}/{len(self.neighbour_shifts)}")
            if neighbour_dists:
                # s_ours(x) = d(x) − E[d(X_neighbours)]   (Eq. 5)
                relative_dist = best["dist"] - float(np.mean(neighbour_dists))
                return relative_dist

            else:
                warnings.warn("All neighbour attacks failed. Using absolute distance as MIA score instead.")
                return best["dist"]
        else:
            warnings.warn("No neighbour have been provided. Using absolute distance as MIA score instead.")
            return best["dist"]

    def _translate(
        self, x: Union[np.ndarray, torch.tensor], shift: tuple  # type: ignore
    ) -> Union[np.ndarray, torch.tensor]:  # type: ignore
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
                x = torch.roll(x, shifts=dc, dims=1)  # type: ignore

        elif len(x.shape) == 3:
            if x.shape[0] in (1, 3):  # (C, H, W)
                if isinstance(x, np.ndarray):
                    x = np.roll(x, dr, axis=1)
                    x = np.roll(x, dc, axis=2)
                else:
                    x = torch.roll(x, dr, dims=1)
                    x = torch.roll(x, dc, dims=2)  # type: ignore
            else:  # (H, W, C)
                if isinstance(x, np.ndarray):
                    x = np.roll(x, dr, axis=0)
                    x = np.roll(x, dc, axis=1)
                else:
                    x = torch.roll(x, dr, dims=0)
                    x = torch.roll(x, dc, dims=1)  # type: ignore
        return x
