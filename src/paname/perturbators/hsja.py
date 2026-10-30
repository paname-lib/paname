# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""
Data perturbation using the HopSkipJump adversarial attack.
"""

import math
from collections.abc import Callable
from typing import Literal, overload

import numpy as np
import torch
from tqdm import tqdm

from paname.perturbators.base import AbstractPerturbator, PerturbationResult
from paname.signal_extraction.model_wrappers.base import PredictedLabelModelWrapper
from paname.typing import ScikitData, TorchData
from paname.utils.gradient_estimation import get_gradient_estimate_wrt_input
from paname.utils.lp import lp_distance


class HopSkipJumpPerturbator(AbstractPerturbator[TorchData | ScikitData]):
    """Core HopSkipJump adversarial attack perturbator.

    Parameters
    ----------
    seed : int | None
        Seed used to initialise the random number generators.
    model : PredictedLabelmodelWrapper
        Wrapped classifier model that implements method `get_predicted_labels`
    norm : str
        Used constraint, takes values from: [`l2`,`linf`]
    targeted: bool
    n_iter: int
        number of outer iterations T
    initial_num_evals : int
        Initial number of evaluations for gradient estimation
    max_num_evals : int
        Maximum number of evaluations for gradient estimation.
    n_binary_search_steps : int
        Number of steps in the boundary search (Algorithm 1).
    clip_min, clip_max : float or None
        Input domain bounds. Perturbed points are clipped to [clip_min, clip_max].
        Use 0.0 / 1.0 for normalised images if the preprocessing function is included in the model wrapper.
        Else provide the actual min and max pixel values after the image is preprocessed.
    verbose : bool
        Print per-iteration progress.

    """

    def __init__(
        self,
        model: PredictedLabelModelWrapper,  # TODO: change typing to include condition on implement grad method
        seed: int | None = None,
        norm: Literal["l2", "linf"] = "l2",
        targeted: bool = True,
        n_iter: int = 64,
        initial_num_evals: int = 100,
        max_num_evals: int = 10000,
        n_binary_search_steps: int = 20,
        clip_min: float | None = None,
        clip_max: float | None = None,
        device: Literal["cpu", "cuda", "auto"] = "auto",
        verbose: bool = False,
    ):
        super().__init__(seed=seed)
        self.model = model

        if device == "auto":
            self.device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        else:
            self.device = torch.device(device)

        if norm == "l2":
            self._norm_str = "l2"
        elif norm == "linf":
            self._norm_str = "linf"
        else:
            raise ValueError("`norm` must be either `l2` or `linf`")

        self.targeted = targeted
        self.n_iter = n_iter
        self.initial_num_evals = initial_num_evals
        self.max_num_evals = max_num_evals
        self.n_binary_search_steps = n_binary_search_steps
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.verbose = verbose
        # TODO: add an initialization method to find a valid starting point for
        # the attack in case x_seed is not provided

    @overload
    def _clip(self, x: np.ndarray, clip_min: float | None = None, clip_max: float | None = None) -> np.ndarray: ...

    @overload
    def _clip(self, x: torch.Tensor, clip_min: float | None = None, clip_max: float | None = None) -> torch.Tensor: ...

    def _clip(
        self, x: np.ndarray | torch.Tensor, clip_min: float | None = None, clip_max: float | None = None
    ) -> np.ndarray | torch.Tensor:
        if clip_min is None and clip_max is None:
            return x
        if isinstance(x, np.ndarray):
            return np.clip(x, clip_min, clip_max)
        if isinstance(x, torch.Tensor):
            return torch.clamp(x, clip_min, clip_max)

    @overload
    def _project(self, alpha: np.ndarray, x_adv: np.ndarray, x_orig: np.ndarray) -> np.ndarray: ...
    @overload
    def _project(self, alpha: torch.Tensor, x_adv: torch.Tensor, x_orig: torch.Tensor) -> torch.Tensor: ...

    def _project(
        self,
        alpha: np.ndarray | torch.Tensor,
        x_adv: np.ndarray | torch.Tensor,
        x_orig: np.ndarray | torch.Tensor,
    ) -> np.ndarray | torch.Tensor:

        if isinstance(alpha, torch.Tensor):
            alpha = alpha.view(len(x_orig), 1, 1, 1).to(self.device)
        else:
            alpha = alpha.reshape(len(x_orig), 1, 1, 1)

        if self._norm_str == "l2":  # Equation 6
            projected = alpha * x_adv + (1 - alpha) * x_orig
        else:  # elif self._norm_str == "linf", checked in init` Equation 7 (different from implementation in LeakPro ?)
            diff = x_adv - x_orig
            if isinstance(x_adv, torch.Tensor) and isinstance(x_orig, torch.Tensor) and isinstance(diff, torch.Tensor):
                dims = list(range(1, x_adv.ndim))
                c = alpha * torch.amax(torch.abs(diff), dim=dims, keepdim=True)
                projected = torch.clamp(x_adv, x_orig - c, x_orig + c)  # type: ignore
            else:  # equivalent to elif isinstance(x_adv, np.ndarray):
                # max per sample over all non-batch dims: (B, ...) -> (B, 1, ..., 1)
                c = alpha * np.max(np.abs(diff), axis=tuple(range(1, diff.ndim)), keepdims=True)
                projected = np.clip(x_adv, x_orig - c, x_orig + c)

        return self._clip(projected, self.clip_min, self.clip_max)  # type: ignore

    def _geometric_progression(
        self,
        x_adv: np.ndarray | torch.Tensor,
        update: np.ndarray | torch.Tensor,
        epsilon: np.ndarray | torch.Tensor,
        phi: Callable,
        max_iter: int = 64,
    ):
        """
        Divides epsilon by 2 until x_adv + epsilon satisfies decision funct phi.
        epsilon should be shape (Batch, 1, 1, 1) to support batching.
        """
        is_torch = isinstance(x_adv, torch.Tensor)
        n_samples = x_adv.shape[0]
        n_queries = 0

        x_tilde_best = x_adv.clone() if is_torch else x_adv.copy()
        current_eps = epsilon.clone() if is_torch else epsilon.copy()  # type: ignore

        # success_mask keeps track of samples that found a valid point
        if is_torch:
            success_mask = torch.zeros(n_samples, dtype=torch.bool, device=x_adv.device)
        else:
            success_mask = np.zeros(n_samples, dtype=bool)

        for _ in range(max_iter):
            x_tilde = self._clip(x_adv + current_eps * update, self.clip_min, self.clip_max)
            is_adv = phi(x_tilde)
            n_queries += n_samples
            update_mask = is_adv & ~success_mask

            if is_torch:
                mask_expanded = update_mask.view(-1, 1, 1, 1)
                x_tilde_best = torch.where(mask_expanded, x_tilde, x_tilde_best)  # type: ignore
            else:
                x_tilde_best[update_mask] = x_tilde[update_mask]  # type: ignore

            success_mask = success_mask | is_adv
            if success_mask.all():
                break

            current_eps = current_eps * 0.5

            # Safety break for vanishing epsilon
            max_e = current_eps.max() if is_torch else np.max(current_eps)
            if max_e < 1e-12:
                break

        return x_tilde_best, success_mask, n_queries

    def _phi_fn_builder(
        self, orig_label: torch.Tensor | np.ndarray, target_label: int | torch.Tensor | np.ndarray | None
    ) -> Callable:
        """
        Boolean valued function that verifies if the perturbation is successful (objective of the attack is satisfied).
        """
        if self.targeted:

            def phi_fn(X_adv):
                preds = self.model.get_predicted_labels((X_adv, None))
                if isinstance(X_adv, torch.Tensor):
                    # get_predicted_labels may return a CPU numpy array regardless of X_adv's
                    # device (e.g. TorchClassifierWrapper), so cast both sides onto self.device
                    # before comparing instead of letting the comparison mix devices.
                    preds = torch.as_tensor(preds, device=self.device)
                    target = torch.as_tensor(target_label, device=self.device)
                    return (preds == target).bool()
                else:
                    return preds == target_label

        else:

            def phi_fn(X_adv):
                preds = self.model.get_predicted_labels((X_adv, None))
                if isinstance(X_adv, torch.Tensor):
                    preds = torch.as_tensor(preds, device=self.device)
                    orig = torch.as_tensor(orig_label, device=self.device)
                    return (preds != orig).bool()
                else:
                    return preds != orig_label

        return phi_fn

    def _binary_search(
        self,
        x_adv: np.ndarray | torch.Tensor,
        x_orig: np.ndarray | torch.Tensor,
        phi: Callable,
        binary_tolerance=1e-5,
    ) -> tuple[np.ndarray | torch.Tensor, int]:
        """Find the decision boundary along the segment between x_orig and x_adv for a batch of images.

        Implements Algorithm 1 of the HopSkipJump paper using a vectorized binary search.
        Each sample's interpolation coefficient alpha is searched in [0, 1] so that the
        projected point ``x_orig + alpha * (x_adv - x_orig)`` lies as close as possible to
        the decision boundary (i.e. the smallest alpha for which ``phi`` returns True).

        Args:
            x_adv: Adversarial (or perturbed) samples of shape ``(B, C, H, W)``.
            x_orig: Original (clean) samples of shape ``(B, C, H, W)``.
            phi: Boundary oracle — a callable that takes a batch of images and returns a
                boolean tensor/array of shape ``(B,)``, where ``True`` means the sample is
                on the adversarial side of the boundary.

        Returns:
            A tuple ``(x_boundary, n_queries)`` where:

            - ``x_boundary``: batch of images projected onto the decision boundary,
              same type and shape as ``x_adv``.
            - ``n_queries``: total number of model queries consumed
              (``n_binary_search_steps * batch_size``).
        """
        is_torch = isinstance(x_adv, torch.Tensor)
        batch_size = x_adv.shape[0]

        # Initialize bounds as column vectors (Batch, 1, 1, 1) for broadcasting
        if is_torch:
            lo = torch.zeros(batch_size, 1, 1, 1, device=x_adv.device)
            hi = torch.ones(batch_size, 1, 1, 1, device=x_adv.device)
        else:
            lo = np.zeros((batch_size, 1, 1, 1))
            hi = np.ones((batch_size, 1, 1, 1))

        for _ in range(self.n_binary_search_steps):
            diff_max = (hi - lo).max() if is_torch else np.max(hi - lo)

            if diff_max < binary_tolerance:
                break

            mid = (lo + hi) / 2.0

            # Project the entire batch to their midpoints
            x_mid = self._project(mid, x_adv, x_orig)  # type: ignore

            is_adv = phi(x_mid)
            mask = is_adv.view(-1, 1, 1, 1) if is_torch else is_adv.reshape(-1, 1, 1, 1)

            # Update bounds
            if is_torch:
                hi = torch.where(mask, mid, hi)  # type: ignore
                lo = torch.where(~mask, mid, lo)  # type: ignore
            else:
                hi = np.where(mask, mid, hi)
                lo = np.where(~mask, mid, lo)

        x_boundary = self._project(hi, x_adv, x_orig)  # type: ignore

        return x_boundary, self.n_binary_search_steps * batch_size

    def perturbate(  # pylint: disable=arguments-differ
        self,
        data: TorchData | ScikitData,
        num_perturb: int = 1,
        x_seed: np.ndarray | torch.Tensor | None = None,
        target_label: int | torch.Tensor | np.ndarray | None = None,
        t_start: int = 1,
        skip_final_search=False,
        **kwargs,
    ) -> PerturbationResult[TorchData | ScikitData]:
        """Computes HopSkipJump adversarial version for each sample in the batch.

        Parameters
        ----------
        data : tuple[np.ndarray, np.ndarray] or tuple[torch.Tensor, torch.Tensor]
            Input samples.
            The first tensor contains the features; the second tensor contains the labels.
            Note that the labels are not used here.
        num_perturb :
            nurmber of pertuabtions to compute, ignored for this pertubator
        x_seed: Union[np.ndarray, torch.Tensor], optional
            Starting point for the attack. Currently, one single seed is supported.
        target_label: int or torch.Tensor or np.ndarray, optional
            Target label for the attack, required if attack setting is targeted.
        t_start: int, optional
            Starting iteration for the attack, default is 1. Can be used to resume an attack
        **kwargs
            Additional arguments that can be used by the perturbator, including `max_batch_size' to avoid
            OOM issues.
        Returns
        -------
        PerturbationResult[TorchBatch | ScikitBatch]
            ``perturbations`` is a list with a single adversarial dataset (one per
            sample of the input batch). ``masks`` holds a single boolean array
            with one entry per sample, ``True`` when that sample was successfully
            perturbed to the adversarial side.
        """
        if num_perturb != 1:
            raise ValueError("`num_perturb` can only be 1 for this `Perturbator`")

        x_orig, _ = data
        if isinstance(x_orig, torch.Tensor):
            x_orig = x_orig.to(self.device)
        if isinstance(target_label, torch.Tensor):
            target_label = target_label.to(self.device)

        orig_labels = self.model.get_predicted_labels(data)
        is_torch = isinstance(x_orig, torch.Tensor)
        n_samples = x_orig.shape[0]
        n_queries = n_samples

        if self.targeted and target_label is None:
            raise ValueError("target_label is required when using the targeted attack setting.")

        phi = self._phi_fn_builder(orig_labels, target_label)

        if x_seed is None:
            x_seed = x_orig.to(self.device) if is_torch else x_orig.copy()
        elif is_torch:
            assert isinstance(x_seed, torch.Tensor)
            x_seed = x_seed.to(self.device)

        if not phi(x_seed).all():
            raise ValueError(
                "x_seed does not satisfy the adversarial constraint:"
                "For targeted attacks supply an x_seed classified as the target_label."
            )
        n_queries += n_samples  # x_seed inference

        if is_torch:
            assert isinstance(x_seed, torch.Tensor)
            x_adv = x_seed.clone()
        else:
            assert isinstance(x_seed, np.ndarray)
            x_adv = x_seed.copy()
        dist_history = []

        pbar = (
            tqdm(range(t_start, t_start + self.n_iter), desc="HSJA")
            if self.verbose
            else range(t_start, t_start + self.n_iter)
        )
        for t in pbar:
            x_adv, bs_q = self._binary_search(x_adv, x_orig, phi)
            n_queries += bs_q
            d = lp_distance(x_adv, x_orig, self._norm_str, batched=True)
            dist_history.append(d)

            if self.verbose:
                mean_d = float(d.mean() if is_torch else np.mean(d))
                assert isinstance(pbar, tqdm)
                pbar.set_postfix(queries=n_queries, mean_dist=f"{mean_d:.6f}")

            num_evals = min(int(self.initial_num_evals * math.sqrt(t)), self.max_num_evals)

            _, direction_l2, direction_linf = get_gradient_estimate_wrt_input(
                x_orig=x_orig,  # type: ignore # TODO: fix typing and adapt grad funct to avoid this
                x_boundary=x_adv,  # type: ignore # TODO: fix typing and adapt grad funct to avoid this
                phi=phi,
                num_evals=num_evals,
                norm=self._norm_str,
                clip_min=self.clip_min,
                clip_max=self.clip_max,
                max_batch_size=kwargs.get("max_batch_size", 256),
            )

            n_queries += num_evals * len(x_adv)

            update = direction_l2 if self._norm_str == "l2" else direction_linf

            if is_torch:
                assert isinstance(d, torch.Tensor)
                epsilon = (d / math.sqrt(t)).view(-1, 1, 1, 1)
            else:
                epsilon = (d / math.sqrt(t)).reshape(-1, 1, 1, 1)

            x_tilde, success_mask, gp_q = self._geometric_progression(x_adv, update, epsilon, phi)
            n_queries += gp_q

            if is_torch:
                assert isinstance(success_mask, torch.Tensor)
                mask_exp = success_mask.view(-1, 1, 1, 1)
            else:
                assert isinstance(success_mask, np.ndarray)
                mask_exp = success_mask.reshape(-1, 1, 1, 1)

            if is_torch:
                assert isinstance(x_tilde, torch.Tensor)
                assert isinstance(x_adv, torch.Tensor)
                assert isinstance(mask_exp, torch.Tensor)
                x_adv = torch.where(mask_exp, x_tilde, x_adv)
            else:
                assert isinstance(x_tilde, np.ndarray)
                assert isinstance(x_adv, np.ndarray)
                x_adv = np.where(mask_exp, x_tilde, x_adv)
        if not skip_final_search:
            x_adv, bs_q = self._binary_search(x_adv, x_orig, phi)
            n_queries += bs_q

        phi_x_adv = phi(x_adv)
        if isinstance(phi_x_adv, np.ndarray):
            success_mask = phi_x_adv
        elif isinstance(phi_x_adv, torch.Tensor):
            success_mask = phi_x_adv.cpu().numpy()
        else:
            raise TypeError("Should be a numpy array or a torch tensor")

        return PerturbationResult(
            perturbations=((x_adv, None),),
            masks=(success_mask,),
        )  # type: ignore
