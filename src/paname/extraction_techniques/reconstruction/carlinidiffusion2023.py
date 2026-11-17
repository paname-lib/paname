# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Implement the diffusion model extraction attacks from https://arxiv.org/pdf/2301.13188"""

import logging
from itertools import combinations
from typing import Any, cast

import datasets
import networkx as nx
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.extraction_techniques.reconstruction.base import AbstractReconstruction
from paname.extraction_techniques.reconstruction.utils import patched_l2_distance
from paname.io.dataset import DataloaderBuilder, PanameDataset
from paname.signal_extraction.model_wrappers.base import ImageGenerationWrapper
from paname.typing import BatchT, ReconstructionScore
from paname.utils.device import resolve_device


logger = logging.getLogger(__name__)


class DiffusionCliqueMIA(AbstractMIA[None, dict[str, Any]]):
    r"""
    Diffusion Similarity Graph Clique Membership Inference Attack (MIA).

    This MIA strategy scores generated image candidates based on their local cluster density
    within a pairwise distance graph. According to Carlini et al. (2023), diffusion models
    exhibit mode collapse toward memorized training images, causing independently sampled
    generations with randomized seeds to cluster into dense structural cliques.

    **Mathematical Principle**

    Given a set of generated image candidates $\mathcal{C} = \{I_1, I_2, \dots, I_N\}$,
    we compute a pairwise distance matrix $D$ using a vectorized distance metric on downscaled
    representations. A graph $G = (V, E)$ is constructed where vertices represent images,
    and edges connect pairs whose distance falls below a specific threshold $\tau$:

    .. math::
       (i, j) \in E \iff D(I_i, I_j) \le \tau

    The membership score for each candidate image is assigned based on the cardinality
    of the maximum clique it participates in, prioritizing samples involved in heavy regurgitation modes.
    The score is the negated mean pairwise distance within that clique, so a higher score means a
    higher chance of being a member: tight clusters of near-duplicates score high.

    Parameters
    ----------
    image_size : tuple[int, int]
        The downscaled spatial dimensions used to compute efficient distance metrics.
    distance_threshold : float
        The maximum (normalized) patch L2 distance required to establish an edge between samples.
        Distances from `patched_l2_distance` are normalized per patch, so values lie in [0, 1].
    clique_filter_threshold : int
        The minimum size of cliques to be considered for membership scoring.
    patch_size : int
        The size of the square patches used in `patched_l2_distance`. Required: there is no whole-image
        fallback, since the patched distance is central to the clique clustering. Must divide both
        dimensions of `image_size`. Images are resized to `image_size` before distance computation, so
        pick an `image_size` whose height and width are both divisible by `patch_size` (only square
        patches are supported).
    early_exiting_threshold : float | None, default=None
        Early exiting threshold for `patched_l2_distance`. Must be greater than or equal to
        `distance_threshold`, since early-exited distances are lower bounds.
    parallel : bool, default=False
        Whether to compute patch distances in parallel.
    device : str or torch.device, default="auto"
        Device computation backend.
    """

    requires_fitting: bool = False

    def __init__(
        self,
        image_size: tuple[int, int],
        distance_threshold: float,
        clique_filter_threshold: int,
        patch_size: int | None = None,
        early_exiting_threshold: float | None = None,
        parallel: bool = False,
        device: str | torch.device = "auto",
    ):
        # Wrapper-less MIA: the clique signal depends only on the candidate set's internal
        # structure, not on the target model, so the model wrapper is ``None``.
        super().__init__(None)
        if patch_size is None:
            raise ValueError(
                "patch_size must be provided for DiffusionCliqueMIA: there is no whole-image fallback, "
                "since the patched L2 distance is central to the clique clustering. Supply a patch_size "
                "that divides both dimensions of image_size."
            )
        if image_size[0] % patch_size != 0 or image_size[1] % patch_size != 0:
            raise ValueError(
                f"image_size {image_size} must be divisible by patch_size {patch_size} "
                "for the patched distance computation. Images are resized to image_size before the "
                "patched distance is computed, so pick an image_size whose height and width are both "
                "divisible by patch_size (only square patches are supported)."
            )
        if early_exiting_threshold is not None and early_exiting_threshold < distance_threshold:
            raise ValueError(
                "early_exiting_threshold must be greater than or equal to distance_threshold: "
                "early-exited patch distances are lower bounds, so early-exiting below distance_threshold "
                "can turn non-adjacent pairs into false edges."
            )
        self.image_size = image_size
        self.distance_threshold = distance_threshold
        self.clique_filter_threshold = clique_filter_threshold
        self.patch_size = patch_size
        self.early_exiting_threshold = early_exiting_threshold
        self.parallel = parallel
        self.device = resolve_device(device)

    def fit_mia(self, mia_dataset: PanameDataset, dataloader_builder: DataloaderBuilder[dict[str, Any]]) -> None:
        """No-op: the clique MIA derives its signal from the candidate set and needs no fitting."""
        ...

    def _compute_patched_distance_matrix(self, images: np.ndarray) -> np.ndarray:
        """Compute the pairwise distance matrix over the full candidate set.

        Parameters
        ----------
        images : np.ndarray
            All candidate images, formatted with shape (num_samples, C, H, W).

        Returns
        -------
        distance_matrix : np.ndarray
            A symmetric matrix of shape (num_samples, num_samples).
        """
        if images is None or len(images) == 0:
            raise ValueError("images cannot be None or empty.")

        return np.asarray(
            patched_l2_distance(
                images,
                images,
                patch_size=self.patch_size,
                early_exiting_threshold=self.early_exiting_threshold,
                parallel=self.parallel,
                device=self.device,
            ),
            dtype=np.float32,
        )

    def _filter_and_compute_clique_mean_distance(self, clique, distance_matrix) -> float:
        """Mean pairwise distance among all members of a clique."""
        if len(clique) < max(self.clique_filter_threshold, 2):
            return np.inf

        pairs = combinations(clique, 2)
        dists = [distance_matrix[i, j] for i, j in pairs]
        return float(np.mean(dists))

    def _preprocess_image(self, img: Any) -> np.ndarray:
        """Normalize a single candidate image to a float32 ``(C, H, W)`` array.

        PIL images and ``(H, W, C)`` arrays are rescaled to ``[0, 1]`` and moved to
        ``(C, H, W)``. If the spatial grid differs from ``self.image_size`` it is resized
        to match (``self.image_size`` is ``(height, width)``).
        """
        if isinstance(img, Image.Image):
            img_np = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
            # Convert from (H, W, C) to (C, H, W)
            img_np = np.transpose(img_np, (2, 0, 1))
        elif isinstance(img, np.ndarray):
            img_np = img.astype(np.float32) / 255.0 if img.max() > 1.0 else img.astype(np.float32)
            if img_np.ndim == 3 and img_np.shape[2] == 3:  # (H, W, C) -> (C, H, W)
                img_np = np.transpose(img_np, (2, 0, 1))
        else:
            img_np = img

        if isinstance(img_np, np.ndarray) and img_np.ndim == 3:
            _, h, w = img_np.shape
            if (h, w) != self.image_size:
                # Convert back temporarily to PIL to resize the spatial grid.
                pil_temp = Image.fromarray((np.transpose(img_np, (1, 2, 0)) * 255).astype(np.uint8))
                # image_size is (height, width), but PIL's resize takes (width, height).
                pil_temp = pil_temp.resize((self.image_size[1], self.image_size[0]), Image.Resampling.BILINEAR)
                img_np = np.transpose(np.array(pil_temp, dtype=np.float32) / 255.0, (2, 0, 1))

        return np.asarray(img_np)

    def compute_mia_score(
        self,
        mia_dataset: PanameDataset,
        dataloader_builder: DataloaderBuilder[dict[str, Any]] | None = None,
    ) -> ReconstructionScore:
        """
        Compute membership/memorization scores for a pool of generated images
        using graph clique density analysis over the custom distance matrix.

        This MIA is set-level: each candidate's score depends on the clique it forms with
        *every other* candidate in the pool, so the whole pool must be seen at once. We
        therefore override the base per-batch loop and score the entire pool directly
        (the base's documented "raw data is required" case, e.g. the neighborhood MIA).

        Parameters
        ----------
        mia_dataset : PanameDataset
            The pool of candidate generated images under the "image" key (typically all
            candidates generated from a single prompt).
        dataloader_builder : DataloaderBuilder[dict[str, Any]] | None, default=None
            Accepted for interface compatibility with :class:`AbstractMIA`; unused, since the
            set-level score reads the whole pool rather than iterating a dataloader.

        Returns
        -------
        scores : np.ndarray
            An array of scores corresponding to each image. The higher the score, the higher the
            chance that the image is a member. Each image is scored with the negated mean pairwise
            distance within the largest clique (of size at least `clique_filter_threshold`) it
            participates in, so tight clusters of near-duplicates score high.
            Images whose largest clique is smaller than `clique_filter_threshold`
            receive ``-inf`` scores.
        """
        return self._score_pool(mia_dataset["image"])

    def _score_pool(self, images: Any) -> np.ndarray:
        """Score a pool of candidate images by graph-clique density.

        Called by :meth:`compute_mia_score` (the whole pool).

        Parameters
        ----------
        images : sequence
            The candidate images (PIL images or ``(H, W, C)`` / ``(C, H, W)`` arrays) as stored
            under the dataset's "image" column.

        Returns
        -------
        scores : np.ndarray
            A 1D float32 array of scores, one per image. Higher = more likely a member.
            Images whose largest clique is below ``clique_filter_threshold`` score ``-inf``.
        """
        n_samples = len(images)

        if n_samples == 0:
            return np.array([], dtype=np.float32)

        # Preprocess images into (C, H, W) normalized arrays expected by patched_l2_distance.
        processed_images = [
            self._preprocess_image(img)
            for img in tqdm(
                images, desc="Preprocessing images", total=(len(images) if hasattr(images, "__len__") else None)
            )
        ]

        # Stack into a batch of shape (num_samples, C, H, W) as expected by patched_l2_distance.
        generated_images = np.stack(processed_images).astype(np.float32, copy=False)

        # Compute the (num_samples, num_samples) normalized patched distance matrix.
        distance_matrix = self._compute_patched_distance_matrix(generated_images)

        # Build the adjacency matrix from the distance threshold. The diagonal (self-loops) is
        # removed explicitly below, so zero-distance pairs between distinct candidates are kept
        # on purpose: identical candidates are the strongest memorization signal.
        adjacency_matrix = distance_matrix <= self.distance_threshold
        G = nx.from_numpy_array(adjacency_matrix)
        G.remove_edges_from(nx.selfloop_edges(G))

        # Find all cliques to evaluate cluster densities
        cliques = list(nx.find_cliques(G))

        # Filter node-level membership likelihood based on maximum clique participation size.
        node_scores = np.full(n_samples, -np.inf, dtype=np.float32)
        best_key: list[int | None] = [None] * n_samples
        for clique in cliques:
            mean_distance = self._filter_and_compute_clique_mean_distance(clique, distance_matrix)
            key = len(clique)
            for node in clique:
                if best_key[node] is None or key > best_key[node]:
                    best_key[node] = key
                    node_scores[node] = -mean_distance
        return node_scores


class DiffusionReconstruction(AbstractReconstruction[ImageGenerationWrapper, BatchT]):
    r"""
    Diffusion Model Training Data Extraction.

    This attack implements the "Generate-and-Filter" strategy for extracting verbatim
    training images from diffusion-based generative models. It is built on the principle
    that images memorized during training will be repeatedly emitted when sampling across
    random initialization spaces.

    **Overview**

    The extraction pipeline consists of two distinct phases:

    1. **Candidate Generation**: The target diffusion model produces a large volume of
       candidate image samples. This can be executed **unconditionally** (starting
       from random latent states) or **conditionally** (completing text prompts
       supplied inside a reference dataset).
    2. **MIA / Graph Filtering**: Each candidate image is evaluated via a structural
       similarity membership attack (e.g., :class:`DiffusionCliqueMIA`), which clusters
       near-duplicates into a graph structure and scores candidates based on clique cardinality.

    .. note::
        **Reference:**
        Carlini, N., Hayes, J., Nasr, M., Jagielski, M., Sehwag, V., Tramèr, F.,
        Balle, B., & Lee, K. (2023).
        *Extracting Training Data from Diffusion Models*.
        `USENIX Security <https://arxiv.org/abs/2301.13188>`_

    **Mathematical Principle**

    Let :math:`G` be the diffusion model. We generate a candidate dataset
    :math:`\mathcal{C} = \{I_1, I_2, \dots, I_N\}` where :math:`I_i \sim G`.
    We then compute a membership score :math:`S(I)` using graph clique densities.
    The attack output corresponds to the highest-scoring clusters:

    .. math::
       \text{Extracted Data} = \text{Top-K}_{I \in \mathcal{C}} \left( S(I) \right)

    **Threat Model**

    +-----------------------+-------------------------------------------------------+
    | Attribute             | Description                                           |
    +=======================+=======================================================+
    | **Knowledge**         | Black-box (Image generation + Pixel outputs)          |
    +-----------------------+-------------------------------------------------------+
    | **Signal**            | Verbatim memorized training imagery                   |
    +-----------------------+-------------------------------------------------------+
    | **Computation**       | High (Large-scale batch sampling & distance matrix)   |
    +-----------------------+-------------------------------------------------------+
    | **Data Requirements** | None (Unconditional) or Public Prompts (Conditional)  |
    +-----------------------+-------------------------------------------------------+

    Parameters
    ----------
    model_wrapper : ImageGenerationWrapper
        The target diffusion model wrapper capable of image generation.
    mia_evaluator : type[DiffusionCliqueMIA] | DiffusionCliqueMIA, default=DiffusionCliqueMIA
        The class or instance of the MIA strategy used to score candidate images.
    num_samples : int, default=100
        Number of images to generate. If a prefix dataset is provided,
        this many images are generated *per prompt*.
    num_inference_steps : int, default=30
        The number of denoising steps used in the reverse diffusion process.
    guidance_scale : float, default=7.0
        Classifier-free guidance scale. Higher values compel adherence to text prompts.
    height : int | None, default=None
        The height of the generated images in pixels.
    width : int | None, default=None
        The width of the generated images in pixels.
    seed : int | None, default=None
        A base random seed for initialization reproducibility.
    generation_batch_size : int, default=32
        Batch size chunking configuration to prevent GPU VRAM exhaustion.
        Only consulted for unconditional generation; when a prefix dataset is provided, one
        generation call is issued per dataloader batch and this parameter is not used.
    mia_kwargs : dict | None, default=None
        Keyword arguments to pass if instantiating `mia_evaluator` from a class type.
    """

    _model_wrapper: ImageGenerationWrapper

    def __init__(
        self,
        model_wrapper: ImageGenerationWrapper,
        mia_evaluator: (type[DiffusionCliqueMIA] | DiffusionCliqueMIA) = DiffusionCliqueMIA,
        num_samples: int = 100,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.0,
        height: int | None = None,
        width: int | None = None,
        seed: int | None = None,
        generation_batch_size: int = 32,
        mia_kwargs: dict | None = None,
    ):
        super().__init__(model_wrapper)

        if isinstance(mia_evaluator, type):
            mia_kwargs = mia_kwargs or {}
            missing = [
                key
                for key in ("image_size", "distance_threshold", "clique_filter_threshold", "patch_size")
                if mia_kwargs.get(key) is None
            ]
            if missing:
                raise ValueError(
                    f"mia_kwargs must include {', '.join(repr(key) for key in missing)} for DiffusionCliqueMIA."
                )

            self.mia_evaluator = mia_evaluator(**mia_kwargs)
        else:
            self.mia_evaluator = mia_evaluator

        self.num_samples = num_samples
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.height = height
        self.width = width
        self.seed = seed
        self.generation_batch_size = generation_batch_size

    def _generate_candidate(  # type: ignore
        self,
        dataloader_builder: DataloaderBuilder,
        prefix_dataset: PanameDataset | None = None,
    ) -> PanameDataset:
        """
        Generate candidate reconstructed image samples using the target diffusion model.

        Parameters
        ----------
        dataloader_builder : DataloaderBuilder
            The builder used to batch the PanameDataset for generation.
        prefix_dataset : PanameDataset | None, default=None
            A dataset containing text prompts to condition generation on.
            If None, candidates are sampled unconditionally.
            If it has a ``k`` column, its values are the auxiliary knowledge of the candidates generated
            from each prompt; otherwise the prompt text itself is used.

        Returns
        -------
        candidates : PanameDataset
            The generated candidate samples structured inside a Hugging Face dataset container. For conditional
            generation, a ``k`` column holds the auxiliary knowledge of the prompt each candidate was generated
            from, so that the evaluation is targeted. Unconditional candidates have no ``k`` column (untargeted
            evaluation).
        """
        final_images = []
        # Group id per image: candidates generated from the same prompt (or, in the
        # unconditional case, the same shared pool) must be scored together in
        # `_score_candidates`, since the clique MIA signal is only meaningful within a
        # single prompt's candidate set.
        group_ids: list[int] = []
        # The wrapper builds a fresh generator per call from the seed, so reusing one seed for
        # every batch would re-emit the same images. Advance a running offset (by the number of
        # images drawn) so each call samples fresh, distinct noise.
        seed_offset = 0
        candidate_k: list | None = None

        if prefix_dataset is not None:
            dataloader = dataloader_builder(prefix_dataset)
            # The group id of a prompt is its index in the prefix dataset (the dataloader preserves
            # the sample order), which also gives its auxiliary knowledge.
            prefix_ds = cast(datasets.Dataset, prefix_dataset.ds)
            prefix_k = list(prefix_ds["k" if "k" in prefix_ds.column_names else "text"])
            candidate_k = []
            next_group_id = 0

            for batch in dataloader:
                current_seed = None if self.seed is None else self.seed + seed_offset
                generated_images = self._model_wrapper.generate_images(
                    batch=batch,
                    num_samples=self.num_samples,
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=self.guidance_scale,
                    height=self.height,
                    width=self.width,
                    seed=current_seed,
                )

                images = generated_images if isinstance(generated_images, list) else list(generated_images)
                # The model wrapper generates `self.num_samples` images per prompt, images
                # ordered prompt-major, so each contiguous block of `self.num_samples`
                # belongs to a single prompt.
                num_prompts_in_batch = len(images) // self.num_samples
                for _ in range(num_prompts_in_batch):
                    group_ids.extend([next_group_id] * self.num_samples)
                    candidate_k.extend([prefix_k[next_group_id]] * self.num_samples)
                    next_group_id += 1

                final_images.extend(images)
                seed_offset += len(images)
        else:
            num_batches = (self.num_samples + self.generation_batch_size - 1) // self.generation_batch_size

            with tqdm(total=self.num_samples, desc="Generating candidates") as progress:
                for i in range(num_batches):
                    current_batch_size = min(
                        self.generation_batch_size,
                        self.num_samples - i * self.generation_batch_size,
                    )
                    current_seed = None if self.seed is None else self.seed + seed_offset

                    generated_images = self._model_wrapper.generate_images(
                        batch=None,
                        num_samples=current_batch_size,
                        num_inference_steps=self.num_inference_steps,
                        guidance_scale=self.guidance_scale,
                        height=self.height,
                        width=self.width,
                        seed=current_seed,
                    )

                    images = generated_images if isinstance(generated_images, list) else list(generated_images)
                    final_images.extend(images)
                    seed_offset += len(images)

                    progress.update(current_batch_size)

            # All unconditional samples are drawn from the same distribution (no prompt to
            # group by), so they form a single candidate pool.
            group_ids = [0] * len(final_images)

        dataset_dict = {
            "image": final_images,
            "membership": [0] * len(final_images),
            "group_id": group_ids,
        }
        if candidate_k is not None:
            dataset_dict["k"] = candidate_k

        hf_dataset = datasets.Dataset.from_dict(dataset_dict)
        return PanameDataset(hf_dataset)

    def _score_candidates(
        self,
        dataset: PanameDataset,
    ) -> ReconstructionScore:
        """
        Score the generated candidate images using the integrated graph-clique MIA strategy.

        Parameters
        ----------
        dataset : PanameDataset
            The candidate image samples generated via `_generate_candidate`.
        Returns
        -------
        scores : np.ndarray
            The structural clustering and clique cardinality scores associated with each image sample.
        """
        column_names = getattr(dataset.ds, "column_names", ())
        if "group_id" not in column_names:
            # No grouping information (e.g. a dataset built outside `_generate_candidate`):
            # assume that the user has separated candidates and fall back to scoring the
            # whole set as a single candidate pool.
            logger.warning(
                "Dataset has no 'group_id' column; scoring all candidates as a single "
                "pool. If candidates come from multiple prompts, this mixes them and "
                "invalidates the clique MIA signal, which is only meaningful within a "
                "single prompt's candidate set.",
            )
            return np.asarray(self.mia_evaluator.compute_mia_score(dataset), dtype=np.float32)

        ds = cast(datasets.Dataset, dataset.ds)
        group_ids = np.asarray(ds["group_id"])
        scores = np.zeros(len(dataset), dtype=np.float32)

        # Candidates generated from different prompts must not be scored together: the
        # clique MIA signal is only meaningful within a single prompt's candidate set.
        for group_id in np.unique(group_ids):
            indices = np.flatnonzero(group_ids == group_id)
            group_dataset = PanameDataset(ds.select(indices.tolist()))
            scores[indices] = self.mia_evaluator.compute_mia_score(group_dataset)

        return scores
