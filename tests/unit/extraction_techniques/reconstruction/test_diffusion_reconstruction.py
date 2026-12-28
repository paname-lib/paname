# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Unit tests for the diffusion model reconstruction technique."""

import logging
from typing import Any

import datasets
import networkx as nx
import numpy as np
import pytest
from PIL import Image

from paname.extraction_techniques.mia.base import AbstractMIA
from paname.extraction_techniques.reconstruction.diffusion_clique import (
    DiffusionCliqueMIA,
    DiffusionCliqueReconstruction,
)
from paname.io.dataset import DataLoader, PanameDataset
from paname.metrics.reconstruction import ReconstructionResult
from paname.reporting.report import generate_reconstruction_report
from paname.signal_extraction.model_wrappers.base import ModelWrapperBase
from tests.unit.reconstruction_data import gray_image, image_dataloader_builder, image_dataset, image_distance


class FakeDiffusionWrapper(ModelWrapperBase):
    """Minimal stand-in for an ``ImageGenerationWrapper`` emitting fixed images.

    Mirrors the wrapper semantics: when a prompt batch is provided,
    ``num_samples`` images are generated *per prompt*; otherwise ``num_samples``
    images are generated unconditionally.
    """

    def __init__(self, gallery: list[Image.Image]):
        self._gallery = gallery
        self.calls: list[dict[str, Any]] = []

    def generate_images(
        self,
        batch: dict | None,
        num_samples: int,
        num_inference_steps: int,
        guidance_scale: float,
        height: int | None,
        width: int | None,
        seed: int | None,
    ) -> list[Image.Image]:
        self.calls.append(
            {
                "batch": batch,
                "num_samples": num_samples,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "height": height,
                "width": width,
                "seed": seed,
            }
        )
        n_prompts = len(batch["text"]) if batch is not None else 1
        n_images = num_samples * n_prompts
        return [self._gallery[i % len(self._gallery)] for i in range(n_images)]


def _make_image(rng: np.random.Generator, size: int = 8) -> Image.Image:
    """Return a random RGB PIL image with pixel values in [0, 1]."""
    arr = rng.random((size, size, 3), dtype=np.float32)
    return Image.fromarray((arr * 255).astype(np.uint8))


DEFAULT_MIA_KWARGS: dict[str, Any] = {
    "image_size": (32, 32),
    "distance_threshold": 0.1,
    "clique_filter_threshold": 2,
    "patch_size": 32,
}


def _unused_dataloader_builder(dataset: PanameDataset) -> list[Any]:
    """Dummy builder: the paths under test never iterate the produced dataloader."""
    del dataset
    return []


@pytest.fixture(name="dummy_dataloader_builder")
def dummy_dataloader_builder_fixture():
    """Returns a deterministic dataloader builder (PyTorch)."""

    def _build(dataset: PanameDataset) -> DataLoader:
        def collate(batch: Any) -> dict[str, np.ndarray]:
            return {"text": np.array([item["text"] for item in batch])}

        return DataLoader(
            dataset.ds,  # type: ignore
            batch_size=2,
            shuffle=False,
            drop_last=False,
            collate_fn=collate,
        )

    return _build


def test_generate_candidate_chunks_over_generation_batch_size(dummy_dataloader_builder):
    """No wrapper call generates more than generation_batch_size images in total."""
    rng = np.random.default_rng(0)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    attack = DiffusionCliqueReconstruction(
        wrapper, num_samples=4, generation_batch_size=2, mia_kwargs=DEFAULT_MIA_KWARGS
    )
    prefix_dataset = PanameDataset(datasets.Dataset.from_dict({"text": ["a cat", "a dog"], "membership": [0, 0]}))

    candidates = attack._generate_candidate(dataloader_builder=dummy_dataloader_builder, prefix_dataset=prefix_dataset)

    assert len(candidates) == 8
    assert len(candidates["image"]) == 8
    assert (np.asarray(candidates["membership"]) == 0).all()
    # 4 samples per prompt x 2 prompts, capped at 2 images per wrapper call
    assert [call["num_samples"] for call in wrapper.calls] == [1, 1, 1, 1]
    assert all(call["num_samples"] * len(call["batch"]["text"]) == 2 for call in wrapper.calls)
    assert all(call["batch"] is not None for call in wrapper.calls)
    assert all(call["num_inference_steps"] == attack.num_inference_steps for call in wrapper.calls)
    assert all(call["guidance_scale"] == attack.guidance_scale for call in wrapper.calls)


def test_generate_candidate_uses_distinct_seeds(dummy_dataloader_builder):
    """Each generation batch is seeded distinctly so a fixed base seed does not collapse candidates."""
    rng = np.random.default_rng(5)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    attack = DiffusionCliqueReconstruction(
        wrapper, num_samples=4, generation_batch_size=2, seed=42, mia_kwargs=DEFAULT_MIA_KWARGS
    )
    prefix_dataset = PanameDataset(datasets.Dataset.from_dict({"text": ["a cat"], "membership": [0]}))

    attack._generate_candidate(dataloader_builder=dummy_dataloader_builder, prefix_dataset=prefix_dataset)

    seeds = [call["seed"] for call in wrapper.calls]
    assert all(seed is not None for seed in seeds)
    # Reusing the base seed for every batch would make them all equal (and the same images).
    assert len(set(seeds)) == len(seeds)
    assert seeds[0] == 42


def test_generate_candidate_conditional(dummy_dataloader_builder):
    """Conditional generation produces num_samples images per prompt."""
    rng = np.random.default_rng(1)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    attack = DiffusionCliqueReconstruction(wrapper, num_samples=3, mia_kwargs=DEFAULT_MIA_KWARGS)
    prefix_dataset = PanameDataset(datasets.Dataset.from_dict({"text": ["a cat", "a dog"], "membership": [0, 0]}))

    candidates = attack._generate_candidate(dataloader_builder=dummy_dataloader_builder, prefix_dataset=prefix_dataset)

    # 2 prompts x 3 samples per prompt
    assert len(candidates) == 6
    assert all(call["batch"] is not None for call in wrapper.calls)
    assert sum(call["num_samples"] * len(call["batch"]["text"]) for call in wrapper.calls) == 6
    # Each prompt's samples are pooled under a distinct, contiguous group id.
    assert list(candidates["group_id"]) == [0, 0, 0, 1, 1, 1]


def test_generate_candidate_conditional_k_defaults_to_prompt(dummy_dataloader_builder):
    """Without a k column in the prompts, each candidate's k is the prompt it was generated from."""
    rng = np.random.default_rng(1)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    attack = DiffusionCliqueReconstruction(wrapper, num_samples=2, mia_kwargs=DEFAULT_MIA_KWARGS)
    prompts = ["a cat", "a dog", "a bird"]  # 3 prompts over batches of 2: k must follow across batches
    prefix_dataset = PanameDataset(datasets.Dataset.from_dict({"text": prompts, "membership": [0, 0, 0]}))

    candidates = attack._generate_candidate(dataloader_builder=dummy_dataloader_builder, prefix_dataset=prefix_dataset)

    assert list(candidates["k"]) == ["a cat", "a cat", "a dog", "a dog", "a bird", "a bird"]
    assert list(candidates["group_id"]) == [0, 0, 1, 1, 2, 2]


def test_generate_candidate_conditional_k_from_prompt_dataset(dummy_dataloader_builder):
    """A k column in the prompts is propagated to the candidates generated from each prompt."""
    rng = np.random.default_rng(1)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    attack = DiffusionCliqueReconstruction(wrapper, num_samples=2, mia_kwargs=DEFAULT_MIA_KWARGS)
    prefix_dataset = PanameDataset(
        datasets.Dataset.from_dict({"text": ["a cat", "a dog"], "k": ["id_7", "id_3"], "membership": [0, 0]})
    )

    candidates = attack._generate_candidate(dataloader_builder=dummy_dataloader_builder, prefix_dataset=prefix_dataset)

    assert list(candidates["k"]) == ["id_7", "id_7", "id_3", "id_3"]


def test_reconstruct_end_to_end(dummy_dataloader_builder):
    """reconstruct() runs the full generate + score pipeline and returns (dataset, scores)."""
    rng = np.random.default_rng(3)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng), _make_image(rng)])
    attack = DiffusionCliqueReconstruction(
        wrapper, num_samples=4, generation_batch_size=2, mia_kwargs=DEFAULT_MIA_KWARGS
    )
    prefix_dataset = PanameDataset(datasets.Dataset.from_dict({"text": ["a cat"], "membership": [0]}))

    candidates, scores = attack.reconstruct(dataloader_builder=dummy_dataloader_builder, prefix_dataset=prefix_dataset)

    assert isinstance(candidates, PanameDataset)
    assert len(candidates) == 4
    assert scores.shape == (4,)
    assert scores.dtype == np.float32


def test_clique_mia_scores_near_duplicates():
    """Near-duplicate images land in a larger clique than isolated images."""
    rng = np.random.default_rng(42)
    img_a = _make_image(rng)
    # Near duplicate of img_a: perturb a single pixel slightly
    img_b_arr = np.array(img_a).copy()
    img_b_arr[0, 0] = (img_b_arr[0, 0] + 1).astype(np.uint8)
    img_b = Image.fromarray(img_b_arr)
    img_c = _make_image(rng)  # isolated random image

    ds = PanameDataset(datasets.Dataset.from_dict({"image": [img_a, img_b, img_c], "membership": [0, 0, 0]}))

    scores = DiffusionCliqueMIA(**DEFAULT_MIA_KWARGS).compute_mia_score(ds)

    assert scores.shape == (3,)
    assert scores.dtype == np.float32
    # The near-duplicate pair shares a clique (low mean distance); the isolated image
    # is below the clique filter threshold and is scored -inf.
    assert scores[0] == pytest.approx(scores[1])
    assert scores[2] == -np.inf
    assert scores[0] > scores[2]


def test_clique_mia_scores_exact_duplicates():
    """Two identical (zero-distance) images form a clique rather than scoring as isolated."""
    rng = np.random.default_rng(7)
    img_a = _make_image(rng)
    img_b = img_a.copy()  # byte-identical -> distance exactly 0
    img_c = _make_image(rng)  # isolated random image

    ds = PanameDataset(datasets.Dataset.from_dict({"image": [img_a, img_b, img_c], "membership": [0, 0, 0]}))

    scores = DiffusionCliqueMIA(**DEFAULT_MIA_KWARGS).compute_mia_score(ds)

    assert scores.shape == (3,)
    # The identical pair shares a size-2 clique with zero mean distance (score ~0); the
    # isolated image is below the clique filter threshold and is scored -inf.
    assert scores[0] == pytest.approx(0.0)
    assert scores[0] == pytest.approx(scores[1])
    assert scores[2] == -np.inf


def test_clique_mia_filter_black_images_is_opt_in():
    """A fully black image is excluded from the graph only when filter_black_images is set."""
    black = Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8))
    near_black = np.zeros((8, 8, 3), dtype=np.uint8)
    near_black[0, 0, 0] = 1  # near duplicate of black, but not fully black
    ds = PanameDataset(
        datasets.Dataset.from_dict({"image": [black, Image.fromarray(near_black)], "membership": [0, 0]})
    )

    # Default: legitimately dark images are scored like any other (the pair forms a clique).
    scores = DiffusionCliqueMIA(**DEFAULT_MIA_KWARGS).compute_mia_score(ds)
    assert np.isfinite(scores).all()

    # Opt-in: the fully black image is dropped as a safety-checker replacement, leaving a
    # single valid image, so the whole pool scores -inf.
    filtered = DiffusionCliqueMIA(**{**DEFAULT_MIA_KWARGS, "filter_black_images": True}).compute_mia_score(ds)
    assert (filtered == -np.inf).all()


def test_clique_mia_accepts_numpy_images():
    """numpy (H, W, C) images in [0, 255] are rescaled, transposed and scored like PIL images."""
    rng = np.random.default_rng(9)
    arr_a = rng.random((8, 8, 3), dtype=np.float32) * 255.0
    arr_b = arr_a.copy()
    arr_b[0, 0, 0] += 1.0  # near duplicate: perturb a single value slightly
    arr_c = rng.random((8, 8, 3), dtype=np.float32) * 255.0

    hf_dataset = datasets.Dataset.from_dict({"image": [arr_a, arr_b, arr_c], "membership": [0, 0, 0]})
    hf_dataset.set_format("numpy")  # make dataset["image"] yield ndarrays (exercises the ndarray branch)
    ds = PanameDataset(hf_dataset)

    scores = DiffusionCliqueMIA(**DEFAULT_MIA_KWARGS).compute_mia_score(ds)

    assert scores.shape == (3,)
    assert scores.dtype == np.float32
    # The near-duplicate pair shares a clique (low mean distance); the isolated image
    # is below the clique filter threshold and is scored -inf.
    assert scores[0] == pytest.approx(scores[1])
    assert scores[2] == -np.inf
    assert scores[0] > scores[2]


def test_clique_mia_empty_dataset():
    """An empty candidate set short-circuits to an empty score array."""
    ds = PanameDataset(datasets.Dataset.from_dict({"image": [], "membership": []}))

    scores = DiffusionCliqueMIA(**DEFAULT_MIA_KWARGS).compute_mia_score(ds)

    assert scores.shape == (0,)
    assert scores.dtype == np.float32


def test_clique_mia_is_abstract_mia():
    """DiffusionCliqueMIA is a real (wrapper-less) AbstractMIA that needs no fitting."""
    mia = DiffusionCliqueMIA(**DEFAULT_MIA_KWARGS)

    assert isinstance(mia, AbstractMIA)
    assert mia.requires_fitting is False
    # Wrapper-less MIA: the clique signal uses no target model, so the wrapper is None.
    assert mia._model_wrapper is None


def test_clique_mia_fit_mia_is_noop():
    """fit_mia is a no-op and does not raise for the clique MIA."""
    mia = DiffusionCliqueMIA(**DEFAULT_MIA_KWARGS)
    ds = PanameDataset(datasets.Dataset.from_dict({"image": [], "membership": []}))

    mia.fit_mia(ds, _unused_dataloader_builder)  # should not raise


def test_compute_batch_mia_score_scores_given_images_as_one_pool():
    """compute_batch_mia_score is a standalone pool-level primitive: it scores its input as one pool."""
    rng = np.random.default_rng(28)
    img_a = _make_image(rng)
    img_b_arr = np.array(img_a).copy()
    img_b_arr[0, 0] = (img_b_arr[0, 0] + 1).astype(np.uint8)
    img_b = Image.fromarray(img_b_arr)
    img_c = _make_image(rng)  # isolated random image

    mia = DiffusionCliqueMIA(**DEFAULT_MIA_KWARGS)
    ds = PanameDataset(datasets.Dataset.from_dict({"image": [img_a, img_b, img_c], "membership": [0, 0, 0]}))

    scores = mia.compute_batch_mia_score({"image": [img_a, img_b, img_c]})

    # Same pool-level semantics as compute_mia_score over the same pool.
    np.testing.assert_array_equal(scores, np.asarray(mia.compute_mia_score(ds), dtype=np.float32))
    # The near-duplicate pair shares a finite score; the isolated image scores -inf.
    assert np.isfinite(scores[0]) and scores[0] == pytest.approx(scores[1])
    assert scores[2] == -np.inf


def test_preprocess_image_resizes_to_image_size_without_transpose():
    """_preprocess_image resizes to image_size (h, w) without swapping the spatial axes."""
    rng = np.random.default_rng(11)
    mia = DiffusionCliqueMIA(**{**DEFAULT_MIA_KWARGS, "image_size": (16, 32), "patch_size": 16})

    out = mia._preprocess_image(_make_image(rng))  # 8x8 PIL input

    # (C, h, w) = (3, 16, 32); the buggy (w, h) resize would yield (3, 32, 16).
    assert out.shape == (3, 16, 32)
    assert out.dtype == np.float32


def test_clique_mia_rejects_missing_patch_size():
    """patch_size is required: there is no whole-image fallback."""
    with pytest.raises(ValueError, match="patch_size must be provided"):
        DiffusionCliqueMIA(**{**DEFAULT_MIA_KWARGS, "patch_size": None})


def test_clique_mia_rejects_incompatible_patch_size():
    """patch_size must divide both dimensions of image_size; error guides the user to resize."""
    with pytest.raises(ValueError) as exc_info:
        DiffusionCliqueMIA(**{**DEFAULT_MIA_KWARGS, "patch_size": 128})
    assert "divisible by patch_size" in str(exc_info.value)
    assert "resized to image_size" in str(exc_info.value)


def test_generate_candidate_conditional_group_ids_continue_across_batches(dummy_dataloader_builder):
    """Group ids keep incrementing across dataloader batches in conditional generation."""
    rng = np.random.default_rng(2)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    attack = DiffusionCliqueReconstruction(wrapper, num_samples=3, mia_kwargs=DEFAULT_MIA_KWARGS)
    prefix_dataset = PanameDataset(
        datasets.Dataset.from_dict({"text": ["p0", "p1", "p2", "p3", "p4"], "membership": [0] * 5})
    )

    candidates = attack._generate_candidate(dataloader_builder=dummy_dataloader_builder, prefix_dataset=prefix_dataset)

    # batch_size=2 -> batches of 2, 2, 1 prompts; ids must not reset between batches.
    assert len(candidates) == 15
    assert list(candidates["group_id"]) == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]


def test_generate_candidate_conditional_uses_distinct_seeds(dummy_dataloader_builder):
    """Conditional generation advances the seed offset by the number of images drawn."""
    rng = np.random.default_rng(6)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    attack = DiffusionCliqueReconstruction(wrapper, num_samples=3, seed=42, mia_kwargs=DEFAULT_MIA_KWARGS)
    prefix_dataset = PanameDataset(
        datasets.Dataset.from_dict({"text": ["p0", "p1", "p2", "p3"], "membership": [0] * 4})
    )

    attack._generate_candidate(dataloader_builder=dummy_dataloader_builder, prefix_dataset=prefix_dataset)

    # Batch 1 draws 2 prompts x 3 = 6 images (seed 42), batch 2 the remaining 2 x 3 (seed 48).
    seeds = [call["seed"] for call in wrapper.calls]
    assert seeds == [42, 48]


def test_generate_candidate_trailing_partial_batch():
    """The last chunk is smaller than generation_batch_size when it does not divide."""
    rng = np.random.default_rng(8)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    attack = DiffusionCliqueReconstruction(
        wrapper, num_samples=5, generation_batch_size=2, mia_kwargs=DEFAULT_MIA_KWARGS
    )

    def _builder(dataset: PanameDataset) -> DataLoader:
        # batch_size=1 so the declared batch size matches the single prompt actually batched.
        def collate(batch: Any) -> dict[str, np.ndarray]:
            return {"text": np.array([item["text"] for item in batch])}

        return DataLoader(dataset.ds, batch_size=1, shuffle=False, drop_last=False, collate_fn=collate)  # type: ignore

    prefix_dataset = PanameDataset(datasets.Dataset.from_dict({"text": ["a cat"], "membership": [0]}))

    candidates = attack._generate_candidate(dataloader_builder=_builder, prefix_dataset=prefix_dataset)

    assert len(candidates) == 5
    assert [call["num_samples"] for call in wrapper.calls] == [2, 2, 1]


def test_reconstruction_rejects_nonpositive_generation_batch_size():
    """generation_batch_size must be a positive integer, like num_samples."""
    rng = np.random.default_rng(29)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])

    with pytest.raises(ValueError, match="generation_batch_size"):
        DiffusionCliqueReconstruction(wrapper, generation_batch_size=0, mia_kwargs=DEFAULT_MIA_KWARGS)


def test_generate_candidate_rejects_batch_wider_than_generation_batch_size():
    """A dataloader batch with more prompts than generation_batch_size fails before generating."""
    rng = np.random.default_rng(30)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])

    def _builder(dataset: PanameDataset) -> DataLoader:
        def collate(batch: Any) -> dict[str, np.ndarray]:
            return {"text": np.array([item["text"] for item in batch])}

        return DataLoader(dataset.ds, batch_size=4, shuffle=False, drop_last=False, collate_fn=collate)  # type: ignore

    attack = DiffusionCliqueReconstruction(
        wrapper, num_samples=2, generation_batch_size=2, mia_kwargs=DEFAULT_MIA_KWARGS
    )
    prefix_dataset = PanameDataset(
        datasets.Dataset.from_dict({"text": ["a", "b", "c", "d"], "membership": [0, 0, 0, 0]})
    )

    with pytest.raises(ValueError, match="generation_batch_size"):
        attack._generate_candidate(dataloader_builder=_builder, prefix_dataset=prefix_dataset)
    assert wrapper.calls == []  # fails fast: no wrapper call is made


def test_generate_candidate_rejects_empty_prefix_dataset():
    """An empty prefix dataset is rejected: the attack needs a prompt per candidate pool."""
    rng = np.random.default_rng(31)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    attack = DiffusionCliqueReconstruction(wrapper, mia_kwargs=DEFAULT_MIA_KWARGS)
    prefix_dataset = PanameDataset(datasets.Dataset.from_dict({"text": [], "membership": []}))

    with pytest.raises(ValueError, match="at least one prompt"):
        attack._generate_candidate(dataloader_builder=_unused_dataloader_builder, prefix_dataset=prefix_dataset)
    assert wrapper.calls == []  # fails fast: no wrapper call is made


def test_generate_candidate_rejects_blank_prompt():
    """Blank (whitespace-only or non-string) prompts are rejected, naming their index."""
    rng = np.random.default_rng(32)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    attack = DiffusionCliqueReconstruction(wrapper, mia_kwargs=DEFAULT_MIA_KWARGS)
    prefix_dataset = PanameDataset(
        datasets.Dataset.from_dict({"text": ["a cat", None, "   "], "membership": [0, 0, 0]})
    )

    with pytest.raises(ValueError, match="index: 1, 2"):
        attack._generate_candidate(dataloader_builder=_unused_dataloader_builder, prefix_dataset=prefix_dataset)
    assert wrapper.calls == []  # fails fast: no wrapper call is made


def test_generate_candidate_rejects_prefix_dataset_without_text_column():
    """A prefix dataset without a text column cannot drive generation, even if it has a k column."""
    rng = np.random.default_rng(33)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    attack = DiffusionCliqueReconstruction(wrapper, mia_kwargs=DEFAULT_MIA_KWARGS)
    prefix_dataset = PanameDataset(datasets.Dataset.from_dict({"k": ["id_0", "id_1"], "membership": [0, 0]}))

    with pytest.raises(ValueError, match="'text'"):
        attack._generate_candidate(dataloader_builder=_unused_dataloader_builder, prefix_dataset=prefix_dataset)
    assert wrapper.calls == []  # fails fast: no wrapper call is made


def test_generate_candidate_unknown_batch_size_stays_within_cap():
    """Without a dataloader batch_size, a one-image-per-prompt probe keeps every call within the cap."""
    wrapper = FakePromptedDiffusionWrapper({"p0": [gray_image(10)], "p1": [gray_image(128)], "p2": [gray_image(240)]})
    attack = DiffusionCliqueReconstruction(
        wrapper, num_samples=3, generation_batch_size=4, mia_kwargs=DEFAULT_MIA_KWARGS
    )

    def _builder(dataset: PanameDataset) -> list[dict[str, np.ndarray]]:
        # A plain list of batches: no batch_size attribute, so the prompt count is unknown.
        return [{"text": np.array(list(dataset.ds["text"]))}]

    prefix_dataset = PanameDataset(datasets.Dataset.from_dict({"text": ["p0", "p1", "p2"], "membership": [0, 0, 0]}))

    candidates = attack._generate_candidate(dataloader_builder=_builder, prefix_dataset=prefix_dataset)

    # 3 prompts x 3 images, cap 4: one image per prompt per call.
    assert [call["num_samples"] for call in wrapper.calls] == [1, 1, 1]
    assert all(call["num_samples"] * len(call["batch"]["text"]) <= 4 for call in wrapper.calls)
    assert list(candidates["group_id"]) == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert list(candidates["k"]) == ["p0", "p0", "p0", "p1", "p1", "p1", "p2", "p2", "p2"]
    # Each prompt's pool contains only its own gallery's images (prompt-major reassembly across chunks).
    images = [np.asarray(img.convert("RGB"), dtype=int) for img in candidates["image"]]
    expected_levels = [10, 10, 10, 128, 128, 128, 240, 240, 240]
    for img, level in zip(images, expected_levels, strict=True):
        assert abs(float(img.mean()) - level) <= 8


def test_generate_candidate_unknown_batch_size_above_cap_raises():
    """When the discovered prompt count exceeds generation_batch_size, a ValueError stops generation."""
    wrapper = FakePromptedDiffusionWrapper({f"p{i}": [gray_image(10 * (i + 1))] for i in range(5)})
    attack = DiffusionCliqueReconstruction(
        wrapper, num_samples=2, generation_batch_size=4, mia_kwargs=DEFAULT_MIA_KWARGS
    )

    def _builder(dataset: PanameDataset) -> list[dict[str, np.ndarray]]:
        return [{"text": np.array(list(dataset.ds["text"]))}]

    prefix_dataset = PanameDataset(
        datasets.Dataset.from_dict({"text": [f"p{i}" for i in range(5)], "membership": [0] * 5})
    )

    with pytest.raises(ValueError, match="generation_batch_size"):
        attack._generate_candidate(dataloader_builder=_builder, prefix_dataset=prefix_dataset)
    # Only the probe call ran before the cap violation was detected.
    assert [call["num_samples"] for call in wrapper.calls] == [1]


def test_score_candidates_without_group_id_warns_and_scores_pool(caplog):
    """A dataset without a group_id column falls back to a single pool with a warning."""
    rng = np.random.default_rng(13)
    gallery = [_make_image(rng) for _ in range(3)]
    wrapper = FakeDiffusionWrapper(gallery=gallery)
    mia = DiffusionCliqueMIA(**DEFAULT_MIA_KWARGS)
    attack = DiffusionCliqueReconstruction(wrapper, mia)

    ds = PanameDataset(datasets.Dataset.from_dict({"image": gallery, "membership": [0, 0, 0]}))

    with caplog.at_level(logging.WARNING):
        scores = attack._score_candidates(ds)
    assert "no 'group_id' column" in caplog.text

    np.testing.assert_array_equal(scores, np.asarray(mia.compute_mia_score(ds), dtype=np.float32))


def test_clique_mia_rejects_early_exiting_threshold_below_distance_threshold():
    """Early exiting below the adjacency threshold could manufacture false edges."""
    with pytest.raises(ValueError, match="early_exiting_threshold"):
        DiffusionCliqueMIA(**{**DEFAULT_MIA_KWARGS, "early_exiting_threshold": 0.05})


def test_clique_mia_clique_filter_threshold_filters_medium_cliques():
    """Cliques smaller than clique_filter_threshold are not selected, even when above 2."""
    rng = np.random.default_rng(14)
    img_a = _make_image(rng)
    img_b_arr = np.array(img_a).copy()
    img_b_arr[0, 0] = (img_b_arr[0, 0] + 1).astype(np.uint8)
    img_b = Image.fromarray(img_b_arr)
    img_c = _make_image(rng)

    ds = PanameDataset(datasets.Dataset.from_dict({"image": [img_a, img_b, img_c], "membership": [0, 0, 0]}))

    scores = DiffusionCliqueMIA(**{**DEFAULT_MIA_KWARGS, "clique_filter_threshold": 3}).compute_mia_score(ds)

    # The largest cliques are size 2 (the near-duplicate pair) -> nothing is selected.
    assert (scores == -np.inf).all()


def test_clique_mia_clique_filter_threshold_three_scores_triangles():
    """With a threshold of 3, a size-3 clique is selected and all members share its score."""
    rng = np.random.default_rng(15)
    base = _make_image(rng)
    near1_arr = np.array(base).copy()
    near1_arr[0, 0] = (near1_arr[0, 0] + 1).astype(np.uint8)
    near2_arr = np.array(base).copy()
    near2_arr[7, 7] = (near2_arr[7, 7] + 1).astype(np.uint8)

    ds = PanameDataset(
        datasets.Dataset.from_dict(
            {"image": [base, Image.fromarray(near1_arr), Image.fromarray(near2_arr)], "membership": [0, 0, 0]}
        )
    )

    scores = DiffusionCliqueMIA(**{**DEFAULT_MIA_KWARGS, "clique_filter_threshold": 3}).compute_mia_score(ds)

    assert np.isfinite(scores).all()
    assert scores[0] == scores[1] == scores[2]


def test_clique_mia_clique_filter_threshold_one_floor_keeps_singletons_inf():
    """A threshold below 2 is floored to 2, so a single isolated image still scores -inf."""
    rng = np.random.default_rng(16)
    ds = PanameDataset(datasets.Dataset.from_dict({"image": [_make_image(rng)], "membership": [0]}))

    scores = DiffusionCliqueMIA(**{**DEFAULT_MIA_KWARGS, "clique_filter_threshold": 1}).compute_mia_score(ds)

    assert scores[0] == -np.inf


def test_reconstruction_default_mia_kwargs_rejected_with_valueerror():
    """Instantiating the default DiffusionCliqueMIA without mia_kwargs raises ValueError."""
    rng = np.random.default_rng(17)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])

    with pytest.raises(ValueError, match="mia_kwargs must include"):
        DiffusionCliqueReconstruction(wrapper)


def test_reconstruction_mia_kwargs_missing_key_names_it():
    """The ValueError names the specific missing mia_kwargs key."""
    rng = np.random.default_rng(18)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    kwargs = {k: v for k, v in DEFAULT_MIA_KWARGS.items() if k != "distance_threshold"}

    with pytest.raises(ValueError, match="distance_threshold"):
        DiffusionCliqueReconstruction(wrapper, mia_kwargs=kwargs)


def test_reconstruction_mia_kwargs_missing_patch_size_rejected():
    """patch_size is a required mia_kwarg; omitting it raises a ValueError naming the key."""
    rng = np.random.default_rng(20)
    wrapper = FakeDiffusionWrapper(gallery=[_make_image(rng)])
    kwargs = {k: v for k, v in DEFAULT_MIA_KWARGS.items() if k != "patch_size"}

    with pytest.raises(ValueError, match="patch_size"):
        DiffusionCliqueReconstruction(wrapper, mia_kwargs=kwargs)


def test_clique_mia_accepts_already_normalized_numpy_images():
    """numpy arrays already in [0, 1] are not rescaled again by /255."""
    rng = np.random.default_rng(19)
    arr_a = rng.random((8, 8, 3), dtype=np.float32)
    arr_b = arr_a.copy()
    arr_b[0, 0, 0] *= 0.9  # near duplicate: perturb a single value slightly
    arr_c = rng.random((8, 8, 3), dtype=np.float32)
    arrays = [arr_a, arr_b, arr_c]

    def _scores(image_arrays: list[np.ndarray]) -> np.ndarray:
        hf_dataset = datasets.Dataset.from_dict({"image": list(image_arrays), "membership": [0] * 3})
        hf_dataset.set_format("numpy")
        return DiffusionCliqueMIA(**DEFAULT_MIA_KWARGS).compute_mia_score(PanameDataset(hf_dataset))

    scores_01 = _scores(arrays)
    scores_255 = _scores([a * 255.0 for a in arrays])

    np.testing.assert_allclose(scores_01, scores_255, rtol=1e-5, atol=1e-6)


def test_clique_mia_clique_enumeration_errors_propagate(monkeypatch):
    """Clique enumeration failures must propagate instead of being silently swallowed."""
    rng = np.random.default_rng(21)
    # At least two non-black images, otherwise scoring short-circuits before clique enumeration.
    images = [_make_image(rng) for _ in range(2)]
    ds = PanameDataset(datasets.Dataset.from_dict({"image": images, "membership": [0, 0]}))

    def _raise(*args: Any, **kwargs: Any) -> Any:
        raise MemoryError("simulated clique enumeration failure")

    monkeypatch.setattr(nx, "find_cliques", _raise)

    with pytest.raises(MemoryError, match="simulated clique enumeration failure"):
        DiffusionCliqueMIA(**DEFAULT_MIA_KWARGS).compute_mia_score(ds)


class FakePromptedDiffusionWrapper(ModelWrapperBase):
    """Like FakeDiffusionWrapper but emits a prompt-specific gallery (prompt-major order)."""

    def __init__(self, gallery: dict[str, list[Image.Image]]):
        self._gallery = gallery
        self.calls: list[dict[str, Any]] = []

    def generate_images(
        self,
        batch: dict | None,
        num_samples: int,
        num_inference_steps: int,
        guidance_scale: float,
        height: int | None,
        width: int | None,
        seed: int | None,
    ) -> list[Image.Image]:
        assert batch is not None
        self.calls.append(
            {
                "batch": batch,
                "num_samples": num_samples,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "height": height,
                "width": width,
                "seed": seed,
            }
        )
        images: list[Image.Image] = []
        for prompt in batch["text"]:
            prompt_gallery = self._gallery[str(prompt)]
            images.extend(prompt_gallery[i % len(prompt_gallery)] for i in range(num_samples))
        return images


def test_reconstruct_conditional_scores_per_prompt(dummy_dataloader_builder):
    """reconstruct() scores each prompt's candidates in its own pool (end-to-end)."""
    rng = np.random.default_rng(23)
    mem_a = _make_image(rng)
    mem_b_arr = np.array(mem_a).copy()
    mem_b_arr[0, 0] = (mem_b_arr[0, 0] + 1).astype(np.uint8)
    mem_b = Image.fromarray(mem_b_arr)
    cat_gallery = [mem_a, mem_b, _make_image(rng), _make_image(rng)]
    dog_gallery = [_make_image(rng) for _ in range(4)]
    wrapper = FakePromptedDiffusionWrapper({"a cat": cat_gallery, "a dog": dog_gallery})
    attack = DiffusionCliqueReconstruction(wrapper, num_samples=4, mia_kwargs=DEFAULT_MIA_KWARGS)
    prefix_dataset = PanameDataset(datasets.Dataset.from_dict({"text": ["a cat", "a dog"], "membership": [0, 0]}))

    candidates, scores = attack.reconstruct(dataloader_builder=dummy_dataloader_builder, prefix_dataset=prefix_dataset)

    assert len(candidates) == 8
    assert scores.shape == (8,)
    # The "a cat" near-duplicate pair forms a size-2 clique with near-zero mean distance.
    assert np.isfinite(scores[0]) and np.isfinite(scores[1])
    assert scores[0] == pytest.approx(scores[1])
    assert abs(scores[0]) <= 0.1
    # Every other candidate is isolated -> -inf.
    assert (scores[2:] == -np.inf).all()


def test_conditional_attack_report_is_targeted(dummy_dataloader_builder, tmp_path):
    """The report of a prompt-conditioned extraction technique is targeted and decomposed per k (here, the prompt)."""
    # Each prompt yields a pair of near-duplicate images (a clique, hence finite scores)
    wrapper = FakePromptedDiffusionWrapper(
        {"a cat": [gray_image(0), gray_image(2)], "a dog": [gray_image(200), gray_image(202)]}
    )
    attack = DiffusionCliqueReconstruction(wrapper, num_samples=2, mia_kwargs=DEFAULT_MIA_KWARGS)
    prefix_dataset = PanameDataset(datasets.Dataset.from_dict({"text": ["a cat", "a dog"], "membership": [0, 0]}))
    candidates, scores = attack.reconstruct(dataloader_builder=dummy_dataloader_builder, prefix_dataset=prefix_dataset)
    # The level 200 image is a training sample of "a cat", not of "a dog": the candidates generated from
    # "a dog" do not count as successes (Precision), although Count,
    # which considers the candidates of any k, includes this sample
    targets = image_dataset([0, 200, 100], k=["a cat", "a cat", "a dog"])
    result = ReconstructionResult(
        ground_truth_dataset=targets,
        reconstructed_dataset=candidates,
        dataloader_builder=image_dataloader_builder,
        distance_fn=image_distance,
        threshold=0.1,
        scores=scores,
    )

    md_path = generate_reconstruction_report({"diffusion": result}, output_dir=tmp_path)
    content = md_path.read_text(encoding="utf-8")

    assert list(candidates["k"]) == ["a cat", "a cat", "a dog", "a dog"]
    assert result.success == [True, True, False, False]
    assert "| diffusion | 0.1 | True | 0.5 | 2 | 4 | 3 |" in content
    per_k = content.split("## Most vulnerable auxiliary knowledge")[1]
    assert "### diffusion" in per_k
    assert "| a cat | 1.0000 | 2 | 2 | 2 |" in per_k
    assert "| a dog | 0.0000 | 0 | 2 | 1 |" in per_k
    assert (tmp_path / "reconstruction_report_diffusion_per_k.png").is_file()
