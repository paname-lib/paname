# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Unit tests for the reconstruction report."""

import re

import datasets
import numpy as np
import pytest
import torch
from matplotlib.axes import Axes

from paname.io.dataset import PanameDataset
from paname.metrics.reconstruction import ReconstructionResult
from paname.reporting import report
from paname.reporting.lang import LEXICON
from paname.reporting.report import (
    _distance_histogram_edges,
    _format_metric,
    _markdown_cell,
    _retained_distance_and_score,
    _subsample,
    _tau_split_by_delta,
    _to_displayable_image,
    _to_displayable_images,
    generate_reconstruction_report,
)
from tests.unit.reconstruction_data import (
    IMAGE_CANDIDATE_LEVELS,
    IMAGE_TARGET_LEVELS,
    TEXT_CANDIDATE_K,
    TEXT_CANDIDATES,
    TEXT_SCORES,
    TEXT_TARGET_K,
    TEXT_TARGETS,
    TEXT_THRESHOLD,
    hamming_distance,
    make_image_result,
    make_text_result,
    text_dataloader_builder,
    text_dataset,
)


def pair_figures(output_dir):
    """Names of the representative pairs figures written in a directory."""

    return sorted(
        path.name
        for path in output_dir.glob("*.png")
        if not path.name.endswith(("_pr_tau.png", "_distance_hist.png", "_tau_split.png", "_per_k.png"))
    )


# Texts


def test_text_report_files(tmp_path):
    """The report writes the Markdown file and both figures, but no pair figure for texts."""

    md_path = generate_reconstruction_report({"text attack": make_text_result()}, output_dir=tmp_path)
    assert md_path == tmp_path / "reconstruction_report.md"
    assert (tmp_path / "reconstruction_report_pr_tau.png").is_file()
    assert (tmp_path / "reconstruction_report_distance_hist.png").is_file()
    assert (tmp_path / "reconstruction_report_tau_split.png").is_file()
    assert pair_figures(tmp_path) == []


def test_text_report_content(tmp_path):
    """Metrics, texts of the representative pairs and, at the end, the per-k decomposition are in the Markdown
    file."""

    md_path = generate_reconstruction_report(
        {"targeted": make_text_result(), "untargeted": make_text_result(targeted=False)}, output_dir=tmp_path
    )
    content = md_path.read_text(encoding="utf-8")

    assert (
        "| Extraction technique | Distance threshold δ | Targeted | Precision | Count | #Candidates | #Targets |"
        in content
    )
    assert "| targeted | 1 | True | 0.5 | 3 | 4 | 4 |" in content
    assert "| untargeted | 1 | False | 0.75 | 3 | 4 | 4 |" in content

    # Only the targeted extraction technique is decomposed per k, after the representative pairs
    assert content.index("## Representative pairs") < content.index("## Most vulnerable auxiliary knowledge")
    per_k = content.split("## Most vulnerable auxiliary knowledge")[1]
    assert "### targeted" in per_k
    assert "### untargeted" not in per_k
    assert "| p | 0.5000 | 2 | 2 | 2 |" in per_k
    assert "Count considers the targets of k matched by a candidate generated from any k" in per_k

    for description in LEXICON["en"].recon_pair_categories.values():
        assert description in content
    # Targeted extraction techniques show the k of each pair, untargeted ones do not
    assert "| Score (normalized) | k | Reconstructed text | Target text |" in content
    assert "| Score (normalized) | Reconstructed text | Target text |" in content
    assert "| 0 | 0 | 0.0000 | 1.0000 | p | abcd | abcd |" in content
    assert "| 0 | 0 | 0.0000 | 1.0000 | abcd | abcd |" in content


def test_text_report_escapes_and_truncates_texts(tmp_path):
    """Pipes and new lines are escaped, long texts are truncated."""

    long_text = "a|b\n" + "c" * 200
    target = text_dataset([long_text])
    candidate = text_dataset([long_text])
    result = ReconstructionResult(target, candidate, text_dataloader_builder, lambda a, b: np.zeros((1, 1)), 0.0, [1.0])
    content = generate_reconstruction_report({"attack": result}, output_dir=tmp_path).read_text(encoding="utf-8")

    # Truncation applies to the original text (80 characters, then "…"), before escaping
    assert "a\\|b " + "c" * 76 + "…" in content
    assert "c" * 77 not in content


def test_text_report_custom_text_column(tmp_path):
    """The text column can be renamed."""

    def renamed(dataset: PanameDataset) -> PanameDataset:
        return PanameDataset(dataset.ds.rename_column("text", "prompt"))  # type: ignore

    result = make_text_result()
    result.reconstructed_dataset = renamed(result.reconstructed_dataset)
    result.ground_truth_dataset = renamed(result.ground_truth_dataset)

    default = generate_reconstruction_report({"attack": result}, output_dir=tmp_path / "default")
    assert "Reconstructed text" not in default.read_text(encoding="utf-8")
    custom = generate_reconstruction_report({"attack": result}, output_dir=tmp_path / "custom", text_column="prompt")
    assert "| 0 | 0 | 0.0000 | 1.0000 | p | abcd | abcd |" in custom.read_text(encoding="utf-8")


# Images


def test_image_report_pair_figures(tmp_path):
    """One figure per non-empty category, named after the extraction technique (sanitized) and the category."""

    result = make_image_result()
    md_path = generate_reconstruction_report({"diffusion attack/v1": result}, output_dir=tmp_path, filename="report")
    content = md_path.read_text(encoding="utf-8")

    non_empty = [category for category, pairs in result.results["representative_pairs"].items() if pairs]
    expected = sorted(f"report_diffusion_attack_v1_{category}.png" for category in non_empty)
    assert pair_figures(tmp_path) == expected
    for figure in expected:
        assert f"]({figure})" in content
    assert "Reconstructed text" not in content


def test_image_report_empty_category(tmp_path):
    """A category without pairs writes no figure."""

    result = make_image_result()
    result.results["representative_pairs"]["around_2_threshold"] = []
    generate_reconstruction_report({"attack": result}, output_dir=tmp_path)

    assert "reconstruction_report_attack_around_2_threshold.png" not in pair_figures(tmp_path)
    assert "No such pair." in (tmp_path / "reconstruction_report.md").read_text(encoding="utf-8")


def test_image_report_custom_image_column(tmp_path):
    """The image column can be renamed; images stored as nested lists (HWC uint8) are supported."""

    def as_arrays(levels):
        images = [np.full((8, 8, 3), level, dtype=np.uint8).tolist() for level in levels]
        return PanameDataset(datasets.Dataset.from_dict({"picture": images, "membership": [0] * len(levels)}))

    result = make_image_result()
    result.reconstructed_dataset = as_arrays(IMAGE_CANDIDATE_LEVELS)
    result.ground_truth_dataset = as_arrays(IMAGE_TARGET_LEVELS)

    generate_reconstruction_report({"attack": result}, output_dir=tmp_path / "default")
    assert pair_figures(tmp_path / "default") == []
    generate_reconstruction_report({"attack": result}, output_dir=tmp_path / "custom", image_column="picture")
    assert pair_figures(tmp_path / "custom") != []


@pytest.mark.parametrize(
    ("image", "shape", "dtype"),
    [
        (np.zeros((3, 8, 6), dtype=np.float32), (8, 6, 3), np.float32),  # CHW
        (np.zeros((8, 6, 3), dtype=np.float32), (8, 6, 3), np.float32),  # HWC
        (np.zeros((1, 8, 6), dtype=np.float32), (8, 6), np.float32),  # single channel CHW
        (np.zeros((8, 6, 1), dtype=np.uint8), (8, 6), np.uint8),  # single channel HWC
        (torch.zeros(3, 8, 6), (8, 6, 3), np.float32),  # torch tensor
        (np.zeros((8, 6), dtype=np.int64), (8, 6), np.uint8),  # grayscale integers
    ],
)
def test_to_displayable_image_layouts(image, shape, dtype):
    """Images are converted to HW or HWC arrays."""

    array = _to_displayable_image(image)
    assert array.shape == shape
    assert array.dtype == dtype


def test_to_displayable_image_value_ranges():
    """Floats in [0, 255] are rescaled to [0, 1]; integers are clipped to [0, 255]."""

    assert _to_displayable_image(np.full((4, 4), 255.0)).max() == 1.0
    assert _to_displayable_image(np.full((4, 4), 0.5)).max() == 0.5
    assert _to_displayable_image(np.full((4, 4), 300)).max() == 255
    assert _to_displayable_image(np.full((4, 4), -5)).min() == 0


def test_report_with_different_metrics(tmp_path):
    """Extraction techniques with different metrics: the table shows the union, with "—" for missing values."""

    with_extra = make_text_result()
    with_extra.metrics["Extra"] = (1, 2)
    content = generate_reconstruction_report(
        {"plain": make_text_result(), "extra": with_extra}, output_dir=tmp_path
    ).read_text(encoding="utf-8")

    assert "| #Targets | Extra |" in content
    assert "| plain | 1 | True | 0.5 | 3 | 4 | 4 | — |" in content
    assert "| extra | 1 | True | 0.5 | 3 | 4 | 4 | (1, 2) |" in content


def test_report_all_candidates_filtered(tmp_path):
    """An extraction technique whose candidates are all filtered out still produces a report."""

    result = ReconstructionResult(
        text_dataset(TEXT_TARGETS),
        text_dataset(TEXT_CANDIDATES),
        text_dataloader_builder,
        hamming_distance,
        TEXT_THRESHOLD,
        [-np.inf] * len(TEXT_CANDIDATES),
    )
    content = generate_reconstruction_report({"attack": result}, output_dir=tmp_path).read_text(encoding="utf-8")
    assert "| attack | 1 | False | — | 0 | 0 | 4 |" in content
    assert "No such pair." in content


def test_text_report_distance_histogram_figure(tmp_path):
    """The distance histogram figure is written and referenced in a dedicated Markdown section."""

    md_path = generate_reconstruction_report({"attack": make_text_result()}, output_dir=tmp_path)
    content = md_path.read_text(encoding="utf-8")
    assert (tmp_path / "reconstruction_report_distance_hist.png").is_file()
    assert "## Distance to the closest eligible target" in content
    assert "mean of the normalized score (τ)" in content
    assert "![Distance to the closest eligible target](reconstruction_report_distance_hist.png)" in content


def test_text_report_tau_split_figure(tmp_path):
    """The score distribution figure, split by the distance threshold, is written and referenced."""

    md_path = generate_reconstruction_report({"attack": make_text_result()}, output_dir=tmp_path)
    content = md_path.read_text(encoding="utf-8")
    assert (tmp_path / "reconstruction_report_tau_split.png").is_file()
    assert "## Score distribution below/above the distance threshold" in content
    assert "![Score distribution below/above the distance threshold](reconstruction_report_tau_split.png)" in content


def test_tau_split_by_delta():
    """Retained candidates are split at the distance threshold, below or equal vs above, in dataset order."""

    result = make_text_result()
    below, above = _tau_split_by_delta(result)
    assert below.tolist() == pytest.approx([1.0, 2 / 3])
    assert above.tolist() == pytest.approx([1 / 3, 0.0])


def test_retained_distance_and_score():
    """Only retained candidates with a finite distance to a target are kept, in dataset order."""

    result = make_text_result()
    # C4 is filtered out (score -inf): its distance to the closest target is not shown
    frame = _retained_distance_and_score(result)
    assert frame["distance"].to_list() == pytest.approx([0.0, 1.0, 4.0, 4.0])
    assert frame["score"].to_list() == pytest.approx([1.0, 2 / 3, 1 / 3, 0.0])


def test_retained_distance_and_score_drops_non_finite_distances(caplog):
    """A candidate without any finite distance to a target is dropped from the figure, with a warning."""

    def nan_distance(batch1, batch2):
        return np.full((len(batch1["text"]), len(batch2["text"])), np.nan)

    result = ReconstructionResult(
        text_dataset(["abcd"]),
        text_dataset(["abcd"]),
        text_dataloader_builder,
        nan_distance,
        TEXT_THRESHOLD,
        [1.0],
    )
    with caplog.at_level("WARNING", logger="paname"):
        assert _retained_distance_and_score(result).empty
    assert "no finite distance" in caplog.text


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (12345, "12345"),
        (np.int64(100000), "100000"),
        (0.5, "0.5"),
        (2 / 3, "0.6667"),
        (3e-5, "3e-05"),
        (float("nan"), "—"),
        (float("inf"), "—"),
        (True, "True"),
        (None, "—"),
        ("a|b", "a\\|b"),
    ],
)
def test_format_metric(value, expected):
    """Integers are written as is (no scientific notation), other numbers with 4 significant digits,
    non-finite numbers like missing values."""

    assert _format_metric(value) == expected


def test_markdown_cell_escapes_backslashes():
    r"""Backslashes are escaped before pipes, so data containing r"a\|b" cannot break the Markdown tables."""

    assert _markdown_cell("a|b") == "a\\|b"
    assert _markdown_cell(r"a\|b") == r"a\\\|b"
    assert _markdown_cell(r"C:\dir") == r"C:\\dir"


def test_report_escapes_k_and_attack_names(tmp_path):
    """k values (e.g. prompts) and extraction technique names with pipes or new lines do not break the tables."""

    prompt = "Once upon\na time | there"
    result = ReconstructionResult(
        text_dataset(["abcd"], [prompt]),
        text_dataset(["abcd"], [prompt]),
        text_dataloader_builder,
        hamming_distance,
        TEXT_THRESHOLD,
        [1.0],
    )
    content = generate_reconstruction_report({"a|b\nc": result}, output_dir=tmp_path).read_text(encoding="utf-8")

    assert "| Once upon a time \\| there | 1.0000 | 1 | 1 | 1 |" in content
    assert "| a\\|b c | 1 | True |" in content
    assert "### a\\|b c" in content


def test_to_displayable_images_common_range():
    """Both images of a pair use the same value range: a dark float image is not stretched if the other image
    is in [0, 255]."""

    dark, bright = np.full((4, 4), 0.5), np.full((4, 4), 255.0)
    dark_displayed, bright_displayed = _to_displayable_images([dark, bright])  # pylint: disable=unbalanced-tuple-unpacking
    assert dark_displayed.max() == pytest.approx(0.5 / 255)
    assert bright_displayed.max() == 1.0
    assert _to_displayable_images([dark, np.full((4, 4), 1.0)])[0].max() == 0.5


@pytest.mark.parametrize(
    ("shape", "expected"), [((3, 4, 4), (4, 4, 3)), ((4, 4, 3), (4, 4, 3)), ((3, 3, 3), (3, 3, 3))]
)
def test_to_displayable_image_ambiguous_layouts(shape, expected):
    """When both the first and last axes could be channels, the smaller one is the channel axis."""

    assert _to_displayable_image(np.zeros(shape, dtype=np.float32)).shape == expected


def test_subsample():
    """At most max_points evenly spaced points are kept, including both ends; None keeps all points."""

    points = [{"tau": i} for i in range(50)]
    subsampled = _subsample(points, 20)
    assert len(subsampled) == 20
    assert subsampled[0] == points[0]
    assert subsampled[-1] == points[-1]
    assert all(point in points for point in subsampled)
    assert _subsample(points, None) == points
    assert _subsample(points[:5], 20) == points[:5]


@pytest.mark.parametrize("max_points", [0, 1])
def test_report_invalid_max_tau_curve_points(tmp_path, max_points):
    """The tau curve keeps at least both ends: fewer than 2 points is rejected."""

    with pytest.raises(ValueError, match="max_tau_curve_points"):
        generate_reconstruction_report(
            {"attack": make_text_result()}, output_dir=tmp_path, max_tau_curve_points=max_points
        )


def test_report_per_k_curves(tmp_path):
    """Targeted extraction techniques get a figure with the curves aggregated over all k and for each k, linked in the
    section per auxiliary knowledge; untargeted ones get none."""

    md_path = generate_reconstruction_report(
        {"targeted attack": make_text_result(), "untargeted": make_text_result(targeted=False)}, output_dir=tmp_path
    )
    content = md_path.read_text(encoding="utf-8")

    assert (tmp_path / "reconstruction_report_targeted_attack_per_k.png").is_file()
    assert not (tmp_path / "reconstruction_report_untargeted_per_k.png").exists()
    per_k = content.split("## Most vulnerable auxiliary knowledge")[1]
    assert "](reconstruction_report_targeted_attack_per_k.png)" in per_k


def test_report_per_k_top_k(tmp_path):
    """Only the 3 values of k with the highest Count, then the highest Precision, are reported, a k without any
    candidate coming after the others; they all share a single figure."""

    # (text, k) of the targets and candidates (Hamming distance, threshold 1):
    # v: count 2, precision 0.5; z: count 1, precision 1; y: count 1, precision 0.5;
    # x: count 1 (matched by a candidate of w), no candidate; w: count 0, precision 0
    targets = [("aaaa", "v"), ("bbbb", "v"), ("cccc", "z"), ("dddd", "y"), ("eeee", "x"), ("ffff", "w")]
    candidates = [
        ("aaaa", "v"),
        ("bbbb", "v"),
        ("zzzz", "v"),
        ("yyyy", "v"),
        ("cccc", "z"),
        ("dddd", "y"),
        ("qqqq", "y"),
        ("eeee", "w"),
    ]
    result = ReconstructionResult(
        text_dataset([text for text, _ in targets], [k for _, k in targets]),
        text_dataset([text for text, _ in candidates], [k for _, k in candidates]),
        text_dataloader_builder,
        hamming_distance,
        TEXT_THRESHOLD,
        np.linspace(0, 1, len(candidates)),
    )
    content = generate_reconstruction_report({"attack": result}, output_dir=tmp_path).read_text(encoding="utf-8")

    per_k = content.split("## Most vulnerable auxiliary knowledge")[1]
    assert "Top 3 of 5 values of k:" in per_k
    rows = [line for line in per_k.splitlines() if re.match(r"\| [v-z] \|", line)]
    assert rows == [
        "| v | 0.5000 | 2 | 4 | 2 |",
        "| z | 1.0000 | 1 | 1 | 1 |",
        "| y | 0.5000 | 1 | 2 | 1 |",
    ]
    assert "](reconstruction_report_attack_per_k.png)" in per_k
    assert [path.name for path in tmp_path.glob("*_per_k.png")] == ["reconstruction_report_attack_per_k.png"]


def test_report_per_k_without_candidates_shows_dash(tmp_path):
    """A k without any candidate shows a dash for its precision, like other missing values."""

    targets = text_dataset(TEXT_TARGETS + ["qqqq"], TEXT_TARGET_K + ["r"])
    candidates = text_dataset(TEXT_CANDIDATES, TEXT_CANDIDATE_K)
    result = ReconstructionResult(
        targets, candidates, text_dataloader_builder, hamming_distance, TEXT_THRESHOLD, TEXT_SCORES
    )
    content = generate_reconstruction_report({"attack": result}, output_dir=tmp_path).read_text(encoding="utf-8")
    assert "| r | — | 0 | 0 | 1 |" in content


@pytest.mark.parametrize(
    "image",
    [[0.5] * 16, np.zeros((1, 3, 4, 4)).tolist(), "image.png"],
    ids=["1d_vector", "batch_4d", "file_path"],
)
def test_report_with_unsupported_images(tmp_path, caplog, image):
    """Images that cannot be displayed are replaced by a placeholder with a warning, instead of failing the report."""

    def dataset(n):
        return PanameDataset(datasets.Dataset.from_dict({"image": [image] * n, "membership": [0] * n}))

    result = make_image_result()
    result.reconstructed_dataset = dataset(len(result.reconstructed_dataset))
    result.ground_truth_dataset = dataset(len(result.ground_truth_dataset))

    with caplog.at_level("WARNING", logger="paname"):
        md_path = generate_reconstruction_report({"attack": result}, output_dir=tmp_path)

    assert md_path.is_file()
    assert pair_figures(tmp_path) != []
    assert "unsupported image format" in caplog.text


def test_report_without_per_k(tmp_path):
    """include_per_k=False removes the section per auxiliary knowledge and its figures."""

    md_path = generate_reconstruction_report({"attack": make_text_result()}, output_dir=tmp_path, include_per_k=False)
    content = md_path.read_text(encoding="utf-8")

    assert "## Most vulnerable auxiliary knowledge" not in content
    assert not list(tmp_path.glob("*_per_k.png"))
    assert "| attack | 1 | True | 0.5 | 3 | 4 | 4 |" in content


def test_text_report_pr_tau_delta_values(tmp_path):
    """delta_values draws one curve per extraction technique and per distance threshold in the first figure."""

    md_path = generate_reconstruction_report(
        {"targeted": make_text_result(), "untargeted": make_text_result(targeted=False)},
        output_dir=tmp_path,
        delta_values=[0.5, TEXT_THRESHOLD],
    )
    assert (tmp_path / "reconstruction_report_pr_tau.png").is_file()
    assert (
        "![Precision / Count curves varying the score threshold](reconstruction_report_pr_tau.png)"
        in md_path.read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("delta_values", [[], [-0.1], [float("nan")], [float("inf")]])
def test_text_report_pr_tau_delta_values_invalid(tmp_path, delta_values):
    """delta_values must be a non-empty sequence of finite non-negative values."""

    with pytest.raises(ValueError, match="delta_values"):
        generate_reconstruction_report({"attack": make_text_result()}, output_dir=tmp_path, delta_values=delta_values)


def test_report_without_attack(tmp_path):
    """A report without any extraction technique is still generated."""

    md_path = generate_reconstruction_report({}, output_dir=tmp_path)
    assert md_path.is_file()
    assert (tmp_path / "reconstruction_report_distance_hist.png").is_file()
    assert (tmp_path / "reconstruction_report_tau_split.png").is_file()


def test_tau_split_matches_success_labels_float32():
    """With float32 distances exactly at the threshold, the split matches the success labels."""

    def float32_distance(batch1, batch2):
        return torch.tensor(hamming_distance(batch1, batch2) / 10, dtype=torch.float32)

    result = ReconstructionResult(
        text_dataset(TEXT_TARGETS, TEXT_TARGET_K),
        text_dataset(TEXT_CANDIDATES, TEXT_CANDIDATE_K),
        text_dataloader_builder,
        float32_distance,
        0.1,
        TEXT_SCORES,
    )
    below, above = _tau_split_by_delta(result)
    assert len(below) == sum(result.success) == 2
    assert len(above) == 2


def test_tau_split_keeps_candidates_without_target():
    """Retained candidates without any eligible target are failures: they are in the group above the threshold."""

    targets = text_dataset(TEXT_TARGETS + ["qqqq"], TEXT_TARGET_K + ["r"])
    candidates = text_dataset(TEXT_CANDIDATES + ["zzzz"], TEXT_CANDIDATE_K + ["r"])
    result = ReconstructionResult(
        targets,
        candidates,
        text_dataloader_builder,
        lambda a, b: np.where(np.array(b["text"])[None, :] == "qqqq", np.nan, hamming_distance(a, b)),
        TEXT_THRESHOLD,
        TEXT_SCORES + [0.5],
    )
    below, above = _tau_split_by_delta(result)
    assert len(below) + len(above) == 5
    assert len(below) == sum(result.success)


@pytest.mark.parametrize(
    "distances",
    [np.array([0.0, 1.0, 4.0, 4.0]), np.array([0.5]), np.linspace(0.0, 3.0, 1000), np.array([0.2, 50.0])],
    ids=["text_scenario", "single", "many", "far_outlier"],
)
def test_distance_histogram_edges(distances):
    """The bins cover [0, 6 delta], delta is a bin edge, and there are at least 2 (at most 50) bins below delta."""

    threshold = 1.0
    edges = _distance_histogram_edges(distances, threshold)
    assert edges[0] == 0.0
    assert edges[-1] == pytest.approx(6 * threshold)
    bins_below = int(np.sum(edges <= threshold + 1e-12)) - 1
    assert 2 <= bins_below <= 50
    assert np.isclose(edges, threshold).any()


def test_distance_histogram_edges_zero_threshold():
    """With a threshold of 0, the bins follow numpy's auto rule on all the distances."""

    distances = np.array([0.0, 1.0, 2.0, 3.0])
    assert _distance_histogram_edges(distances, 0.0).tolist() == np.histogram_bin_edges(distances, "auto").tolist()


def test_distance_histogram_with_candidates_beyond_six_thresholds(tmp_path):
    """Candidates beyond 6 delta (finite distances) and without any eligible target do not break the figure."""

    targets = text_dataset(TEXT_TARGETS + ["qqqq"], TEXT_TARGET_K + ["r"])
    candidates = text_dataset(TEXT_CANDIDATES + ["zzzz"], TEXT_CANDIDATE_K + ["r"])

    def distance(batch1, batch2):
        # 10 times the Hamming distance (C2 and C3 at 40, beyond 6 delta), nan for the target of k = r
        return np.where(np.array(batch2["text"])[None, :] == "qqqq", np.nan, 10 * hamming_distance(batch1, batch2))

    result = ReconstructionResult(targets, candidates, text_dataloader_builder, distance, 5.0, TEXT_SCORES + [0.5])
    generate_reconstruction_report({"attack": result}, output_dir=tmp_path)
    assert (tmp_path / "reconstruction_report_distance_hist.png").is_file()


def test_tau_split_figure_uses_common_bins(tmp_path, monkeypatch):
    """Both score distributions of the figure split by the distance threshold use the same bins on [0, 1]."""

    bins = []
    histplot = report.sns.histplot

    def spy(*args, **kwargs):
        bins.append(np.asarray(kwargs["bins"]))
        return histplot(*args, **kwargs)

    monkeypatch.setattr(report.sns, "histplot", spy)
    generate_reconstruction_report({"attack": make_text_result(targeted=False)}, output_dir=tmp_path)

    assert len(bins) == 2
    assert np.array_equal(bins[0], bins[1])
    assert bins[0][0] == 0.0
    assert bins[0][-1] == 1.0


def figure_labels(monkeypatch, results, output_dir):
    """Labels of the lines and score histograms drawn by the report."""

    labels = []
    plot, histplot = Axes.plot, report.sns.histplot

    def plot_spy(self, *args, **kwargs):
        labels.append(kwargs.get("label"))
        return plot(self, *args, **kwargs)

    def histplot_spy(*args, **kwargs):
        labels.append(kwargs.get("label"))
        return histplot(*args, **kwargs)

    monkeypatch.setattr(Axes, "plot", plot_spy)
    monkeypatch.setattr(report.sns, "histplot", histplot_spy)
    generate_reconstruction_report(results, output_dir=output_dir)
    return [label for label in labels if isinstance(label, str)]


def test_figures_show_candidates_without_eligible_target(tmp_path, monkeypatch):
    """Retained candidates without a finite distance to an eligible target are counted in the legends."""

    targets = text_dataset(TEXT_TARGETS + ["qqqq"], TEXT_TARGET_K + ["r"])
    candidates = text_dataset(TEXT_CANDIDATES + ["zzzz"], TEXT_CANDIDATE_K + ["r"])

    def distance(batch1, batch2):
        # nan for the only target of k = r: its candidate has no finite distance to an eligible target
        return np.where(np.array(batch2["text"])[None, :] == "qqqq", np.nan, hamming_distance(batch1, batch2))

    result = ReconstructionResult(targets, candidates, text_dataloader_builder, distance, 1.0, TEXT_SCORES + [0.5])
    labels = figure_labels(monkeypatch, {"attack": result}, tmp_path / "without_target")
    assert "no eligible target: 1" in labels
    # The candidate of k = r is a failure, with C2 and C3
    assert "> δ = 1 or no eligible target (3)" in labels

    labels = figure_labels(monkeypatch, {"attack": make_text_result()}, tmp_path / "with_targets")
    assert not any("no eligible target" in label for label in labels)


def test_pr_tau_figure_one_plot_per_attack(tmp_path, monkeypatch):
    """The figure varying the score threshold has one plot per extraction technique, one curve per delta_values."""

    curves = []  # (axes, label) of each drawn curve
    plot = Axes.plot

    def spy(self, *args, **kwargs):
        if str(kwargs.get("label", "")).startswith("δ = "):
            curves.append((self, kwargs["label"]))
        return plot(self, *args, **kwargs)

    monkeypatch.setattr(Axes, "plot", spy)
    generate_reconstruction_report(
        {"targeted": make_text_result(), "untargeted": make_text_result(targeted=False)},
        output_dir=tmp_path,
        delta_values=[0.5, TEXT_THRESHOLD],
    )

    plots = {ax for ax, _ in curves}
    assert len(plots) == 2
    for ax in plots:
        assert sorted(label for curve_ax, label in curves if curve_ax is ax) == ["δ = 0.5", "δ = 1"]
    assert sorted(ax.get_title() for ax in plots) == ["targeted", "untargeted"]


def test_report_language(tmp_path):
    """The report is written in the requested language, from the lexicon of that language; unsupported
    languages are rejected."""

    with pytest.raises(ValueError, match="Unsupported report language"):
        generate_reconstruction_report({"text attack": make_text_result()}, output_dir=tmp_path, language="de")

    for lang, lex in LEXICON.items():
        md_path = generate_reconstruction_report(
            {"targeted": make_text_result(), "untargeted": make_text_result(targeted=False)},
            output_dir=tmp_path / lang,
            language=lang,
        )
        content = md_path.read_text(encoding="utf-8")

        # Default title and metadata values come from the lexicon of the requested language
        assert content.startswith(f"# {lex.recon_default_title}\n")
        assert f"| **{lex.recon_generated_by}** | {lex.default_generated_by} |" in content
        assert f"## {lex.metadata_heading}" in content
        assert lex.operator_metadata in content
        assert lex.execution_metadata in content
        assert lex.use_case_metadata in content

        # Section headings, paragraphs and metric descriptions
        assert f"## {lex.recon_pr_tau_heading}" in content
        assert lex.recon_pr_tau_paragraph in content
        assert f"## {lex.recon_distance_hist_heading}" in content
        assert lex.recon_distance_hist_paragraph in content
        assert f"## {lex.recon_tau_split_heading}" in content
        assert f"## {lex.recon_pairs_heading}" in content
        assert lex.recon_pairs_paragraph in content
        assert f"## {lex.recon_per_k_heading}" in content
        assert lex.recon_per_k_precision_count_explanation in content
        for description in lex.recon_metric_descriptions.values():
            assert description in content
        for label in lex.recon_pair_categories.values():
            assert label in content
