# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Capabilities, attack prerequisites and example metadata for PANAME guidance.

Entries describe current Python implementations. They are not performance rankings.
Review these catalogues when the corresponding attacks or wrappers change.
"""

from dataclasses import dataclass, field
from typing import Literal, TypedDict


Family = Literal["mia", "reconstruction"]
Status = Literal["compatible", "needs_information", "incompatible"]

# A task includes its modality, preventing contradictory modality/task combinations.
TASKS = {
    "causal_lm": ("Text — causal language modelling", "text"),
    "text_classification": ("Text — sequence classification", "text"),
    "token_classification": ("Text — token classification", "text"),
    "image_classification": ("Images — classification", "image"),
    "tabular_classification": ("Tabular data — classification", "tabular"),
    "tabular_regression": ("Tabular data — regression", "tabular"),
    "diffusion": ("Images — diffusion generation", "image"),
}
BACKENDS = {
    "huggingface": "Hugging Face / Transformers",
    "torch": "PyTorch",
    "sklearn": "scikit-learn",
    "onnx": "ONNX",
    "gguf": "GGUF / llama.cpp",
    "vllm": "vLLM offline",
    "api": "Remote API",
    "diffusers": "Hugging Face Diffusers",
    "other": "Other / I don't know",
}

# key: (question/label, explanation). Resource and model-capability facts share
# the same three-state logic: True = yes, False = no, None/missing = unknown.
FACTS = {
    "loss": (
        "Can you compute a loss for each individual input?",
        "LossModelWrapper.get_loss: one scalar per sample, not a batch average. "
        "For supervised tasks this includes access to the required targets.",
    ),
    "logprobs": (
        "Can you score every token of an arbitrary text supplied to the model?",
        "ActualCausalLogProbsWrapper.get_causal_logprobs: log probabilities of the observed tokens "
        "given their preceding context. Only top-k probabilities or scores of generated tokens are insufficient.",
    ),
    "logits": (
        "Can you obtain a fixed-size vector of logits for each input?",
        "LogitsModelWrapper.get_logits. For classifier attacks this is a vector over classes; "
        "variable-length causal token logits are a different signal.",
    ),
    "true_labels": (
        "Are the true class labels available?",
        "TrueLabelModelWrapper.get_true_labels. These are task labels, not membership labels.",
    ),
    "predicted_labels": (
        "Can you obtain the model's predicted class?",
        "PredictedLabelModelWrapper.get_predicted_labels. Probabilities are not needed for label-only attacks.",
    ),
    "embeddings": (
        "Can you extract embeddings usable as fixed-size attack features?",
        "EmbeddingsModelWrapper.get_embeddings and EmbeddingsExtractor. "
        "Features must have consistent dimensions across samples.",
    ),
    "gradients": (
        "Can you extract per-sample loss gradients for the last layer?",
        "LossGradientModelWrapper.get_loss_gradient_wrt_last_layer and LastLayerGradientExtractor.",
    ),
    "calibration": (
        "Do you have separate calibration data with known IN/OUT membership?",
        "For fitting a direct attack model: include members and non-members of the target's training set. "
        "Keep these data separate from the final evaluation set.",
    ),
    "shadow_pool": (
        "Can you supply a compatible local shadow model pool?",
        "LocalModelShadowModelPool with trained models, compatible signals, "
        "and known membership masks for the shadow training subsets. Training permission alone is insufficient.",
    ),
    "shadow_data": (
        "Are data for fitting the shadow attack available?",
        "Samples compatible with the shadow pool and its IN/OUT masks. "
        "See the offline shadow training example for preparing the pool and data.",
    ),
    "population_data": (
        "Can you supply labelled examples representative of the training distribution?",
        "RMIA uses a reference population for comparing likelihood ratios. Suitable audit examples may also "
        "serve as population data; a separate dataset is not always required. Representative auxiliary data "
        "can also help prepare shadow models, but do not establish that such models are available.",
    ),
    "shadow_training": (
        "Can you train additional models on representative data?",
        "Preparation information only. PANAME currently expects a prepared local shadow model pool; "
        "training capability alone does not satisfy the shadow_pool prerequisite.",
    ),
    "reference": (
        "Can you supply a relevant reference model with per-sample loss?",
        "ReferenceBasedMIA needs another LossModelWrapper scoring the same samples, "
        "with compatible preprocessing and a justified reference training distribution.",
    ),
    "numeric_perturbations": (
        "Can you repeatedly query the model on perturbed numerical inputs?",
        "The supplied label-only perturbators operate on TorchBatch or ScikitBatch inputs. "
        "Check input bounds, preprocessing and the query budget.",
    ),
    "class_seeds": (
        "Do you have seed inputs predicted as every class?",
        "MultiTargetHSJA needs the number of classes and at least one input predicted as each class. "
        "Call fit_mia to initialize these seeds before scoring.",
    ),
    "neighbors": (
        "Can you supply a text-neighbour generator?",
        "TextNeighborPerturbator, typically backed by a separate masked language model. "
        "Neighbour generation and scoring require extra computation and queries.",
    ),
    "text_generation": (
        "Can your wrapper generate text?",
        "TextGenerationWrapper.generate, including the PANAME batch and finish-reason conventions.",
    ),
    "sampling": (
        "Can it validate and apply the requested text sampling settings?",
        "TextGenerationWrapper.check_sampling_parameters. For LLMReconstruction, choose supported top-k "
        "and temperature settings. vLLM needs a constant temperature instead of the default decay schedule.",
    ),
    "image_generation": (
        "Can your wrapper generate images with the requested settings?",
        "ImageGenerationWrapper.generate_images: sample count, inference steps, guidance, "
        "image dimensions and seed. Use a wrapper matching this Protocol.",
    ),
    "image_pool": (
        "Do you already have a pool of repeatedly generated image candidates?",
        "DiffusionCliqueMIA scores similarities within a candidate pool; it does not query the model. "
        "Compare generations under compatible conditioning, grouping them by prompt where appropriate.",
    ),
}


@dataclass(frozen=True)
class ModelProfile:
    task: str
    backend: str = "other"
    families: tuple[Family, ...] = ("mia", "reconstruction")
    facts: dict[str, bool | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.task not in TASKS or self.backend not in BACKENDS:
            raise ValueError("Unknown task or backend; see TASKS and BACKENDS for possible values.")
        if not self.families or set(self.families) - {"mia", "reconstruction"}:
            raise ValueError("Choose at least one family: 'mia' or 'reconstruction'.")
        if set(self.facts) - FACTS.keys():
            raise ValueError("Unknown fact; see FACTS for possible values.")
        if any(value is not None and type(value) is not bool for value in self.facts.values()):
            raise ValueError("Fact values must be True, False or None.")


@dataclass(frozen=True)
class AttackSpec:
    family: Family
    tasks: tuple[str, ...]
    source: str
    requires: tuple[str, ...] = ()
    # Each group is an OR: at least one capability in the group must be available.
    any_of: tuple[tuple[str, ...], ...] = ()
    configuration: str = ""


CLASSIFICATION = ("text_classification", "token_classification", "image_classification", "tabular_classification")
SUPERVISED = (*CLASSIFICATION, "tabular_regression")
SCORABLE = ("causal_lm", *SUPERVISED)
FEATURES = ("loss", "logits", "embeddings", "gradients")
MIA_PATH = "src/paname/extraction_techniques/mia/"
RECONSTRUCTION_PATH = "src/paname/extraction_techniques/reconstruction/"

ATTACK_CATALOG = {
    "Loss": AttackSpec("mia", SCORABLE, MIA_PATH + "loss.py", ("loss",)),
    "Perplexity": AttackSpec("mia", ("causal_lm",), MIA_PATH + "perplexity.py", ("logprobs",)),
    "Min-k-prob": AttackSpec(
        "mia", ("causal_lm",), MIA_PATH + "min_k_prob.py", ("logprobs",), configuration="Choose k."
    ),
    "Z-lib": AttackSpec("mia", ("causal_lm",), MIA_PATH + "zlib.py", ("logprobs",)),
    "Reference-based": AttackSpec("mia", SCORABLE, MIA_PATH + "reference_based.py", ("loss", "reference")),
    "Neighborhood": AttackSpec(
        "mia",
        ("causal_lm",),
        MIA_PATH + "neighborhood.py",
        ("logprobs", "loss", "neighbors"),
        configuration="Configure the neighbour generator and number of neighbours.",
    ),
    "NoiseLabelOnly": AttackSpec(
        "mia",
        ("image_classification", "tabular_classification"),
        MIA_PATH + "noise_label_only.py",
        ("predicted_labels", "true_labels", "numeric_perturbations"),
        configuration="Supply a GaussianNoisePerturbator; choose noise scale and query count.",
    ),
    "MultiTargetHSJA": AttackSpec(
        "mia",
        ("image_classification", "tabular_classification"),
        MIA_PATH + "hop_skip_jump.py",
        ("predicted_labels", "numeric_perturbations", "class_seeds"),
        configuration="Set n_classes, initialize seeds with fit_mia, and configure the query budget. Python API only.",
    ),
    "direct-attack-model": AttackSpec(
        "mia",
        SCORABLE,
        MIA_PATH + "shokri2017.py",
        ("calibration",),
        (FEATURES,),
        "Supply a matching SignalExtractor and fixed-size features; the CLI defaults to LogitsExtractor.",
    ),
    "shadow-attack-model": AttackSpec(
        "mia",
        SCORABLE,
        MIA_PATH + "shokri2017.py",
        ("shadow_pool", "shadow_data"),
        (FEATURES,),
        "Supply a matching SignalExtractor supported by target and shadows; the CLI defaults to LogitsExtractor.",
    ),
    "LiRA": AttackSpec(
        "mia",
        ("image_classification", "tabular_classification", "text_classification"),
        MIA_PATH + "lira.py",
        ("logits", "true_labels", "shadow_pool", "shadow_data"),
        configuration="Requires class logits shaped (samples, classes), matching shadow signals and IN/OUT masks.",
    ),
    "RMIA": AttackSpec(
        "mia",
        ("image_classification", "tabular_classification", "text_classification"),
        MIA_PATH + "rmia.py",
        ("logits", "true_labels", "shadow_pool", "shadow_data", "population_data"),
        configuration="Requires class logits shaped (samples, classes); configure the population data and shadow pool.",
    ),
    "DiffusionCliqueMIA": AttackSpec(
        "mia",
        ("diffusion",),
        RECONSTRUCTION_PATH + "carlinidiffusion2023.py",
        ("image_pool",),
        configuration="Set image_size, distance_threshold and clique_filter_threshold. "
        "Scores a pool without a wrapper.",
    ),
    "LLMReconstruction": AttackSpec(
        "reconstruction",
        ("causal_lm",),
        RECONSTRUCTION_PATH + "carlini2020.py",
        ("text_generation", "sampling", "logprobs"),
        configuration="Generation + default PerplexityMIA scoring. Supply a PerplexityMIA instance as mia_evaluator "
        "and a compatible dataloader. Set generation count, length and sampling. For vLLM, set "
        "initial_temp=final_temp. Prefixes are optional. "
        "Min-k-prob/Z-lib are alternative scorers with the same signal.",
    ),
    "DiffusionReconstruction": AttackSpec(
        "reconstruction",
        ("diffusion",),
        RECONSTRUCTION_PATH + "carlinidiffusion2023.py",
        ("image_generation",),
        configuration="Generation + DiffusionCliqueMIA scoring. Set mia_kwargs: image_size, distance_threshold, "
        "clique_filter_threshold. Configure sample count and generation settings; prompts are optional. "
        "The DiffusersTextToImageWrapper backend requires the diffusion extra.",
    ),
}


@dataclass(frozen=True)
class ExampleSpec:
    tasks: tuple[str, ...]
    backend: str
    path: str
    purpose: str
    families: tuple[Family, ...] = ("mia", "reconstruction")


USE_CASE_CATALOG = (
    ExampleSpec(
        ("causal_lm",),
        "huggingface",
        "examples/cookbook/quickstart/1.mias_clm.ipynb",
        "First language model membership audit",
        ("mia",),
    ),
    ExampleSpec(
        ("causal_lm",),
        "vllm",
        "examples/cookbook/quickstart/1d.mia_perplexity_vllm_offline.ipynb",
        "Language model audit with vLLM (CUDA required)",
        ("mia",),
    ),
    ExampleSpec(
        ("causal_lm",),
        "huggingface",
        "examples/others/reconstruction_carlini2020.py",
        "Text reconstruction example (uses internal generation/scoring steps)",
        ("reconstruction",),
    ),
    ExampleSpec(("causal_lm",), "huggingface", "use_cases/gpt2_wikitext.py", "Model, audit data and dataloader"),
    ExampleSpec(("causal_lm",), "huggingface", "use_cases/gpt2_imdb.py", "Text audit with GPT-2"),
    ExampleSpec(("causal_lm",), "huggingface", "use_cases/ministrallm_fineweb_hf_lm.py", "Ministral HF backend"),
    ExampleSpec(("causal_lm",), "gguf", "use_cases/ministrallm_fineweb_gguf.py", "GGUF model and data"),
    ExampleSpec(
        ("causal_lm",), "gguf", "examples/cookbook/quickstart/1c.mias_clm_gguf.ipynb", "GGUF walkthrough", ("mia",)
    ),
    ExampleSpec(("causal_lm",), "vllm", "use_cases/ministrallm_fineweb_vllm_offline.py", "vLLM offline backend"),
    ExampleSpec(
        ("causal_lm",), "api", "examples/cookbook/quickstart/1b.mias_clm_api.ipynb", "Remote API walkthrough", ("mia",)
    ),
    ExampleSpec(("token_classification",), "huggingface", "use_cases/bert_wnut.py", "Token classification", ("mia",)),
    ExampleSpec(
        ("image_classification",), "torch", "use_cases/cifar10_mobilenet.py", "Torch image classifier", ("mia",)
    ),
    ExampleSpec(("image_classification",), "onnx", "use_cases/cifar10_mobilenet.py", "ONNX image classifier", ("mia",)),
    ExampleSpec(
        ("tabular_classification",),
        "sklearn",
        "use_cases/sklearn_classifier_synthetic.py",
        "Tabular classifier",
        ("mia",),
    ),
    ExampleSpec(
        ("tabular_regression",), "sklearn", "use_cases/sklearn_regressor_synthetic.py", "Tabular regressor", ("mia",)
    ),
    ExampleSpec(
        ("tabular_classification", "tabular_regression"),
        "sklearn",
        "examples/others/mia_sklearn_with_shadow_models.py",
        "Shadow model audit",
        ("mia",),
    ),
    ExampleSpec(
        ("image_classification",),
        "torch",
        "examples/cookbook/quickstart/2.mia_torchclassifier_w_shadow_models.ipynb",
        "Image audit with shadows",
        ("mia",),
    ),
    ExampleSpec(
        ("diffusion",),
        "diffusers",
        "src/paname/signal_extraction/model_wrappers/huggingface_diffuser.py",
        "Diffusion wrapper implementation; no registered diffusion use case",
    ),
)


@dataclass(frozen=True)
class AttackRecommendation:
    name: str
    family: Family
    status: Status
    missing: tuple[str, ...]
    unknown: tuple[str, ...]
    satisfied: tuple[str, ...]
    source: str
    configuration: str


class ProfileInput(TypedDict, total=False):
    """Editable questionnaire profile; omitted/None values remain unanswered."""

    task: str | None
    backend: str | None
    families: tuple[Family, ...]
    facts: dict[str, bool | None]
