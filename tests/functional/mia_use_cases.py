# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Small real backend variants of the synthetic, IMDB and WNUT use cases.

No wrapper or signal is mocked. Tiny local models keep the Cartesian matrix
practical; the existing use-case tests retain their pretrained-model AUC checks.
Optional inference backends use the same datasets and locally trained HF shadows.
"""

import os
from collections.abc import Callable
from dataclasses import replace
from functools import cache, partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from datasets import Dataset
from torch.utils.data import DataLoader
from transformers import (
    AutoTokenizer,
    BertConfig,
    BertForMaskedLM,
    BertForTokenClassification,
    DataCollatorForLanguageModeling,
    GPT2Config,
    GPT2LMHeadModel,
)

from paname.extraction_techniques.mia.shadow_models.pools.base import ResamplingDetails
from paname.extraction_techniques.mia.shadow_models.pools.local_model import LocalModelShadowModelPool
from paname.io.dataset import MIADataset, split_calibration_and_audit
from paname.io.huggingface import make_dataloader_builder_huggingface
from paname.signal_extraction.model_wrappers.huggingface_lm import (
    HuggingfaceCausalLMWrapper,
    HuggingfaceMaskedLMWrapper,
)
from paname.signal_extraction.model_wrappers.huggingface_token_classification import (
    HuggingfaceTokenClassificationWrapper,
)
from paname.signal_extraction.model_wrappers.onnx_classifier import ONNXWrapper
from paname.signal_extraction.model_wrappers.torch_classifier import TorchClassifierWrapper
from paname.use_case import PanameUseCase
from paname.utils.resampling import indices_to_mask, resampling_indices_strict_half
from tests.functional.mia_matrix import WrapperCase
from use_cases.gpt2_imdb import GPT2_IMDB
from use_cases.sklearn_classifier_synthetic import SKLEARN_CLASSIFIER_SYNTHETIC
from use_cases.sklearn_regressor_synthetic import SKLEARN_REGRESSOR_SYNTHETIC


_SEED = 42


def _balanced_subset(dataset: MIADataset, per_group: int = 4) -> MIADataset:
    membership = dataset.membership
    indices = np.concatenate((np.flatnonzero(membership)[:per_group], np.flatnonzero(~membership)[:per_group]))
    return MIADataset(cast(Dataset, dataset.ds).select(indices.tolist()))


@cache
def _text_datasets() -> tuple[MIADataset, MIADataset]:
    dataset = _balanced_subset(GPT2_IMDB.audit_dataset_factory(), per_group=8)
    # Short texts also fit the small contexts of optional inference backends.
    data = cast(Dataset, dataset.ds).map(lambda row: {"text": " ".join(row["text"].split()[:20])})
    return split_calibration_and_audit(MIADataset(data))


@cache
def _token_datasets() -> tuple[MIADataset, MIADataset]:
    from use_cases.bert_wnut import BERT_WNUT17

    dataset = _balanced_subset(BERT_WNUT17.audit_dataset_factory(), per_group=8)
    return split_calibration_and_audit(dataset)


def _numeric_collate(rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    x = np.asarray([row["x"] for row in rows], dtype=np.float32)
    y = np.asarray([row["y"] for row in rows], dtype=np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def _numeric_builder(dataset: MIADataset, *, onnx: bool = False) -> DataLoader:
    def collate(rows):
        x, y = _numeric_collate(rows)
        return {"input": x.numpy(), "output": y.numpy()} if onnx else (x, y)

    return DataLoader(cast(Any, dataset.ds), batch_size=3, shuffle=False, collate_fn=collate)


def _train_numeric(model: torch.nn.Module, dataset: MIADataset) -> None:
    rows = cast(Dataset, dataset.ds).to_list()
    x, y = _numeric_collate(rows)
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    for _ in range(30):
        optimizer.zero_grad()
        torch.nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    model.eval()


def _train_text(model: torch.nn.Module, dataset: MIADataset, tokenizer: Any, kind: str) -> None:
    data = cast(Dataset, dataset.ds)
    if kind == "hf-token-classification":
        batch = tokenizer(
            list(data["tokens"]),
            is_split_into_words=True,
            padding=True,
            truncation=True,
            max_length=32,
            return_tensors="pt",
        )
        labels = []
        for index, tags in enumerate(data["ner_tags"]):
            previous = None
            aligned = []
            for word in batch.word_ids(batch_index=index):
                aligned.append(tags[word] if word is not None and word != previous else -100)
                previous = word
            labels.append(aligned)
        batch["labels"] = torch.tensor(labels)
    else:
        encoded = tokenizer(list(data["text"]), padding=True, truncation=True, max_length=32)
        collator = DataCollatorForLanguageModeling(tokenizer, mlm=kind == "hf-masked", mlm_probability=0.3)
        batch = collator([{key: values[i] for key, values in encoded.items()} for i in range(len(data))])
    model.train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    optimizer.zero_grad()
    model(**batch).loss.backward()
    optimizer.step()
    model.eval()


def _export_onnx(model: torch.nn.Module, path: Path) -> Path:
    torch.onnx.export(
        model,
        (torch.zeros(2, 20),),
        str(path),
        dynamo=False,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    )
    return path


def _onnx_wrapper(path: Path) -> ONNXWrapper:
    return ONNXWrapper(
        path,
        target_key="output",
        criterion=torch.nn.CrossEntropyLoss(reduction="none"),
        providers=["CPUExecutionProvider"],
    )


def _attach_models(
    base: PanameUseCase,
    calibration: MIADataset,
    audit: MIADataset,
    create_model: Callable[[], torch.nn.Module],
    train_model: Callable[[torch.nn.Module, MIADataset], None],
    wrap: Callable[[Any], Any],
    directory: Path,
    *,
    onnx: bool = False,
) -> PanameUseCase:
    """Train genuine target/reference/shadow models on their specified samples."""
    directory.mkdir(parents=True, exist_ok=True)

    def train(dataset: MIADataset, seed: int) -> torch.nn.Module:
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            model = create_model()
            train_model(model, dataset)
        return model

    members = []
    for dataset in (calibration, audit):
        rows = cast(Dataset, dataset.ds)
        members.extend(rows.select(np.flatnonzero(dataset.membership).tolist()).to_list())
    training = MIADataset(Dataset.from_list(members))

    @cache
    def target():
        model = train(training, _SEED)
        return wrap(_export_onnx(model, directory / "target.onnx") if onnx else model)

    @cache
    def reference():
        model = train(training, _SEED + 1)
        return wrap(_export_onnx(model, directory / "reference.onnx") if onnx else model)

    pools: dict[int, LocalModelShadowModelPool] = {}

    def shadows(dataset: MIADataset, _path: Path) -> LocalModelShadowModelPool:
        if id(dataset) in pools:
            return pools[id(dataset)]
        pool_dir = directory / f"shadow-{len(pools)}"
        pool_dir.mkdir()
        indices = resampling_indices_strict_half(4, len(dataset))
        paths = []
        for number, selected in enumerate(indices):
            subset = MIADataset(cast(Dataset, dataset.ds).select(selected))
            model = train(subset, _SEED + number + 10)
            path = pool_dir / f"{number}.{'onnx' if onnx else 'pt'}"
            if onnx:
                _export_onnx(model, path)
            else:
                torch.save(model.state_dict(), path)
            paths.append(path)

        def load(path: Path):
            if onnx:
                return path
            model = create_model()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            return model.eval()

        pool = LocalModelShadowModelPool(
            model_paths=paths,
            model_loader=load,
            model_wrapper=wrap,
            resampling_details=ResamplingDetails(
                membership_masks=[indices_to_mask(selected, len(dataset)) for selected in indices]
            ),
        )
        pools[id(dataset)] = pool
        return pool

    return replace(
        base,
        model_wrapper_factory=target,
        reference_model_wrapper_factory=reference,
        calibration_dataset_factory=lambda: calibration,
        audit_dataset_factory=lambda: audit,
        shadow_model_pool_factory=shadows,
    )


def _numeric_case(spec: WrapperCase, directory: Path) -> PanameUseCase:
    source = SKLEARN_CLASSIFIER_SYNTHETIC
    assert source.calibration_dataset_factory is not None
    calibration = _balanced_subset(source.calibration_dataset_factory())
    audit = _balanced_subset(source.audit_dataset_factory())
    onnx = spec.name == "onnx-classifier"
    base = replace(source, name=spec.name, dataloader_builder=lambda data: _numeric_builder(data, onnx=onnx))
    wrap = (
        _onnx_wrapper
        if onnx
        else lambda model: TorchClassifierWrapper(model, criterion=torch.nn.CrossEntropyLoss(reduction="none"))
    )
    return _attach_models(
        base,
        calibration,
        audit,
        lambda: torch.nn.Sequential(torch.nn.Linear(20, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2)),
        _train_numeric,
        wrap,
        directory,
        onnx=onnx,
    )


def _hf_case(kind: str, directory: Path) -> PanameUseCase:
    causal = kind == "hf-causal"
    tokenizer = AutoTokenizer.from_pretrained("gpt2" if causal else "cointegrated/rubert-tiny")
    tokenizer.model_max_length = 32
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if causal:
        causal_config = GPT2Config.from_dict(
            dict(
                vocab_size=len(tokenizer),
                n_embd=8,
                n_head=1,
                n_layer=1,
                n_positions=64,
                pad_token_id=tokenizer.pad_token_id,
            )
        )
        create = partial(GPT2LMHeadModel, causal_config)
        wrap = partial(HuggingfaceCausalLMWrapper, tokenizer=tokenizer, max_length=32, device="cpu")
    else:
        bert_config = BertConfig.from_dict(
            dict(
                vocab_size=len(tokenizer),
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=1,
                intermediate_size=16,
                max_position_embeddings=64,
                pad_token_id=tokenizer.pad_token_id,
            )
        )
        bert_config.num_labels = 13
        if kind == "hf-masked":
            create = partial(BertForMaskedLM, bert_config)
            wrap = partial(HuggingfaceMaskedLMWrapper, tokenizer=tokenizer, max_length=32, device="cpu")
        else:
            create = partial(BertForTokenClassification, bert_config)
            wrap = partial(HuggingfaceTokenClassificationWrapper, tokenizer=tokenizer, device="cpu")
    calibration, audit = _token_datasets() if kind == "hf-token-classification" else _text_datasets()
    if kind == "hf-token-classification":
        from use_cases.bert_wnut import BERT_WNUT17

        base = BERT_WNUT17
    else:
        base = replace(GPT2_IMDB, dataloader_builder=make_dataloader_builder_huggingface(batch_size=3))
    return _attach_models(
        replace(base, name=kind),
        calibration,
        audit,
        create,
        lambda model, dataset: _train_text(model, dataset, tokenizer, kind),
        wrap,
        directory,
    )


def build_use_case(spec: WrapperCase, directory: Path, *, run_all: bool) -> PanameUseCase:
    """Check availability before loading datasets; never hide a failed backend run."""
    if spec.cuda:
        if not run_all:
            pytest.skip("vLLM requires --run-all")
        pytest.importorskip("vllm", reason="requires the vllm-llm extra")
        if not torch.cuda.is_available():
            pytest.skip("vLLM requires an available CUDA device")
    if spec.name == "gguf":
        pytest.importorskip("llama_cpp", reason="requires the gguf-llm extra")
    if spec.name == "api" and not (os.environ.get("PANAME_TEST_API_URL") and os.environ.get("PANAME_TEST_API_MODEL")):
        pytest.skip("set PANAME_TEST_API_URL and PANAME_TEST_API_MODEL for a real logprobs-capable API server")
    if spec.name.startswith("sklearn"):
        base = SKLEARN_CLASSIFIER_SYNTHETIC if spec.name == "sklearn-classifier" else SKLEARN_REGRESSOR_SYNTHETIC
        original_factory = base.shadow_model_pool_factory
        pools = {}

        def shadow_factory(dataset, _path):
            assert original_factory is not None
            if id(dataset) not in pools:
                pools[id(dataset)] = original_factory(dataset, directory / str(len(pools)))
            return pools[id(dataset)]

        return replace(
            base,
            model_wrapper_factory=cache(base.model_wrapper_factory),
            reference_model_wrapper_factory=cache(base.model_wrapper_factory),
            shadow_model_pool_factory=shadow_factory,
        )
    if spec.name in {"torch-classifier", "onnx-classifier"}:
        return _numeric_case(spec, directory)
    if spec.name.startswith("hf-"):
        return _hf_case(spec.name, directory)

    # Inference-only backends use real, locally trained HF shadow models. Learned
    # attacks extract scalar losses, so both backends produce matching features.
    base = _hf_case("hf-causal", directory / "shadows")
    factory: Callable[[], Any]
    if spec.name == "gguf":
        from huggingface_hub import hf_hub_download

        from paname.signal_extraction.model_wrappers.gguf_lm import GGUFModelWrapper

        @cache
        def gguf_factory():
            path = hf_hub_download("QuantFactory/gpt2-GGUF", "gpt2.Q8_0.gguf")
            return GGUFModelWrapper(path, n_ctx=128, n_batch=128, n_threads=1)

        factory = gguf_factory
    elif spec.name == "vllm":
        from paname.signal_extraction.model_wrappers.vllm_offline_lm import VllmModelWrapper

        @cache
        def vllm_factory():
            return VllmModelWrapper("erwanf/gpt2-mini", model_max_length=128, gpu_memory_utilization=0.3)

        factory = vllm_factory
    elif spec.name == "api":
        from paname.signal_extraction.model_wrappers.online_api_lm import OpenAICompatibleLLMWrapper

        @cache
        def api_factory():
            return OpenAICompatibleLLMWrapper(
                model=os.environ["PANAME_TEST_API_MODEL"],
                url=os.environ["PANAME_TEST_API_URL"],
                backend="other",
                api_key=os.environ.get("PANAME_TEST_API_KEY"),
                model_max_length=128,
                handling_long_prompts="no_handling",
            )

        factory = api_factory
    else:
        raise AssertionError(f"No functional fixture for wrapper {spec.name}")
    return replace(base, name=spec.name, model_wrapper_factory=factory, reference_model_wrapper_factory=factory)
