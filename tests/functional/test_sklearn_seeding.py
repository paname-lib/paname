# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

"""Target/shadow training seeds and CLI propagation on small sklearn use cases."""

from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import TensorDataset
from torchvision.transforms import Compose

from paname.io.dataset import DataLoader
from paname.io.sklearn import make_mia_dataset_sklearn
from paname.signal_extraction.extractors import LogitsExtractor
from paname.signal_extraction.model_wrappers.scikit_learn import ScikitClassifierWrapper
from paname_use_cases.utils.sklearn_helpers import build_sklearn_use_case


@pytest.mark.parametrize("nested", [False, True])
def test_use_case_seed_controls_target_and_shadow_training(tmp_path, nested):
    rng = np.random.default_rng(5)
    X, y = rng.normal(size=(160, 4)), np.tile([0, 1], 80)
    blueprint: BaseEstimator = RandomForestClassifier(n_estimators=5, max_depth=2)
    if nested:
        blueprint = Pipeline([("scale", StandardScaler()), ("forest", blueprint)])

    def run(seed, directory, run_seed=None):
        use_case = build_sklearn_use_case(
            "tiny",
            "forest",
            blueprint,
            ScikitClassifierWrapper,
            lambda: make_mia_dataset_sklearn(X[:80], y[:80], X[80:], y[80:]),
            seed=seed,
            n_shadow_models=4,
        )
        assert use_case.calibration_dataset_factory is not None
        assert use_case.shadow_model_pool_factory is not None
        audit = use_case.audit_dataset_factory()
        calibration = use_case.calibration_dataset_factory()
        pool = use_case.shadow_model_pool_factory(calibration, directory, run_seed)
        target_logits = np.concatenate(
            [use_case.model_wrapper_factory().get_logits(batch) for batch in use_case.dataloader_builder(audit)]
        )
        shadow_logits = np.stack(pool.get_signals(audit, use_case.dataloader_builder, LogitsExtractor()))
        return target_logits, shadow_logits, pool.resampling_details.membership_masks_array

    target, shadows, masks = run(0, tmp_path / "first")
    replay = run(0, tmp_path / "replay")
    for actual, expected in zip(replay, (target, shadows, masks), strict=True):
        np.testing.assert_array_equal(actual, expected)
    other_target, other_shadows, other_masks = run(1, tmp_path / "other")
    assert not np.array_equal(target, other_target)
    assert not np.array_equal(shadows, other_shadows)
    assert not np.array_equal(masks, other_masks)
    override_target, override_shadows, override_masks = run(0, tmp_path / "override", run_seed=1)
    np.testing.assert_array_equal(override_target, target)
    np.testing.assert_array_equal(override_shadows, other_shadows)
    np.testing.assert_array_equal(override_masks, other_masks)
    assert all(
        value is None
        for name, value in blueprint.get_params(deep=True).items()
        if name.split("__")[-1] == "random_state"
    )


def test_shadow_training_accepts_estimator_without_random_state(tmp_path):
    X = np.arange(64).reshape(32, 2)
    y = np.tile([0, 1], 16)
    use_case = build_sklearn_use_case(
        "tiny",
        "neighbors",
        KNeighborsClassifier(n_neighbors=1),
        ScikitClassifierWrapper,
        lambda: make_mia_dataset_sklearn(X[:16], y[:16], X[16:], y[16:]),
        seed=0,
        n_shadow_models=2,
    )
    assert use_case.calibration_dataset_factory is not None
    assert use_case.shadow_model_pool_factory is not None
    pool = use_case.shadow_model_pool_factory(use_case.calibration_dataset_factory(), tmp_path)
    assert pool.n_shadow == 2


@pytest.mark.parametrize("seed,expected", [(None, 73), (0, 0), (1234, 1234)])
def test_cli_seed_reaches_attack_shadow_factory_and_report(monkeypatch, tmp_path, seed, expected):
    from paname.scripts import mia

    use_case = Mock(seed=73, target_model_name="tiny")
    monkeypatch.setattr(mia, "FILTERED_PANAME_USE_CASE_REGISTRY", {"SKLEARN_CLASSIFIER_SYNTHETIC": use_case})
    monkeypatch.setattr(mia, "_CACHE_PATH", tmp_path)
    audit = Mock(return_value={})
    report = Mock()
    monkeypatch.setattr(mia, "run_mia_audit", audit)
    monkeypatch.setattr(mia, "generate_mia_report", report)
    mia.run("SKLEARN_CLASSIFIER_SYNTHETIC", ["direct-attack-model"], output_dir=tmp_path, seed=seed)
    use_case.shadow_model_pool_factory.assert_called_once_with(
        use_case.calibration_dataset_factory.return_value, tmp_path / "SKLEARN_CLASSIFIER_SYNTHETIC", expected
    )
    assert audit.call_args.kwargs["mia_list"][0].seed == expected
    assert report.call_args.kwargs["random_state"] == expected


def test_sklearn_use_case_preserves_legacy_random_state_keyword():
    kwargs: dict[str, Any] = dict(
        dataset_name="tiny",
        model_name="neighbors",
        model_blueprint=KNeighborsClassifier(),
        wrapper_class=ScikitClassifierWrapper,
        dataset_factory=Mock(),
    )
    with pytest.warns(DeprecationWarning, match="random_state"):
        use_case = build_sklearn_use_case(**kwargs, random_state=0)
    assert use_case.seed == 0
    with pytest.raises(ValueError, match="Pass only 'seed'"):
        build_sklearn_use_case(**kwargs, seed=0, random_state=1)


def test_cifar_training_replays_without_changing_global_rng(monkeypatch):
    from paname_use_cases import cifar10_mobilenet

    class TinyMobileNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.classifier = nn.Sequential(nn.Linear(4, 8))

        def forward(self, x):
            return self.classifier(x)

    monkeypatch.setattr(cifar10_mobilenet, "mobilenet_v3_small", lambda weights: TinyMobileNet())
    monkeypatch.setattr(cifar10_mobilenet, "_N_EPOCHS", 1)
    dataset = TensorDataset(torch.arange(32, dtype=torch.float32).reshape(8, 4) / 32, torch.arange(8) % 2)

    def train():
        return cifar10_mobilenet._train_mobilenet_model(
            DataLoader(dataset, batch_size=4, generator=torch.Generator().manual_seed(0))
        )

    state = torch.get_rng_state().clone()
    first, second = train().state_dict(), train().state_dict()
    assert all(torch.equal(first[name], second[name]) for name in first)
    assert torch.equal(state, torch.get_rng_state())


def test_cifar_training_dataloader_preserves_global_rng(monkeypatch):
    from paname_use_cases.utils import cifar10_helpers

    dataset = TensorDataset(torch.arange(4), torch.arange(4))
    monkeypatch.setattr(cifar10_helpers, "load_cifar10_train_dataset", lambda train: dataset)
    loader = cifar10_helpers.build_training_dataloader(4, 2, transform=Compose([]), seed=42)

    state = torch.get_rng_state().clone()
    assert torch.equal(torch.cat([batch[0] for batch in loader]), torch.arange(4))
    assert torch.equal(state, torch.get_rng_state())
