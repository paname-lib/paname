from typing import Any, Callable, Generic, TypeVar

from datasets import Dataset

from paname.attacks.mia.abstract_mia import AbstractMIA, MIAScore
from paname.attacks.mia.shadow_training import ReferenceManager, ReferenceModelResult
from paname.estimator.base import BatchT
from paname.io.dataset import DataloaderBuilder, MIADataset
from paname.signals import LossSignal, SignalExtractor


ShadowModelT = TypeVar("ShadowModelT")
AttackModelT = TypeVar("AttackModelT")


class ShadowMIA(AbstractMIA[BatchT, float], Generic[BatchT, ShadowModelT, AttackModelT]):
    def __init__(
        self,
        estimator: Any,
        shadow_training: ReferenceManager[ShadowModelT],
        attack_model: AttackModelT,
        attack_trainer: Callable[[AttackModelT, MIADataset], AttackModelT],
        attack_scorer: Callable[[AttackModelT, MIADataset], MIAScore],
        n_shadow_models: int = 10,
        signal_extractor: SignalExtractor | None = None,
    ) -> None:
        super().__init__(estimator)
        self.shadow_training = shadow_training
        self.attack_model = attack_model
        self.attack_trainer = attack_trainer
        self.attack_scorer = attack_scorer
        self.n_shadow_models = n_shadow_models
        self.signal_extractor = signal_extractor or LossSignal()

    def _create_signal_dataset(self, signals: list[float], labels: list[int]) -> MIADataset:
        ds = Dataset.from_dict({"signal": signals, "membership": labels})
        return MIADataset(ds)

    def fit_mia(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> None:
        # 1. Train shadow models (or retrieve reference models)
        shadow_results = self.shadow_training.run(mia_dataset, self.n_shadow_models)

        all_signals: list[float] = []
        all_labels: list[int] = []

        all_indices = set(range(len(mia_dataset)))

        for res in shadow_results:
            if res.indices is None:
                raise ValueError("ShadowMIA requires reference models with known training indices (shadow models).")

            in_indices = res.indices
            out_indices = list(all_indices - set(in_indices))

            # Compute signals for IN members
            in_dataset = mia_dataset.select(in_indices)
            in_loader = dataloader_builder(in_dataset)
            in_signals = self.compute_signal(in_loader, self.signal_extractor, estimator=res.model)

            # Compute signals for OUT members
            out_dataset = mia_dataset.select(out_indices)
            out_loader = dataloader_builder(out_dataset)
            out_signals = self.compute_signal(out_loader, self.signal_extractor, estimator=res.model)

            # Accumulate training data for attack model
            all_signals.extend(in_signals)
            all_labels.extend([1] * len(in_signals))

            all_signals.extend(out_signals)
            all_labels.extend([0] * len(out_signals))

        # 2. Wrap signals in MIADataset
        signal_dataset = self._create_signal_dataset(all_signals, all_labels)

        # 3. Fit attack model
        self.attack_model = self.attack_trainer(self.attack_model, signal_dataset)

    def compute_mia_score(self, mia_dataset: MIADataset, dataloader_builder: DataloaderBuilder[BatchT]) -> MIAScore:
        # 1. Compute signals on target dataset using target estimator
        dataloader = dataloader_builder(mia_dataset)
        signals = self.compute_signal(dataloader, self.signal_extractor, estimator=self.estimator)

        # 2. Create signal dataset
        # We preserve original membership labels if available, or just pass None/dummy if we don't care.
        # However, MIADataset wrapper enforces 'membership' column existence.
        # We can copy from original dataset.
        labels = mia_dataset.dataset["membership"]
        # Ensure labels length matches signals (it should)
        if len(labels) != len(signals):
            # Fallback if something is weird, though it shouldn't be
            labels = [0] * len(signals)

        signal_dataset = self._create_signal_dataset(signals, labels)

        # 3. Score using attack model
        return self.attack_scorer(self.attack_model, signal_dataset)
