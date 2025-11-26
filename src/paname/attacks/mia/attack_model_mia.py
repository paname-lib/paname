# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

from torch.utils.data import DataLoader

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.estimator.base_estimator import WrappedTargetModel


class AttackModelMIA(AbstractMIA):

    def __init__(self, wrapped_target_model: WrappedTargetModel):
        """
        self.wrapped_target_model = wrapped_target_model

        # Default for now
        from sklearn.ensemble import RandomForestClassifier
        self.classif_model = RandomForestClassifier()
        self.n_shadow = 5
        self.model_attack_signal = ModelLogits()
        self._is_fitted = False
        """

    def fit(
        self, dataloader: DataLoader, membership_label: list[bool] | None = None
    ):  # TODO or dataloader here ? What is the most relevant ???
        raise NotImplementedError

        # self._assert_dataset_compatibility(dataset)

        # # Get resampling indices for shadow models #TODO move in shadow model utils
        # from sklearn.model_selection import KFold

        # kf = KFold(n_splits=self.n_shadow)
        # shadow_indices = [(idx_in, idx_out) for (idx_in, idx_out) in kf.split(np.arange(len(dataset)))]

        # # Train shadow models #TODO utils like in LeakPro ?
        # shadow_models = []
        # for i, (idx_in, _) in enumerate(shadow_indices):
        #     shadow_model = self.wrapped_target_model.clone_for_refitting()  # TODO leakPro vs ART approaches here
        #     dataset_in = torch.utils.data.Subset(dataset, idx_in)
        #     shadow_model.fit(dataset_in)
        #     shadow_models.append(shadow_model)

        # # Transform to classification problem (our previous compute_features)
        # signals_in = [
        #     self.model_attack_signal(shadow_model, dataset.subset(in_idx))
        #     for shadow_model, (in_idx, _) in zip(shadow_models, shadow_indices)
        # ]
        # signals_out = [
        #     self.model_attack_signal(shadow_model, dataset.subset(out_idx))
        #     for shadow_model, (out_idx, _) in zip(shadow_models, shadow_indices)
        # ]

        # # fit classification model
        # self.classif_model.fit(signals_in + signals_out, [1] * len(signals_in) + [0] * len(signals_out))
        # self._is_fitted = True

    def predict(self, dataloader: DataLoader):
        raise NotImplementedError

        # signals = self.model_attack_signal(self.wrapped_target_model, dataset)
        # return self.classif_model.predict(signals)

    def _assert_dataset_compatibility(self, dataset):
        pass
