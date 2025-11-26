# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT

if __name__ == "__main__":

    ###### 1. User Entry

    # Full data distribution
    from sklearn.datasets import make_classification

    X, y = make_classification(random_state=42)

    # Model training data
    X_train = X[: len(X) // 4]
    y_train = y[: len(X) // 4]

    # Attack training data (in this case separated data from same distribution)
    X_attack_fit = X[len(X) // 2 :]
    y_attack_fit = y[len(X) // 2 :]

    # To perform the audit
    X_attack_audit = X[: len(X) // 2]
    y_attack_audit = y[: len(X) // 2]
    I_attack_audit = [True] * (len(X) // 4) + [False] * (len(X) // 4)

    from sklearn.ensemble import RandomForestClassifier

    target_model = RandomForestClassifier(max_depth=2, random_state=0)
    target_model.fit(X_train, y_train)

    # Optionnaly use shadow model training
    def train_shadow(dataloader):
        X, y = dataloader.dataset.X, dataloader.dataset.y
        shadow_model = RandomForestClassifier(max_depth=2, random_state=0)
        shadow_model.fit(X, y)
        return shadow_model

    ###### 2. Paname Adapters

    ## Data Adapters
    from paname.io.dataset import OnMemoryDataset

    dataset_attack_fit = OnMemoryDataset(X_attack_fit, y_attack_fit)
    dataset_attack_audit = OnMemoryDataset(X_attack_audit, y_attack_audit)

    from torch.utils.data import DataLoader

    dataloader_attack_fit = DataLoader(dataset_attack_fit, batch_size=32, shuffle=False)
    dataloader_attack_audit = DataLoader(dataset_attack_audit, batch_size=32, shuffle=False)

    ## Model Adapters
    from paname.estimator.scikitlearn import ScikitLearnEstimator

    wrapped_target_model = ScikitLearnEstimator(target_model)

    ###### 3. Choose and Run Paname Attacks

    # Choose Attack
    from paname.utils import get_possible_mia

    possible_mia = get_possible_mia(wrapped_target_model, dataset_attack_fit, I_attack_audit)

    for mia_class in possible_mia:
        mia = mia_class(wrapped_target_model)

        # If needed
        if hasattr(mia, "fit"):
            mia.fit(dataloader_attack_audit)  # dummy fit fow now

        membership_scores_audit = mia.predict(dataloader_attack_audit)

        from paname.metrics import MIAMetrics

        metrics = MIAMetrics(I_attack_audit, membership_scores_audit)

        print(metrics)

    """
    # Run Paname Attack
    from paname.attacks.mia.mock_mia import MockMIA
    from paname.attacks.mia.loss_attack import LossMIA
    loss_mia = LossMIA(wrapped_target_model)
    mock_mia = MockMIA(wrapped_target_model)
    """
