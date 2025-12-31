class ShadowModelMIA(AbstractMIA[MIABatch]):
    @property
    def requires_fitting(self) -> bool:
        return True

    def _fit_logic(self, dataset: Dataset, **kwargs):
        # 1. Split dataset into Shadow-In and Shadow-Out
        # 2. Train shadow models via self.trainer
        # 3. Train a meta-classifier on shadow model outputs
        self.attack_classifier = train_meta_classifier(...)

    def _compute_batch_mia_score(self, batch: MIABatch) -> torch.Tensor:
        # Use the trained meta-classifier to score the batch
        logits = self.estimator.get_logits(batch["model_inputs"])
        return self.attack_classifier.predict_proba(logits)