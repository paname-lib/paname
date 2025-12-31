class RMIA(AbstractMIA[MIABatch]):
    def __init__(self, estimator, reference_estimator: BaseEstimator):
        super().__init__(estimator)
        self.ref_estimator = reference_estimator
        
    @property
    def requires_fitting(self) -> bool:
        # RMIA is "Stateful" because it needs to compute population statistics
        return True

    def _fit_logic(self, population_dataset: Dataset):
        # Compute the reference distribution (z-scores) on a public dataset
        self.stat_baseline = compute_stats(self.ref_estimator, population_dataset)