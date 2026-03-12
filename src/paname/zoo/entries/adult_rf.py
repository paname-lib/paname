# paname/zoo/entries/adult_rf.py
"""
Adult Census + RandomForest — tabular baseline.

For sklearn compute is done on the fly, trained models are not stored.
"""

from paname.zoo.providers.sklearn import reg

"""
entry = zoo_entry_from_sklearn(
    name="adult-rf-overfit",
    dataset_loader="fetch_openml",
    dataset_kwargs={"data_id": 1590},  # Adult dataset
    modality="tabular",
    task="classification",
    description="RandomForest on Adult Census, deliberately overfitted. " "Loss-based MIA should achieve AUC > 0.65.",
    tags=["lightweight", "ci", "overfitted", "tabular"],
    expected_metrics={"loss_mia_auc": 0.65},
) """


register_zoo_entry(entry,
                   
        train_fn: Callable, # to train fresh if no pickle
        # Dataset
        _load_target_model_dataset: Callable[[], Any],
        _target_model_train_test_split: np.ndarray | None, 
        _load_population_dataset: None,
        # target model & wrapper
        _load_wrapper: Callable[[Any], AbstractEstimator],
                   )
