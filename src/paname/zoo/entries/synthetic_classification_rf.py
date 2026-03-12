""" Synthetic binary classification + LogisticRegression — the simplest possible zoo entry. """


import numpy as np
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from torch.utils.data import Dataset
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.base import clone
from sklearn.base import BaseEstimator

from paname.zoo.base import ZooEntry, ZooEntryCard
from paname.zoo.utils import AuditSplit, split_single_pool
from paname.io.dataset import MIADataset
from paname.signal_extraction.estimators.sklearn import ScikitClassifier
from typing import Callable, Any, Sequence
from pathlib import Path
from datasets import Dataset as ArrowDataset

SEED = 42

# Dataset parameters
N_SAMPLES = 400

N_FEATURES = 20
N_INFORMATIVE = 3  
N_REDUNDANT = 2

# Split parameters
MEMBER_RATIO = 0.7

# Modelparameters
CLASSIFIER_MODEL_BLUEPRINT = RandomForestClassifier(max_depth=5, random_state=SEED)

## Dataset utils

# Utils to go from/to X,y,membership <--> MIADataset
def get_x_y_membership_from_mia_dataset(mia_dataset: MIADataset):
    X = np.stack(mia_dataset.huggingface_dataset.with_format("numpy")["x"])
    y = np.stack(mia_dataset.huggingface_dataset.with_format("numpy")["y"])
    membership = np.stack(mia_dataset.huggingface_dataset.with_format("numpy")["membership"])
    return X, y, membership

def get_mia_dataset_from_x_y_membership(X: np.ndarray, y: np.ndarray, membership: Sequence[bool]):
    # To arrow dataset with a membership columns
    dataset = ArrowDataset.from_dict({"x": X, "y": y, "membership": membership})
    # To MIA Dataset
    dataset = MIADataset(dataset)
    return dataset


## Utils with Dataloaders & Data creation

def make_dataloader(dataset: MIADataset) -> DataLoader:
    def collate(items):
        return np.array([item["x"] for item in items]), np.array([item["y"] for item in items])

def _make_data() -> tuple[np.ndarray, np.ndarray]:
    X, y = make_classification(
    n_samples=N_SAMPLES,
    n_features=N_FEATURES,
    n_informative=N_INFORMATIVE,
    n_redundant=N_REDUNDANT,
    n_clusters_per_class=2,
    random_state=SEED,
    )
    return X, y

## Utils for training models

def _train_model(X, y) -> BaseEstimator:
    clf = clone(CLASSIFIER_MODEL_BLUEPRINT)
    clf.fit(X, y)
    return clf


card = ZooEntryCard(
        name="synthetic-classification-rf",
        modality="tabular",
        task="classification",
        framework="sklearn",
        description=(
        "Synthetic binary classification (make_classification) "
        )
    )

# Generate Data
X, y = _make_data()
membership = list(np.random.binomial(1, MEMBER_RATIO, size=len(X)).astype(bool)) # User trained with 70% 30% split

def _load_target_model():
    return _train_model(X, y)

def _load_wrapper():
    return ScikitClassifier

def _load_target_model_dataset():
    return get_mia_dataset_from_x_y_membership(X, y, membership)

def _train_shadow(mia_dataset: MIADataset):
    # Train shadow trains from entire dataset apriori
    X, y, _ = get_x_y_membership_from_mia_dataset(mia_dataset)
    return _train_model(X, y)
    

synthetic_classification_randomforest = ZooEntry(
     card = card,
    _load_target_model=_load_target_model,
    _load_wrapper=_load_wrapper, # type: ignore
    _load_target_model_dataset=_load_target_model_dataset,
    _load_population_dataset= None,
    _train_shadow =_train_shadow, # to train shadow_model_pool on population dataset if relevant
)




if __name__ == "__main__":    
    
    print("coucou")
    
    # Try the Zoo use-case with Paname
    
    target_model = _load_target_model()
    


""" 


"""


"""
# —————————————————————————

# Zoo entry definition

# —————————————————————————


from paname.zoo.providers.sklearn import zoo_entry_from_sklearn

entry = zoo_entry_from_sklearn(
    name="synthetic-classification-rf",
    modality="tabular",
    task="classification",
    framework="sklearn",
    train_fn: Callable, # to train fresh if no pickle
    # Dataset
    _load_target_model_dataset: Callable[[], MIADataset], # _target_model_train_test_split: np.ndarray | None, 
    _load_population_dataset: Callable[[], MIADataset],
    # target model & wrapper
    _load_wrapper: Callable[[Any], AbstractEstimator],
    # _load_target_model =_load_target_model,
    #_load_target_model=_load_model,
    #_load_wrapper=_load_wrapper,
    #_load_dataset_audit=_load_dataset_audit,
    #_load_membership_mask=_load_membership_mask,
    #_train_shadow=_train_shadow,
)



# Numpy to Torch (if relevant)
class NumpyDataset(Dataset):

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]



"""