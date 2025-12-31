import json
import logging
import logging.config
from collections.abc import Sequence
from typing import Any

import numpy as np
from datasets import Dataset as ArrowDataset
from sklearn.datasets import make_regression
from sklearn.ensemble import RandomForestRegressor
from torch.utils.data import DataLoader

from paname.config import env_config
from paname.estimator.base import LossEstimator
from paname.io.dataset import MIADataset
from torch.utils.data import DataLoader
from paname.attacks.mia.loss_mia import LossMIA

ScikitBatch = tuple[np.ndarray, np.ndarray]
BatchLoss = Sequence[float]


class ScikitLearnRegressionLossEstimator(LossEstimator):
    def __init__(self, model):
        self.model = model

    def get_loss(self, batch: ScikitBatch) -> BatchLoss:
        """Assumes a batch is consistent with an iteration yield of the associated dataloader.
        User choose what is loss."""

        x, y = batch
        y_hat = self.model.predict(x)
        return list((y - y_hat) ** 2)

# Function to build dataloader (returns X,y tuples)
def get_dataloader(dataset: MIADataset, batch_size=32):
    def data_collate(batch: Any) -> ScikitBatch:  # TODO type the raw Arrow dataset batch ?
        
        raw_x = [item["x"] for item in batch]
        raw_y = [item["y"] for item in batch]
        
        x_batch = np.stack(raw_x)
        y_batch = np.stack(raw_y)
        
        return {"x": x_batch, "y": y_batch, "raw_data": raw_x}

    arrow_dataset = dataset.huggingface_dataset
    arrow_dataset = arrow_dataset.with_format("numpy")
    return DataLoader(arrow_dataset, batch_size=batch_size, collate_fn=data_collate)  # type: ignore



def train_target_model(X, y):  # TODO this is not a dataloader !!!
    target_model = RandomForestRegressor(max_depth=2, random_state=0)
    target_model.fit(X, y)
    return target_model


# MIA Setup

# Full data distribution
regression = make_regression(random_state=42)  # type: ignore
X_train: np.ndarray = regression[0]  # type: ignore
y_train: np.ndarray = regression[1]  # type: ignore
dataset = ArrowDataset.from_dict({"x": X_train, "y": y_train})
# Add the membership information and build the MIADataset
dataset = dataset.map(lambda sample: {"membership": 1})
dataset = MIADataset(dataset)
dataloader = get_dataloader(dataset)

# Model
user_model = train_target_model(X_train, y_train)
custom_wrapped_model = ScikitLearnRegressionLossEstimator(user_model)

# MIAs
from paname.attacks.mia.neighborhood_mia import NeighborhoodMIA
class Perturber:
    def perturb(self, x):
        return x + np.random.normal(0,1)
def preprocess(x):
    return x
mia_neighbor = NeighborhoodMIA(
    estimator=custom_wrapped_model,
    perturber=Perturber(),
    preprocess_fn=preprocess,
    num_neighbors=3
)


# Run MIA
attacks = [mia_neighbor, LossMIA(custom_wrapped_model)]#, RMIA(target, ref)]

for attack in attacks:
    attack.fit_mia(dataloader)

for batch in dataloader:
    results = {type(a).__name__: a._compute_batch_mia_score(batch) for a in attacks}
    print(results)
    
    
    


