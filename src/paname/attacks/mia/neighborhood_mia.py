import torch
import numpy as np
from typing import Callable, Protocol, List, Any

from paname.attacks.mia.abstract_mia import AbstractMIA
from paname.io.dataset import RichBatch
from paname.estimator.base import LossEstimator

class Perturber(Protocol):
    def augment(self, batch: RichBatch) -> RichBatch:
        """Takes a batch, returns a new batch of 'neighbors'."""
        ...

class NeighborhoodMIA(AbstractMIA[RichBatch]):
    def __init__(
        self, 
        estimator: LossEstimator, 
        perturber: Perturber, 
        preprocess_fn: Callable[[List[Any]], Any],
        num_neighbors: int = 10,
        chunk_size: int = 64
    ):
        """
        Args:
            estimator: Provides the get_loss() method.
            perturber: Logic to generate variations of raw data.
            preprocess_fn: The ModelBuilder's logic to turn raw data into model_inputs.
            num_neighbors: How many neighbors to generate per sample.
            chunk_size: Sub-batch size to avoid GPU Out-of-Memory.
        """
        super().__init__(estimator)
        self.perturber = perturber
        self.preprocess_fn = preprocess_fn
        self.num_neighbors = num_neighbors
        self.chunk_size = chunk_size

    @property
    def is_stateful(self) -> bool:
        return False  # Neighborhood MIA is typically threshold-based/stateless

    def _compute_batch_mia_score(self, batch: RichBatch) -> torch.Tensor:
        # 1. Get original loss [Batch_Size]
        original_loss = self._estimator.get_loss(batch)
        
        # 2. Generate Neighbors [Batch_Size * num_neighbors]
        # The perturber returns raw data variations
        neighbors_raw = self.perturber.perturb(batch["raw_data"], n=self.num_neighbors)
        
        # 3. Process and Score neighbors in chunks to save VRAM
        all_neighbor_losses = []
        
        # We process 'chunk_size' neighbors at a time
        for i in range(0, len(neighbors_raw), self.chunk_size):
            chunk = neighbors_raw[i : i + self.chunk_size]
            
            # Re-preprocess using the user's ModelBuilder logic
            chunk_inputs = self.preprocess_fn(chunk)
            
            # Get loss for this chunk
            with torch.no_grad():
                loss = self._estimator.get_loss(chunk_inputs)
                all_neighbor_losses.append(loss)
        
        # 4. Aggregation
        neighbor_loss_tensor = torch.cat(all_neighbor_losses) 
        
        # Reshape to [Batch_Size, num_neighbors]
        neighbor_loss_tensor = neighbor_loss_tensor.view(len(original_loss), self.num_neighbors)
        
        # Compute mean neighbor loss per sample
        avg_neighbor_loss = neighbor_loss_tensor.mean(dim=1)

        # Score = Neighbor_Loss - Original_Loss
        # High positive score = Likely Member
        return avg_neighbor_loss - original_loss