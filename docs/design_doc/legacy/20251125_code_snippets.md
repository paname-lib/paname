<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->

# Paname adapters


## Paname data adapters

```python

class Dataset
    def __iter__(i):
        return self.x[i], self.y[i] # For classification, regression. For generation y is None (/!\ Dataloader). And for other tasks such as OD ?

class OnDiskDataset(Dataset): # Text (Huggingface), Image, Video (Torch)

class OnMemoryDataset(Dataset): # Numpy arrays

dataloader = torch.utils.data.Dataloader(dataset)
```

## Paname model adapters

```python
class WrappedTargetModel():
    targetmodel: Any
    trainer: None

    # For data preprocessing/augmentation homogeinization (if not done in the dataset)
    def _preprocess(x, y):

    # Model instrumentation
    def train_shadow(dataloader): # Defined only if trainer was provided via the user ?
        if self.trainer is not None: self.trainer(dataloader)

    # Signals
    def get_loss(x, y):
    def get_probabilities(x):
```

- Multiple inheritance/Mixins (for initial coverage), Protocol (for custom model), or both ? 
- LeakPro : handles loading model classes from files via importlib

# Internal Paname

## Attacks

### Threat Models (for compatibility checks)

```python
ModelAccess = Literal[OpenWeights, ClosedWeights]
DataKnowledge = Literal[OOD, CONNEX, ID, MEMBERS]
# ModelKnowledge = Literal[OpenSource, ClosedSource]

@dataclass
class ComputationalBudget:
    shadow_models: bool
    model_size: int
    api_queries: bool
    ...

@dataclass
class ThreatModel:
    data_knowledge: DataKnowledge 
    model_access: ModelAccess # For signals
    # model_knowledge: ModelKnowledge # For model instrumentation
    can_retrain_shadow: bool
    computational_budget: Optional[ComputationalBudget]
```


### Attack examples

```python
class RMIAConfig(BaseModel) # (cf LeakPro)
    num_shadoow_models: int
    online: bool
    gamma: float

@dataclass
class RMIAAttackCard():
    paper_link:str = "https://arxiv.org/abs/2312.03262"
    paper_original_code: str = "https://github.com/privacytrustlab/ml_privacy_meter/"
    threat_model = ThreatModel(
        data_knowledge="ID", 
        ModelAccess="ClosedWeights", 
        can_retrain_shadow=True)
    model_signal_requirement = [ModelProbabilities]
    model_instrumentation_requirement = [train_shadow()]


class RMIA(MIA):
    attack_card: RMIAAttackCard
    config: RMIAConfig
    
    def fit(dataloader):
        ...
        self.shadow_models = [self.wrapped_target_model.train_shadow(dataloader) for i in range(self.config.num_shadow_models)]
        ...
        model_probabilities_target = ModelProbabilities(self.wrapped_target_model, dataloader)
        model_probabilities_shadows = [ModelProbabilities(shadow_model, dataloader) for shadow_model in self.shadow_models]
        ...

    def predict(dataloader):
        ...
        model_probabilities_target = ModelProbabilities(self.wrapped_target_model, dataloader)
        model_probabilities_shadows = [ModelProbabilities(shadow_model, dataloader) for shadow_model in self.shadow_models]
        ...


@dataclass
class RMIAAttackCard():
    paper_link:str = "https://arxiv.org/abs/2311.06062"
    paper_original_code: str = "https://github.com/tsinghua-fib-lab/ANeurIPS2024_SPV-MIA"
    threat_model = ThreatModel(
        data_knowledge="Connex", 
        ModelAccess="ClosedWeights", 
        can_retrain_shadow=True)
    model_signal_requirement = [ModelLoss]
    model_instrumentation_requirement = [generate(), finetune_shadow()]


class SPVMIA(MIA):
    attack_card: SPVMIAAttackCard
    config: SPVMIAConfig
    
    def fit(dataloader):
        ...
        # Generate Data via the (wrapped) target model
        dataloader_shadow = Dataloader([self.wrapped_target_model.generate(text) for text in dataloader])
        # Train unique shadow model on these data
        self.reference_model = self.wrapped_target_model.finetune_shadow(dataloader_shadow)
        ...

    def predict(dataloader):
        ...
        model_probabilities_target = ModelLoss(self.wrapped_target_model, dataloader)
        model_probabilities_shadow = ModelLoss(self.reference_model, dataloader)
        return model_probabilities_target - model_probabilities_shadow
        ...


```

