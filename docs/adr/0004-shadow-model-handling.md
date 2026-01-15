<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->


# ADR-004: Shadow Model Handler

**Status:** In Discussion
**Date:** 2026-01-14



## Discussion 2026-01-15 

- `train_fn` encapsulate all information provided by the user on the model (archi, hyperparameter, cloning ...), externalized from Paname.
- **Let user provide its own shadow models** : because probably less complicated to re-run in its own infrastructure in **conformity-check process**. Full shadow training in Paname would be more relevant for the **auditor process**.
  - Providing signal only could be achieved via PrecomputedWrapper (maps).
  - alleviates complex multi-GPU issues
- Focus on incremental elements to ShadowModelPool, which is then first a **typing** of requirements for the shadow models
provided by the user.
    - need resampling info (a util in Paname)
    - need signal access via wrapper (same as target model)
    - need scripts !
    - no need for load/save at first
    - no need for caching at first
- When training our own shadow models, rely on ml-ops popular libs ?
(MMLab, Huggingface, Tf Hub, Pytorch Hub, TorchVision)


```python
# User provided
class MyWrapper(LogitsEstimator):
    """ Target estimator wrapper that is also used with shadow models"""
    def get_logits(batch) -> BatchLogitsT:

# Train / Load / Save : Basic ML-ops tasks. In the same object ?
def train_fn(model, dataloader) -> model:
    """ /!\ consistency of preprocessing """
def save(model) -> None:
def load(model) -> model:

# ShadowModelPool
class ShadowModelPool(Generic[BatchT]):

    def __init__(
        set_of_wrapped_trained_models: list[BaseEstimator], 
        membership_mask: np.ndarray):
        self._shadow_model_pool = set_of_wrapped_trained_models #TODO wrapped or not ?
        self.n_shadow_models = len(set_of_wrapped_trained_models)
        self._membership_mask =_membership_mask # length is size of population dataset

    # TODO LATER : also a method to build from config to fit internally models in the BB auditing setup.

    def query_batch_signal(batch: batchT, signal_extractor_fn) -> BatchLossT:
        """ 
        Generates an empirical distribution of dimension K+1 by computing each wrapped shadow model of dimension K.
        E.g. for the loss K=1, signal_extractor_fn calls wrapped_model.get_loss

        # TODO for a specific model or all model ?
        # TODO cache signals when big ?
        # TODO lazy wrapper for now

        Returns :
            np.ndarray of shape (batch_size, self.n_shadow_models)
        """
        
        # For each shadow model
            # Load model from path
            # Compute signal on model knowing wrapper + which get_signal to call

    @property
    def get_membership_mask(self) -> np.ndarray:
        """ 
        Returns : 
            boolean np.ndarray of shape (shadow_dataset_length, self.n_shadow_models)"""

```








## Context

Some MIA attack rely on training models in a similar fashion to the target model, to extrapolate the behaviour of shadow models to
the target model [1,2]. This has 2 main advantages :
- works even if we have unlabeled data : a "population" dataset without membership information
- bagging strategy to reduce variance (in RMIA each sample used in training of half of shadow models) 

## Decisions made so far related to the Shadow Model Handler

- User provides `ModelFactory` and `train_fn`: because it is very hard to guess out of the blue. (We still can provide some native support/coverage in simple cases (scikit-learn), but this a coverage issue unrelated to this issue).

  
## Feature we expect in practice

When it is used
- during MIA fit_mia() : Offline case, done ONCE
- durint MIA compute_mia_score(): Online case, done FOR EACH SAMPLE ($$$)

Features
- resampling (e.g. RMIA sampling)
- train a set of model 
- keeping track of which sample were used on which model (mask)
- load/save shadow models
- access signals of these models (as similar as possible to the single target model case)

Optional features
- cache computations (e.g. llm logits)
- checkpoints (during fit that might crash to keep current results)


**Open questions**

- Do we use also ShadowModelPool in the case of a single Reference model (maybe subclass ?)
- Do we let the advanced user customize the ShadowModelHandler to best reflect its training strategy ?
- Is load/save single mdoels in the wrapper ? Or another object ?

## Propositions



User provided (or may be natively supported in simple cases)

```python

class MyWrapper(LogitsEstimator):
    """ Target estimator wrapper that is also used with shadow models"""
    def get_logits(batch) -> BatchLogitsT:

class ModelFactory():
    @staticmethod
    def build_model()
    ...
    return MyWrapper(target_model)

def train_fn(model, dataloader):
    """ PyTorch, Scikit-Learn, TensorFlow Keras), training mutates the object in-place, but functional frameworks (JAX/Flax) do not. Since we want to support also these frameworks, let's return the model object.
    
    /!\ dataloader must be consistent with dataset + dataloader_builder. 
        - Should it be explicit in the arguments ?
        - Hash the dataloader_builder ?
        - change dataloader_builder and rather use a preprocessingConfig inside ?
    
    """
    ...
    return model
```


Singleton (or Pool ?) (analogous LeakPro), which seems well suited for offline case. For online case less clear : then 2 different singletons.


```python

class ShadowModelSettings(BaseModel):
    n_shadow: int = Field(default=8, ge=1)
    resampling: Literal["kfold", "bootstrap", "balanced"] = "balanced"
    parallel_training: bool = False


TrainFn = Callable[[Any, Any], None] 

class ShadowModelPool(Generic[BatchT]):

    def __init__(self, 
    model_factory: ModelFactory, 
    train_fn: TrainFn, 
    save_fn,
    load_fn,
    shadow_model_settings: ShadowModelSettings):
        self.model_factory = model_factory
        self.train_fn = train_fn
        self.n_shadow_models = shadow_model_settings.n_shadow
        self._shadow_model_pool = []
        self._sampled_indices_shadows = None

    @classmethod
    def from_pretrained(cls, set_of_wrapped_trained_models: list[BaseEstimator], sampled_indices_shadows: np.ndarray):
        # TODO also the train_fn, model_factory & n_shadow_models or not needed in this case ?
        self._shadow_model_pool = set_of_wrapped_trained_models
        self._sampled_indices_shadows = sampled_indices_shadows

    def save_pool(self, directory: str):
        """ Saves model paths, masks + metadata"""

    def load_pool(self, directory: str):
        ...

    def fit(self, dataset: Any, dataloader_builder: Callable) -> None:
        """ Train self.n_shadow_models shadow models. /!\ Multi-GPU ???"""

        sampled_indices_shadows = self._sample_shadow() #TODO utils or in the class ?
        self._sampled_indices_shadows = sampled_indices_shadows

        for i in range(self.n_shadow_models):
            # Get fro ith shadow model
            wrapped_model = self.factory.create_model()
            sampled_indices = sampled_indices_shadows[i]
            dataloader = dataloader_builder(dataset[s])
            # Train
            model = self.train_fn(wrapped_model.model, dataloader)
            # Register
            self._shadow_model_pool.append(model) #TODO here Wrapper(model) or raw model ?

    def query_batch_signal(batch: batchT, signal_extractor_fn) -> BatchLossT:
        """ 
        Generates an empirical distribution of dimension K+1 by computing each wrapped shadow model of dimension K.
        E.g. for the loss K=1, signal_extractor_fn calls wrapped_model.get_loss

        # TODO cache signals when big ?
        # TODO lazy wrapper for now

        Returns :
            np.ndarray of shape (batch_size, self.n_shadow_models)
        """
        def query_signals(self, dataset, loader_builder, extractor_fn):

            default_wrapper = self.factory.create_model()
            default_model = default_wrapper.model

            for path in self.model_paths:
                # Load model from path
                # Compute signal on model knowing wrapper + which get_signal to call


    def get_membership_mask(self) -> np.ndarray:
        """ 
        Returns : 
            boolean np.ndarray of shape (shadow_dataset_length, self.n_shadow_models)"""

```

## Alternatives

Wrapper class
  - do we store raw models or wrapped models ?
  - Wrapper class is not passed through the Factory, it is passed either at 
    - `__init__` 
    - `fit`
    - `query_batch_signal` 





## Related work

### What other MIA python libs did

- ART [5] : clone_for_reditting() with prototype design pattern. ART does not implement specific handler for shadow models, and assumes a default training loop is enough (more scikit-learn oriented) :
- leakPro [4] implements a shadow model handler for pytorch, where user provides the training loop (pytorch oriented)
- Facebook Privacy Guard [3] assumes shadow model training is done outside the MIA library, and user can be trusted to yield the right extracted signals.

### On the necessity to have the true `train_fn`

Intuitively we need the true `train_fn`, but even if we have it the data will still be different (e.g. dataset length) which might impact performance, thus necessitate close monitoring. This belief is nuanced by [6], **exact hyperparameter might not be needed.**

## Ressources

- [1] : Low-Cost High-Power Membership Inference Attacks (2023)
- [2] : Membership Inference Attacks Against Machine Learning Models (2017)
- [3] : https://github.com/facebookresearch/PrivacyGuard
- [4] : https://github.com/aidotse/LeakPro
- [5] : https://code.peren.gouv.fr/peren/2025-paname/adversarial-robustness-toolbox
- [6] : Scalable Membership Inference Attacks via Quantile Regression
