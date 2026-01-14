<!--
# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: MIT
-->


# ADR-004: Shadow Model Handler

**Status:** In Discussion
**Date:** 2026-01-14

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


Pool design pattern (singleton extension to handling multiple sub-objects) for the offline case. For online a bit less relevant,
but stick to same for consistency ?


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
