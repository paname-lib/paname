
def zoo_entry_from_torchvision(
    name: str,
    model_fn: str, # e.g. "resnet18"
    weights: str | None, # e.g. "IMAGENET1K_V1"
    dataset_cls: str, # e.g. "CIFAR10"
    wrapper_class: str = "PytorchImageClassifier",
    **card_kwargs,
) -> ZooEntry:
"""Build a ZooEntry from torchvision models + datasets."""

def _load_model():
import torchvision.models as models
model_factory = getattr(models, model_fn)
w = getattr(models, weights) if weights else None
return model_factory(weights=w)

def _load_dataset():
import torchvision.datasets as datasets
ds_class = getattr(datasets, dataset_cls)
return ds_class(root="~/.cache/paname/zoo", download=True)

# ... rest follows same pattern