# ADR 0001: Estimator Access Mixins

## Status

Accepted

## Context

Paname needs to audit machine learning models with varying levels of access. Different membership inference attacks (MIA) require different capabilities:

- **Loss-based attacks** (e.g., threshold attacks): need `get_loss()`
- **Logits-based attacks** (e.g., confidence attacks): need `get_logits()`
- **Gradient-based attacks**: need `get_loss_gradients()`
- **Label-only attacks**: need only `get_prediction()`

We need a way to:
1. **Enforce** that model wrappers implement the methods required by specific attacks
2. **Document** what access level an attack requires
3. **Allow composition** for wrappers that provide multiple access types
4. **Support type checking** so mismatches are caught early

### Alternatives Considered

**Option A: Single monolithic `Estimator` class**
- All methods in one class, raise `NotImplementedError` for unsupported ones
- Rejected: Runtime errors, no type safety, unclear what's actually supported

**Option B: `typing.Protocol` (structural subtyping)**
- Duck typing: any class with `get_loss()` satisfies `LossEstimator`
- Rejected: No enforcement to inherit, easy to accidentally satisfy, less explicit

**Option C: Abstract base classes as mixins (chosen)**
- Explicit inheritance required
- Type checkers verify implementation
- Composable via multiple inheritance

## Decision

Use abstract base classes (ABCs) as composable mixins to encode model access capabilities.

```python
class LossEstimator(ABC, Generic[BatchT, BatchLossT]):
    @abstractmethod
    def get_loss(self, batch: BatchT) -> BatchLossT: ...

class LogitsEstimator(ABC, Generic[BatchT, BatchLogitsT]):
    @abstractmethod
    def get_logits(self, batch: BatchT) -> BatchLogitsT: ...
```

Wrappers inherit from the mixins they implement:

```python
class TorchClassifierWrapper(LossEstimator[TorchBatch, TorchBatchLoss],
                              LogitsEstimator[TorchBatch, TorchBatchLogits]):
    def get_loss(self, batch): ...
    def get_logits(self, batch): ...
```

Attacks declare their requirements via type hints:

```python
def threshold_attack(estimator: LossEstimator, data: DataLoader) -> float:
    for batch in data:
        losses = estimator.get_loss(batch)  # Type-safe
```

## Consequences

### Positive

- **Compile-time safety**: Type checkers catch missing implementations
- **Self-documenting**: Attack signatures show required access level
- **Composable**: Wrappers can implement any combination of interfaces
- **Framework-agnostic**: Generic types allow PyTorch, TensorFlow, sklearn wrappers

### Negative

- **Boilerplate**: Each access type needs its own ABC
- **Multiple inheritance**: Can be confusing for Python newcomers
- **No partial implementation**: Must implement all methods of inherited ABCs

### Neutral

- Wrappers must explicitly inherit (this is intentional for clarity)

## References

- [PEP 544 - Protocols](https://peps.python.org/pep-0544/) (considered but rejected)
- [ART Estimator Design](https://github.com/Trusted-AI/adversarial-robustness-toolbox/blob/main/art/estimators/classification/pytorch.py)
