# ------------------- Cache helpers ------------------- #

"""
 Two signal types are supported:
   - "tensor"   : np.ndarray with fixed per-sample shape (e.g. Loss is (N,), Logits is (N, C))
                  stored as .npy
   - "sequence" : list[np.ndarray] with variable per-sample length (e.g. CausalLogProbs)
                  stored as .npz with a flat array + offsets sidecar

 Signal naming convention:
   <model>_<signal>_<dataset>[_<dataset_option>]
   where <model> in {target, reference, ...}, <signal> in {loss, causal_probs, ...},
         <dataset> in {audit, calibration, ...}, optional <dataset_option> e.g. "neighbors".

 Layout:
   <_CACHE_PATH>/signals/<use_case_name>/
     target_loss_audit.npy           -- tensor (float32)
     reference_loss_audit.npy        -- tensor (float32)
     target_causal_probs_audit.npz   -- sequence: flat (float32), offsets (int64)


LATER : 
- via id or hash for model, dataset, ...

"""

from paname.config import _CACHE_PATH
import numpy as np
from pathlib import Path


def save_to_disk_tensor(path: Path, signal: np.ndarray) -> None:
    """ First tmp write to make sure data is correct when loaded."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, signal, allow_pickle=False)
    tmp.replace(path)

def load_from_disk_tensor(path: Path) -> np.ndarray:
    return np.load(path)


def save_to_disk_sequence(path: Path, arrays: list[np.ndarray]) -> None:
    flat = np.concatenate(arrays).astype(np.float32)
    offsets = np.cumsum([0] + [len(a) for a in arrays]).astype(np.int64)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, flat=flat, offsets=offsets)
    tmp.replace(path)


def load_from_disk_sequence(path: Path) -> list[np.ndarray]:
    z = np.load(path)
    flat, offsets = z["flat"], z["offsets"]
    return [flat[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]


if __name__ == "__main__":

    # Caching params used
    use_case_name = "test_caching"
    N = 4
    cache_dir = _CACHE_PATH / "signals" / use_case_name
    cache_dir.mkdir(exist_ok=True, parents=True)

    # Try to cache a tensor signal : np.ndarray
    target_loss_audit_path = cache_dir / "target_loss_audit.npy"
    target_loss_audit = np.random.normal(size=(N,1))
    save_to_disk_tensor(target_loss_audit_path, target_loss_audit)
    target_loss_audit_loaded = load_from_disk_tensor(target_loss_audit_path)
    print("Difference", sum((target_loss_audit - target_loss_audit_loaded)**2))

    # Try to cache a sequence signal : list[np.ndarray]
    target_causallogprobs_audit_path = cache_dir / "target_causallogprobs_audit.npy"
    target_causallogprobs_audit = [np.random.normal(size=(np.random.randint(2,4))) for i in range(N)]
    save_to_disk_sequence(target_causallogprobs_audit_path, target_causallogprobs_audit)
    target_causallogprobs_audit_loaded = load_from_disk_sequence(target_causallogprobs_audit_path)
    print("Difference", sum([sum((seq_loaded-seq)**2) for seq_loaded, seq in zip(target_causallogprobs_audit_loaded, target_causallogprobs_audit)]))