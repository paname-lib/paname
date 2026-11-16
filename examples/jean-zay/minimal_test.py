# SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset
from tqdm import tqdm

from paname.extraction_techniques.mia.attack_model import DirectAttackModelMIA
from paname.io.torch import make_torch_mia_inputs
from paname.metrics.mia import MIAResult
from paname.reporting import generate_mia_report
from paname.signal_extraction.extractors import LogitsExtractor
from paname.signal_extraction.model_wrappers.base import LogitsModelWrapper


RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)

TEST_MODE = os.environ.get("PANAME_TEST_MODE") == "1"
N_SAMPLES = 100 if TEST_MODE else 1000
N_EPOCHS = 10 if TEST_MODE else 100

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"Detected GPU {i}: {torch.cuda.get_device_properties(i).name}")


def generate_synthetic_timeseries(n_samples=1000, seq_length=100, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    X = np.zeros((n_samples, 1, seq_length))  # Shape: (Batch, Channels, Timesteps)
    y = np.zeros(n_samples)

    time = np.linspace(0, 10, seq_length)

    for i in range(n_samples):
        # High noise forces the model to memorize/overfit
        noise = rng.normal(0, 1.5, seq_length)

        if i % 2 == 0:
            X[i, 0, :] = np.sin(time) + noise
            y[i] = 0
        else:
            X[i, 0, :] = np.cos(time) + noise
            y[i] = 1

    return torch.tensor(X, dtype=torch.float32).to(DEVICE), torch.tensor(y, dtype=torch.long).to(DEVICE)


X_all, y_all = generate_synthetic_timeseries(n_samples=N_SAMPLES)
X_train, y_train = X_all[: N_SAMPLES // 2], y_all[: N_SAMPLES // 2]  # Members
X_test, y_test = X_all[N_SAMPLES // 2 :], y_all[N_SAMPLES // 2 :]  # Non-Members


# Simple 1D CNN Target Model
class TargetModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # Flattens the time dimension
        )
        self.fc = nn.Linear(32, 2)  # 2 Classes

    def forward(self, x):
        x = self.conv(x)
        x = x.squeeze(2)
        return self.fc(x)


target_model = TargetModel().to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(target_model.parameters(), lr=0.005)

# Train the target model (force it to overfit!)
print("Training Target Model...")
for _epoch in tqdm(range(N_EPOCHS)):
    optimizer.zero_grad()
    outputs = target_model(X_train)
    loss = criterion(outputs, y_train)
    loss.backward()
    optimizer.step()

with torch.no_grad():
    train_acc = (target_model(X_train).argmax(1) == y_train).float().mean()
    test_acc = (target_model(X_test).argmax(1) == y_test).float().mean()
    print(f"Target Model Train Accuracy: {train_acc:.2f}")
    print(f"Target Model Test Accuracy:  {test_acc:.2f}")
    # If Train is ~1.00 and Test is ~0.60, the model is vulnerable to MIA!


train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)
mia_dataset, dataloader_builder = make_torch_mia_inputs(train_dataset, test_dataset, batch_size=32, seed=RANDOM_SEED)

# The dataloader yields PyTorch tensors directly.
batch = next(iter(dataloader_builder(mia_dataset)))
features, labels = batch
print("Batch features shape:", features.shape)  # Expect (32, 1, 100)
print("Batch labels shape:", labels.shape)  # Expect (32,)


class MyCustomWrapper(LogitsModelWrapper):
    """Wrapper encore model signal extraction capacity, that MIA can exploit."""

    def __init__(self, model):
        self.model = model
        self.model.eval()

    def get_logits(self, batch) -> np.ndarray:  # signals are expected to be numpy arrays
        features, _ = batch
        return self.model(features.float()).detach().cpu().numpy()


mycustom_wrapper = MyCustomWrapper(target_model)
mycustom_wrapper.get_logits(batch)


membership_audit = mia_dataset.membership  # Ground truth for evaluation

mia = DirectAttackModelMIA(mycustom_wrapper, LogitsExtractor())

mia.fit_mia(mia_dataset, dataloader_builder)
mia_scores = mia.compute_mia_score(mia_dataset, dataloader_builder)

mia_results = MIAResult(membership_audit, mia_scores)

OUTPUT_DIR = "./output"

md_path = generate_mia_report(
    results={
        "DirectAttackModelMIA": mia_results,
    },
    output_dir=OUTPUT_DIR,
    filename="mia_clm_report",
    title="MIA CLM Report — Synthetic Time series Classification",
    generated_by="examples notebook",
    target_model_name="cnn_1D_time_series",
    model_wrapper="CustomWrapperTimeSeries",
    random_state=RANDOM_SEED,
)
