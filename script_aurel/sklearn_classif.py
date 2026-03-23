from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import numpy as np
from datasets import Dataset as ArrowDataset
from torch.utils.data import DataLoader

from paname.io.dataset import MIADataset
from paname.signal_extraction.model_wrappers.sklearn import ScikitClassifierWrapper
from paname.extraction_techniques.mia.loss import LossMIA
from paname.metrics.mia import MIAResult
from paname.reporting import generate_mia_report

import os
print(os.getcwd())

# 1. Create a synthetic dataset designed to encourage overfitting
# - 200 samples, 50 features, 40 informative features (high-dimensional for few samples)
# - Binary classification
X, y = make_classification(
    n_samples=2000,
    n_features=50,
    n_informative=40,
    n_redundant=5,
    n_classes=2,
    random_state=42
)

# 2. Split into train and test sets (50% split for clarity in overfitting demonstration)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.5, random_state=42
)

# 3. Train a Decision Tree with no restrictions (deep tree -> overfitting)
clf = DecisionTreeClassifier(max_depth=None, min_samples_split=2, random_state=42)
# clf = RandomForestClassifier()
clf.fit(X_train, y_train)

# 4. Evaluate performance
train_acc = accuracy_score(y_train, clf.predict(X_train))
test_acc = accuracy_score(y_test, clf.predict(X_test))

print(f"Train Accuracy: {train_acc:.2f}")
print(f"Test Accuracy: {test_acc:.2f}")

# 5. MIA Dataset preparation

# Arrow Dataset Tabular
m_train = np.ones(len(y_train), dtype=int)
m_test = np.zeros(len(y_test), dtype=int)
X = np.concatenate([X_train, X_test], axis=0)
y = np.concatenate([y_train, y_test], axis=0)
m = np.concatenate([m_train, m_test], axis=0)

dataset = ArrowDataset.from_dict({"x": X, "y": y,
                                 "membership": m})
dataset = MIADataset(dataset)


def make_dataloader(dataset: MIADataset) -> DataLoader:
    def collate(items):
        return np.array([item["x"] for item in items]), np.array([item["y"] for item in items])
    return DataLoader(dataset.huggingface_dataset, batch_size=32, shuffle=False, collate_fn=collate)


# 6. MIA

model_wrapper = ScikitClassifierWrapper(clf)
my_mia = LossMIA(model_wrapper)
my_mia.fit_mia(dataset, make_dataloader)
mia_scores = my_mia.compute_mia_score(dataset, make_dataloader)
mia_results = MIAResult(m, mia_scores)
print(mia_results)

md_path = generate_mia_report(
    results={
        "LossMIA": mia_results,
    },
    output_dir="./script_aurel/",
    title="MIA Report — Synthetic Classification",
    target_model_name=type(clf).__name__,
)
print(f"Report written to: {md_path}")

print(mia_scores[:10])
print(mia_scores[-10:])
