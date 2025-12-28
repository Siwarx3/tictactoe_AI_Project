from __future__ import annotations
import csv
import random
from typing import List, Tuple

FEATURE_COLS = [
    "f1_X_count",
    "f2_O_count",
    "f3_X_almost_win",
    "f4_O_almost_win",
    "f5_X_center",
    "f6_X_corners",
]

def load_dataset_csv(path: str) -> Tuple[List[Tuple[float, ...]], List[int]]:
    X: List[Tuple[float, ...]] = []
    y01: List[int] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            x = tuple(float(row[c]) for c in FEATURE_COLS)
            label = int(float(row["label"]))  # +1 or -1
            y01.append(1 if label == 1 else 0)
            X.append(x)
    return X, y01

def train_test_split(
    X: List[Tuple[float, ...]],
    y: List[int],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Tuple[float, ...]], List[int], List[Tuple[float, ...]], List[int]]:
    idx = list(range(len(X)))
    rnd = random.Random(seed)
    rnd.shuffle(idx)

    n_test = int(len(X) * test_ratio)
    test_idx = set(idx[:n_test])

    X_train, y_train, X_test, y_test = [], [], [], []
    for i in range(len(X)):
        if i in test_idx:
            X_test.append(X[i]); y_test.append(y[i])
        else:
            X_train.append(X[i]); y_train.append(y[i])
    return X_train, y_train, X_test, y_test

def accuracy(model, X: List[Tuple[float, ...]], y: List[int]) -> float:
    correct = 0
    for xi, yi in zip(X, y):
        pred = model.predict_label01(xi)
        correct += 1 if pred == yi else 0
    return correct / max(1, len(X))
