from __future__ import annotations
import json
import math
from dataclasses import dataclass
from typing import List, Tuple

def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    else:
        ez = math.exp(z)
        return ez / (1.0 + ez)

@dataclass
class LogisticRegressionScratch:
    n_features: int
    weights: List[float]
    bias: float

    @staticmethod
    def init(n_features: int) -> "LogisticRegressionScratch":
        return LogisticRegressionScratch(n_features=n_features, weights=[0.0]*n_features, bias=0.0)

    def predict_proba(self, x: Tuple[float, ...]) -> float:
        z = self.bias
        for wi, xi in zip(self.weights, x):
            z += wi * xi
        return sigmoid(z)

    def predict_label01(self, x: Tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def save_json(self, path: str) -> None:
        obj = {"n_features": self.n_features, "weights": self.weights, "bias": self.bias}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)

    @staticmethod
    def load_json(path: str) -> "LogisticRegressionScratch":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return LogisticRegressionScratch(
            n_features=int(obj["n_features"]),
            weights=[float(v) for v in obj["weights"]],
            bias=float(obj["bias"]),
        )

def train_logreg_gd(
    X: List[Tuple[float, ...]],
    y01: List[int],
    lr: float = 0.05,
    epochs: int = 1500,
    l2: float = 0.0,
) -> LogisticRegressionScratch:
    if not X:
        raise ValueError("Empty training set")
    n_features = len(X[0])
    model = LogisticRegressionScratch.init(n_features)

    n = len(X)
    for ep in range(epochs):
        dw = [0.0] * n_features
        db = 0.0
        loss = 0.0

        for xi, yi in zip(X, y01):
            p = model.predict_proba(xi)
            eps = 1e-12
            loss += -(yi * math.log(p + eps) + (1 - yi) * math.log(1 - p + eps))

            err = p - yi
            for j in range(n_features):
                dw[j] += err * xi[j]
            db += err

        if l2 > 0:
            for j in range(n_features):
                loss += 0.5 * l2 * model.weights[j] * model.weights[j]
                dw[j] += l2 * model.weights[j]

        loss /= n
        for j in range(n_features):
            dw[j] /= n
        db /= n

        for j in range(n_features):
            model.weights[j] -= lr * dw[j]
        model.bias -= lr * db

        if (ep + 1) % 300 == 0:
            print(f"epoch {ep+1:4d}/{epochs}  loss={loss:.4f}")

    return model
