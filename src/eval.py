from __future__ import annotations
import os
from typing import Callable, Tuple, Optional

from .heuristic import heuristic_score_x_perspective
from .features import extract_features, features_to_vector
from .ml.model import LogisticRegressionScratch

def ml_score_x_perspective(board: Tuple[str, ...], model: LogisticRegressionScratch) -> float:
    feat = extract_features(board)
    x = features_to_vector(feat)
    p_x_win = model.predict_proba(x)
    return 2.0 * p_x_win - 1.0  # [-1,+1]

def make_evaluator(mode: str, model_path: Optional[str] = None) -> Callable[[Tuple[str, ...]], float]:
    mode = mode.lower().strip()
    if mode == "heuristic":
        return heuristic_score_x_perspective
    if mode == "ml":
        if not model_path:
            raise ValueError("model_path required for ML mode")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}. Run: python train_model.py")
        model = LogisticRegressionScratch.load_json(model_path)
        return lambda board: ml_score_x_perspective(board, model)
    raise ValueError("mode must be 'heuristic' or 'ml'")
