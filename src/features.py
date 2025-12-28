from __future__ import annotations
from typing import Dict, Tuple
from .game import WIN_LINES

def extract_features(board: Tuple[str, ...]) -> Dict[str, float]:
    # f1..f6 are aligned with your dataset columns
    x_count = sum(1 for c in board if c == "X")
    o_count = sum(1 for c in board if c == "O")

    x_almost = 0
    o_almost = 0
    for a,b,c in WIN_LINES:
        line = (board[a], board[b], board[c])
        if line.count("X") == 2 and line.count(" ") == 1 and line.count("O") == 0:
            x_almost += 1
        if line.count("O") == 2 and line.count(" ") == 1 and line.count("X") == 0:
            o_almost += 1

    x_center = 1 if board[4] == "X" else 0
    corners = [0,2,6,8]
    x_corners = sum(1 for i in corners if board[i] == "X")

    return {
        "f1_X_count": float(x_count),
        "f2_O_count": float(o_count),
        "f3_X_almost_win": float(x_almost),
        "f4_O_almost_win": float(o_almost),
        "f5_X_center": float(x_center),
        "f6_X_corners": float(x_corners),
    }

def features_to_vector(feat: Dict[str, float]) -> Tuple[float, ...]:
    # Fixed order must match dataset
    return (
        feat["f1_X_count"],
        feat["f2_O_count"],
        feat["f3_X_almost_win"],
        feat["f4_O_almost_win"],
        feat["f5_X_center"],
        feat["f6_X_corners"],
    )
