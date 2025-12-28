from __future__ import annotations
from typing import Callable, Dict, Tuple
from .game import TicTacToeState

EvalFn = Callable[[Tuple[str, ...]], float]  # score from X perspective

def terminal_score_x(state: TicTacToeState) -> float:
    out = state.outcome()
    if out == "X_WIN": return 10000.0
    if out == "O_WIN": return -10000.0
    if out == "DRAW": return 0.0
    raise ValueError("Not terminal")

def alphabeta(
    state: TicTacToeState,
    depth: int,
    alpha: float,
    beta: float,
    eval_fn: EvalFn,
) -> float:
    # Returns minimax value from X perspective.
    if state.is_terminal():
        return terminal_score_x(state)
    if depth == 0:
        return float(eval_fn(state.board))

    maximizing = (state.turn == "X")
    if maximizing:
        value = -float("inf")
        for mv in state.legal_moves():
            child = state.play(mv)
            value = max(value, alphabeta(child, depth-1, alpha, beta, eval_fn))
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    else:
        value = float("inf")
        for mv in state.legal_moves():
            child = state.play(mv)
            value = min(value, alphabeta(child, depth-1, alpha, beta, eval_fn))
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

def choose_best_move(
    state: TicTacToeState,
    depth: int,
    eval_fn: EvalFn,
) -> Tuple[int, Dict[int, float]]:
    scores: Dict[int, float] = {}
    moves = state.legal_moves()
    if not moves:
        raise ValueError("No legal moves")

    for mv in moves:
        child = state.play(mv)
        scores[mv] = alphabeta(child, depth-1, -float("inf"), float("inf"), eval_fn)

    if state.turn == "X":
        best = max(moves, key=lambda m: scores[m])
    else:
        best = min(moves, key=lambda m: scores[m])
    return best, scores
