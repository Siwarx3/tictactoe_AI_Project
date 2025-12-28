from __future__ import annotations
from typing import Tuple
from .game import WIN_LINES

def heuristic_score_x_perspective(board: Tuple[str, ...]) -> float:
    # Returns a score where positive is good for X, negative good for O.
    def winner():
        for a,b,c in WIN_LINES:
            if board[a] != " " and board[a] == board[b] == board[c]:
                return board[a]
        return None

    w = winner()
    if w == "X": return 1000.0
    if w == "O": return -1000.0
    if all(c != " " for c in board): return 0.0

    score = 0.0

    # Center and corners matter
    if board[4] == "X": score += 5.0
    if board[4] == "O": score -= 5.0
    for i in [0,2,6,8]:
        if board[i] == "X": score += 2.0
        if board[i] == "O": score -= 2.0

    # Almost win and potential lines
    for a,b,c in WIN_LINES:
        line = (board[a], board[b], board[c])
        x = line.count("X")
        o = line.count("O")
        e = line.count(" ")
        if x == 2 and e == 1 and o == 0:
            score += 30.0
        if o == 2 and e == 1 and x == 0:
            score -= 30.0
        if x == 1 and o == 0 and e == 2:
            score += 3.0
        if o == 1 and x == 0 and e == 2:
            score -= 3.0

    return score
