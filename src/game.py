from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple

Player = str  # "X" or "O"
Cell = str    # "X", "O", or " "

WIN_LINES = [
    (0,1,2), (3,4,5), (6,7,8),  # rows
    (0,3,6), (1,4,7), (2,5,8),  # cols
    (0,4,8), (2,4,6)            # diagonals
]

@dataclass(frozen=True)
class TicTacToeState:
    board: Tuple[Cell, ...]  # length 9
    turn: Player             # whose turn it is to play now

    @staticmethod
    def initial(start: Player = "X") -> "TicTacToeState":
        return TicTacToeState(board=tuple([" "] * 9), turn=start)

    def legal_moves(self) -> List[int]:
        return [i for i, c in enumerate(self.board) if c == " "]

    def play(self, idx: int) -> "TicTacToeState":
        if self.board[idx] != " ":
            raise ValueError("Illegal move: cell not empty")
        b = list(self.board)
        b[idx] = self.turn
        next_turn = "O" if self.turn == "X" else "X"
        return TicTacToeState(board=tuple(b), turn=next_turn)

    def winner(self) -> Optional[Player]:
        for a,b,c in WIN_LINES:
            if self.board[a] != " " and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]  # type: ignore
        return None

    def is_terminal(self) -> bool:
        return self.winner() is not None or all(c != " " for c in self.board)

    def outcome(self) -> Optional[str]:
        w = self.winner()
        if w == "X": return "X_WIN"
        if w == "O": return "O_WIN"
        if all(c != " " for c in self.board): return "DRAW"
        return None
