from __future__ import annotations
import tkinter as tk
from tkinter import ttk, messagebox

from .game import TicTacToeState, WIN_LINES
from .eval import make_evaluator
from .alphabeta import choose_best_move

# =========================
# COLORS / THEME
# =========================
BG_MAIN = "#1e1e1e"
BG_PANEL = "#252526"
BG_BOARD = "#2d2d30"

BTN_BG = "#3c3c3c"
BTN_HOVER = "#505050"

X_COLOR = "#4FC3F7"     # blue
O_COLOR = "#EF5350"     # red
WIN_COLOR = "#81C784"   # green
AI_MOVE_COLOR = "#FFD54F"  # yellow

TEXT_MAIN = "#ffffff"
TEXT_SUB = "#cccccc"

DEPTHS = {
    "Easy": 2,
    "Normal": 5,
    "Hard": 9
}


class TicTacToeGUI:
    def __init__(self, root: tk.Tk, model_path: str):
        self.root = root
        self.root.title("Tic-Tac-Toe AI (Alpha–Beta + Scratch ML)")
        self.root.configure(bg=BG_MAIN)

        self.model_path = model_path

        self.player_symbol = tk.StringVar(value="X")
        self.eval_mode = tk.StringVar(value="Heuristic")
        self.difficulty = tk.StringVar(value="Normal")

        self.state = TicTacToeState.initial(start="X")
        self.human = "X"
        self.ai = "O"

        self.last_ai_move = None

        self._build_ui()
        self._reset_game()

    # =========================
    # UI
    # =========================
    def _build_ui(self):
        outer = tk.Frame(self.root, bg=BG_MAIN)
        outer.pack(fill="both", expand=True, padx=12, pady=12)

        # ---------- BOARD ----------
        board_frame = tk.LabelFrame(
            outer,
            text="Board",
            bg=BG_BOARD,
            fg=TEXT_MAIN,
            padx=10,
            pady=10
        )
        board_frame.grid(row=0, column=0, padx=(0, 12), sticky="n")

        self.buttons = []
        for r in range(3):
            for c in range(3):
                idx = r * 3 + c
                btn = tk.Button(
                    board_frame,
                    text=" ",
                    width=4,
                    height=2,
                    font=("Segoe UI", 20, "bold"),
                    bg=BTN_BG,
                    fg=TEXT_MAIN,
                    activebackground=BTN_HOVER,
                    activeforeground=TEXT_MAIN,
                    relief="flat",
                    command=lambda i=idx: self.on_cell_click(i)
                )
                btn.grid(row=r, column=c, padx=6, pady=6)
                self.buttons.append(btn)

        # ---------- RIGHT PANEL ----------
        right = tk.Frame(outer, bg=BG_PANEL)
        right.grid(row=0, column=1, sticky="nsew")

        # Settings
        settings = tk.LabelFrame(
            right,
            text="Settings",
            bg=BG_PANEL,
            fg=TEXT_MAIN,
            padx=10,
            pady=10
        )
        settings.pack(fill="x", padx=10, pady=10)

        self._settings_row(settings, "You play:", self.player_symbol, ["X", "O"], 0)
        self._settings_row(settings, "Difficulty:", self.difficulty, list(DEPTHS.keys()), 1)
        self._settings_row(settings, "Evaluation:", self.eval_mode, ["Heuristic", "ML"], 2)

        btns = tk.Frame(settings, bg=BG_PANEL)
        btns.grid(row=3, column=0, columnspan=2, pady=(10, 0))

        tk.Button(
            btns,
            text="New Game",
            bg=BTN_BG,
            fg=TEXT_MAIN,
            relief="flat",
            command=self._reset_game
        ).pack(side="left", padx=4)

        tk.Button(
            btns,
            text="Quit",
            bg=BTN_BG,
            fg=TEXT_MAIN,
            relief="flat",
            command=self.root.destroy
        ).pack(side="right", padx=4)

        # Status
        self.status_var = tk.StringVar(value="Ready")
        status = tk.Label(
            right,
            textvariable=self.status_var,
            bg=BG_PANEL,
            fg=TEXT_MAIN,
            font=("Segoe UI", 11, "bold")
        )
        status.pack(anchor="w", padx=12, pady=(8, 4))

        # Scores
        scores_frame = tk.LabelFrame(
            right,
            text="Move scores",
            bg=BG_PANEL,
            fg=TEXT_MAIN,
            padx=10,
            pady=10
        )
        scores_frame.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.scores_box = tk.Text(
            scores_frame,
            bg="#111111",
            fg="#9CDCFE",
            font=("Consolas", 10),
            height=12,
            state="disabled"
        )
        self.scores_box.pack(fill="both", expand=True)

    def _settings_row(self, parent, label, var, values, row):
        tk.Label(parent, text=label, bg=BG_PANEL, fg=TEXT_MAIN).grid(row=row, column=0, sticky="w", pady=4)
        cb = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=12)
        cb.grid(row=row, column=1, sticky="w", pady=4)
        cb.bind("<<ComboboxSelected>>", lambda e: self._reset_game())

    # =========================
    # GAME LOGIC
    # =========================
    def _evaluator(self):
        if self.eval_mode.get() == "Heuristic":
            return make_evaluator("heuristic")
        return make_evaluator("ml", self.model_path)

    def _reset_game(self):
        self.human = self.player_symbol.get()
        self.ai = "O" if self.human == "X" else "X"
        self.state = TicTacToeState.initial(start="X")
        self.last_ai_move = None
        self._render()
        self._update_scores()
        self._maybe_ai_turn()

    def _render(self):
        win_line = self._winning_line()

        for i, btn in enumerate(self.buttons):
            cell = self.state.board[i]
            btn.config(text=cell)

            if cell == "X":
                btn.config(fg=X_COLOR)
            elif cell == "O":
                btn.config(fg=O_COLOR)
            else:
                btn.config(fg=TEXT_MAIN)

            if win_line and i in win_line:
                btn.config(bg=WIN_COLOR)
            elif self.last_ai_move == i:
                btn.config(bg=AI_MOVE_COLOR)
            else:
                btn.config(bg=BTN_BG)

            if cell != " " or self.state.is_terminal():
                btn.config(state="disabled")
            else:
                btn.config(state="normal")

        out = self.state.outcome()
        if out:
            self.status_var.set(f"Game over: {out.replace('_', ' ')}")
        else:
            self.status_var.set(
                f"🧠 Eval: {self.eval_mode.get()} | "
                f"🎯 Depth: {self.difficulty.get()} | "
                f"▶ Turn: {self.state.turn}"
            )

    def _winning_line(self):
        for a, b, c in WIN_LINES:
            if (
                self.state.board[a] != " "
                and self.state.board[a] == self.state.board[b] == self.state.board[c]
            ):
                return {a, b, c}
        return None

    def _update_scores(self):
        if self.state.is_terminal():
            self._set_scores("No moves (terminal state).")
            return

        depth = DEPTHS[self.difficulty.get()]
        eval_fn = self._evaluator()
        _, scores = choose_best_move(self.state, depth, eval_fn)

        lines = []
        for mv in sorted(scores):
            r, c = divmod(mv, 3)
            lines.append(f"({r+1},{c+1}) -> {scores[mv]:+.3f}")

        if self.state.turn == "O":
            lines.append("\nO minimizes (X-perspective scores)")

        self._set_scores("\n".join(lines))

    def _set_scores(self, text):
        self.scores_box.config(state="normal")
        self.scores_box.delete("1.0", "end")
        self.scores_box.insert("1.0", text)
        self.scores_box.config(state="disabled")

    def on_cell_click(self, idx):
        if self.state.turn != self.human or self.state.board[idx] != " ":
            return

        self.state = self.state.play(idx)
        self._render()
        self._update_scores()
        self._maybe_ai_turn()

    def _maybe_ai_turn(self):
        if self.state.is_terminal() or self.state.turn != self.ai:
            return

        self.status_var.set("🤖 AI is thinking...")
        self.root.after(300, self._ai_move)

    def _ai_move(self):
        depth = DEPTHS[self.difficulty.get()]
        eval_fn = self._evaluator()

        mv, _ = choose_best_move(self.state, depth, eval_fn)
        self.last_ai_move = mv
        self.state = self.state.play(mv)

        self._render()
        self._update_scores()

        if self.state.is_terminal():
            messagebox.showinfo("Result", self.status_var.get())
