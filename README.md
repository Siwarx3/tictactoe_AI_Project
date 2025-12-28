# Tic-Tac-Toe (Alpha-Beta) + Scratch ML Evaluation (Python, Tkinter)

This project implements:
- Tic-Tac-Toe game environment
- Minimax with Alpha–Beta pruning
- Two evaluation modes:
  1) Hand-crafted heuristic
  2) **Your own** machine-learned evaluator: logistic regression implemented **from scratch** (no sklearn / no prebuilt models)
- Simple GUI using **Tkinter**
- Multiple files for maintainability

## Quick start

### 1) Create venv (optional) + install deps
Only `numpy` and `pandas` are used.
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Train your model (creates `models/lr_weights.json`)
```bash
python train_model.py
```

### 3) Run the GUI
```bash
python main.py
```

## Notes
- The ML labels are from **X perspective**: +1 means X eventually wins, -1 means O eventually wins.
- When the AI plays O, the search minimizes the X-score automatically.
