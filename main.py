import os
import tkinter as tk
from src.gui import TicTacToeGUI

def main():
    root = tk.Tk()
    model_path = os.path.join("models", "lr_weights.json")
    TicTacToeGUI(root, model_path=model_path)
    root.mainloop()

if __name__ == "__main__":
    main()
