import os
from src.ml.data import load_dataset_csv, train_test_split, accuracy
from src.ml.model import train_logreg_gd

def main():
    data_path = os.path.join("data", "tictactoe_dataset.csv")
    X, y01 = load_dataset_csv(data_path)

    Xtr, ytr, Xte, yte = train_test_split(X, y01, test_ratio=0.2, seed=42)

    model = train_logreg_gd(
        Xtr,
        ytr,
        lr=0.08,
        epochs=1800,
        l2=0.001,
    )

    print(f"Train accuracy: {accuracy(model, Xtr, ytr):.3f}")
    print(f"Test  accuracy: {accuracy(model, Xte, yte):.3f}")

    os.makedirs("models", exist_ok=True)
    out_path = os.path.join("models", "lr_weights.json")
    model.save_json(out_path)
    print(f"Saved model -> {out_path}")

if __name__ == "__main__":
    main()
