"""
Addestra la nuova MLP sul dataset Iris (4 misure -> 3 specie).
Stesso split del progetto originale (30% test, random_state=1) per un confronto diretto.

    python train_iris.py
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

from floranet.mlp import MLP


def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    X_tr, X_test, y_tr, y_test = train_test_split(X, y, test_size=0.3, random_state=1, stratify=None)
    X_train, X_val, y_train, y_val = train_test_split(X_tr, y_tr, test_size=0.15, random_state=0, stratify=y_tr)

    mlp = MLP([4, 16, 3], seed=0)
    mlp.class_names = list(iris.target_names)
    mlp.fit(X_train, y_train, X_val, y_val, epochs=300, batch_size=16, lr=0.05,
            momentum=0.9, lr_decay=0.01, weight_decay=1e-4, patience=60, verbose=False)

    acc = mlp.accuracy(X_test, y_test)
    mlp.meta = {
        "tipo": "iris",
        "architettura": mlp.layer_sizes,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_acc": acc,
        "feature_names": ["lunghezza sepalo (cm)", "larghezza sepalo (cm)",
                          "lunghezza petalo (cm)", "larghezza petalo (cm)"],
        "feature_ranges": [[float(X[:, i].min()), float(X[:, i].max())] for i in range(4)],
        "legacy_acc": 0.9111,
    }
    mlp.save("models/iris_mlp.npz")
    print(f"Epoche: {len(mlp.history['train_loss'])}")
    print(f"Accuratezza sul test set: {acc * 100:.2f}%  (versione originale: 91.11%)")
    print("Modello salvato in models/iris_mlp.npz")


if __name__ == "__main__":
    main()
