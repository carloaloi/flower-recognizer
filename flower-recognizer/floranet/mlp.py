"""
Multilayer Perceptron scritto da zero in NumPy.

Evoluzione della MLP del progetto originale (cartella legacy/):
  - bias in ogni strato
  - numero di strati nascosti configurabile
  - ReLU negli strati nascosti, Softmax + Cross-Entropy in uscita
  - mini-batch SGD con momentum "vero" (velocità accumulata)
  - learning rate con decadimento, weight decay (L2), dropout
  - early stopping sul validation set
  - standardizzazione degli input integrata nel modello
  - salvataggio/caricamento di pesi + metadati in un unico file .npz
"""
from __future__ import annotations

import json
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np


class MLP:
    def __init__(self, layer_sizes: Sequence[int], seed: int = 0):
        if len(layer_sizes) < 2:
            raise ValueError("Servono almeno input e output: es. [4, 16, 3]")
        self.layer_sizes = [int(s) for s in layer_sizes]
        self.rng = np.random.default_rng(seed)
        self.W: List[np.ndarray] = []
        self.b: List[np.ndarray] = []
        for n_in, n_out in zip(self.layer_sizes[:-1], self.layer_sizes[1:]):
            # inizializzazione di He, adatta alla ReLU
            self.W.append(self.rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, n_out)))
            self.b.append(np.zeros(n_out))
        self.mean = np.zeros(self.layer_sizes[0])
        self.std = np.ones(self.layer_sizes[0])
        self.class_names: List[str] = [str(i) for i in range(self.layer_sizes[-1])]
        self.history: Dict[str, list] = {}
        self.meta: Dict[str, object] = {}

    # ------------------------------------------------------------------ utilità
    @staticmethod
    def _relu(x):
        return np.maximum(0.0, x)

    @staticmethod
    def _softmax(z):
        z = z - z.max(axis=1, keepdims=True)  # stabilità numerica
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    @staticmethod
    def one_hot(y: np.ndarray, n: int) -> np.ndarray:
        out = np.zeros((y.size, n))
        out[np.arange(y.size), y] = 1.0
        return out

    def _normalize(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean) / self.std

    # --------------------------------------------------------- forward/backward
    def _forward(self, X, training=False, dropout=0.0):
        acts = [X]
        masks = []
        a = X
        last = len(self.W) - 1
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            if i == last:
                a = self._softmax(z)
            else:
                a = self._relu(z)
                if training and dropout > 0:
                    m = (self.rng.random(a.shape) >= dropout) / (1.0 - dropout)
                    a = a * m
                    masks.append(m)
                else:
                    masks.append(None)
            acts.append(a)
        return acts, masks

    def _gradients(self, acts, masks, Y, weight_decay):
        n = Y.shape[0]
        grads_W, grads_b = [None] * len(self.W), [None] * len(self.W)
        delta = (acts[-1] - Y) / n  # derivata di softmax + cross-entropy
        for i in range(len(self.W) - 1, -1, -1):
            grads_W[i] = acts[i].T @ delta + weight_decay * self.W[i]
            grads_b[i] = delta.sum(axis=0)
            if i > 0:
                delta = delta @ self.W[i].T
                if masks[i - 1] is not None:
                    delta = delta * masks[i - 1]
                delta = delta * (acts[i] > 0)  # derivata ReLU
        return grads_W, grads_b

    @staticmethod
    def _cross_entropy(P, Y):
        return float(-np.mean(np.sum(Y * np.log(P + 1e-12), axis=1)))

    # ------------------------------------------------------------- addestramento
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 200,
        batch_size: int = 32,
        lr: float = 0.05,
        momentum: float = 0.9,
        lr_decay: float = 0.01,
        weight_decay: float = 1e-4,
        dropout: float = 0.0,
        patience: int = 30,
        verbose: bool = True,
        callback: Optional[Callable[[int, Dict[str, float]], None]] = None,
    ) -> Dict[str, list]:
        """y = etichette intere (0..C-1). Restituisce la history di loss/accuratezza."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        C = self.layer_sizes[-1]
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-8
        Xn = self._normalize(X)
        Y = self.one_hot(y, C)
        has_val = X_val is not None and y_val is not None
        if has_val:
            Xv = self._normalize(X_val)
            yv = np.asarray(y_val, dtype=int)
            Yv = self.one_hot(yv, C)

        vW = [np.zeros_like(W) for W in self.W]
        vb = [np.zeros_like(b) for b in self.b]
        hist = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
        best = (np.inf, None)
        wait = 0

        for epoch in range(epochs):
            cur_lr = lr / (1.0 + lr_decay * epoch)
            idx = self.rng.permutation(len(Xn))
            for start in range(0, len(idx), batch_size):
                bi = idx[start:start + batch_size]
                acts, masks = self._forward(Xn[bi], training=True, dropout=dropout)
                gW, gb = self._gradients(acts, masks, Y[bi], weight_decay)
                for i in range(len(self.W)):
                    vW[i] = momentum * vW[i] - cur_lr * gW[i]
                    vb[i] = momentum * vb[i] - cur_lr * gb[i]
                    self.W[i] += vW[i]
                    self.b[i] += vb[i]

            P = self._forward(Xn)[0][-1]
            hist["train_loss"].append(self._cross_entropy(P, Y))
            hist["train_acc"].append(float(np.mean(P.argmax(1) == y)))
            hist["lr"].append(cur_lr)
            msg = f"Epoca {epoch + 1}/{epochs} - lr {cur_lr:.4f} - loss {hist['train_loss'][-1]:.4f} - acc {hist['train_acc'][-1]:.3f}"
            if has_val:
                Pv = self._forward(Xv)[0][-1]
                vl = self._cross_entropy(Pv, Yv)
                hist["val_loss"].append(vl)
                hist["val_acc"].append(float(np.mean(Pv.argmax(1) == yv)))
                msg += f" - val_loss {vl:.4f} - val_acc {hist['val_acc'][-1]:.3f}"
                if vl < best[0] - 1e-5:
                    best = (vl, ([W.copy() for W in self.W], [b.copy() for b in self.b]))
                    wait = 0
                else:
                    wait += 1
            if verbose:
                print(msg)
            if callback:
                callback(epoch, {k: v[-1] for k, v in hist.items() if v})
            if has_val and wait >= patience:
                if verbose:
                    print(f"Early stopping all'epoca {epoch + 1}")
                break

        if best[1] is not None:  # ripristina i pesi migliori sul validation
            self.W, self.b = best[1]
        self.history = hist
        return hist

    # ------------------------------------------------------------------ predizione
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        return self._forward(self._normalize(X))[0][-1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def accuracy(self, X, y) -> float:
        return float(np.mean(self.predict(X) == np.asarray(y)))

    # ------------------------------------------------------- salvataggio / caricamento
    def save(self, path: str) -> None:
        data = {
            "layer_sizes": np.array(self.layer_sizes),
            "mean": self.mean,
            "std": self.std,
            "class_names": np.array(json.dumps(self.class_names)),
            "history": np.array(json.dumps(self.history)),
            "meta": np.array(json.dumps(self.meta)),
        }
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            data[f"W{i}"] = W
            data[f"b{i}"] = b
        np.savez_compressed(path, **data)

    @classmethod
    def load(cls, path: str) -> "MLP":
        d = np.load(path, allow_pickle=False)
        m = cls(d["layer_sizes"].tolist())
        n = len(m.layer_sizes) - 1
        m.W = [d[f"W{i}"] for i in range(n)]
        m.b = [d[f"b{i}"] for i in range(n)]
        m.mean, m.std = d["mean"], d["std"]
        m.class_names = json.loads(str(d["class_names"]))
        m.history = json.loads(str(d["history"]))
        m.meta = json.loads(str(d["meta"]))
        return m
