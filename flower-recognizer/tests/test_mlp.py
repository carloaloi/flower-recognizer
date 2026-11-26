"""Test della MLP: controllo numerico dei gradienti, apprendimento, salvataggio.
    python -m pytest tests   oppure   python tests/test_mlp.py
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from floranet.mlp import MLP  # noqa: E402


def test_gradient_check():
    rng = np.random.default_rng(0)
    m = MLP([5, 7, 6, 3], seed=1)
    X = rng.normal(size=(8, 5))
    Y = MLP.one_hot(rng.integers(0, 3, 8), 3)
    acts, masks = m._forward(X)
    gW, _ = m._gradients(acts, masks, Y, weight_decay=0.0)
    eps = 1e-6
    for li in range(len(m.W)):
        for _ in range(5):
            i, j = rng.integers(0, m.W[li].shape[0]), rng.integers(0, m.W[li].shape[1])
            old = m.W[li][i, j]
            m.W[li][i, j] = old + eps
            lp = m._cross_entropy(m._forward(X)[0][-1], Y)
            m.W[li][i, j] = old - eps
            lm = m._cross_entropy(m._forward(X)[0][-1], Y)
            m.W[li][i, j] = old
            num = (lp - lm) / (2 * eps)
            assert abs(num - gW[li][i, j]) < 1e-6, (li, num, gW[li][i, j])


def test_learns_digits_and_roundtrip():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    m = MLP([64, 64, 10], seed=0)
    m.fit(Xtr, ytr, Xte, yte, epochs=40, lr=0.05, dropout=0.2, verbose=False)
    acc = m.accuracy(Xte, yte)
    assert acc > 0.95, acc
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.npz")
        m.class_names = [f"c{i}" for i in range(10)]
        m.meta = {"x": 1}
        m.save(p)
        m2 = MLP.load(p)
        assert np.allclose(m.predict_proba(Xte), m2.predict_proba(Xte))
        assert m2.class_names[3] == "c3" and m2.meta == {"x": 1}


if __name__ == "__main__":
    test_gradient_check()
    test_learns_digits_and_roundtrip()
    print("Tutti i test superati")
