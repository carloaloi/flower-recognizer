import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from mlp import MLP

# carica iris
iris = load_iris()
X = iris.data
y_raw = iris.target

# one-hot encoding
y = np.zeros((y_raw.size, y_raw.max() + 1))
y[np.arange(y_raw.size), y_raw] = 1

# stesso split usato in train.py
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

# crea MLP con stesso setup
mlp = MLP(input_size=4, hidden_size=5, output_size=3)

# carica pesi salvati
mlp.W1 = np.load("W1.npy")
mlp.W2 = np.load("W2.npy")

# predizione
out = mlp.forward(X_test)
pred_labels = np.argmax(out, axis=1)
true_labels = np.argmax(y_test, axis=1)

# calcola accuratezza
accuracy = np.mean(pred_labels == true_labels)
print(f"Accuracy su test set: {accuracy * 100:.2f}%")
