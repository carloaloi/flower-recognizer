from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# 1. Carica i dati Iris
iris = load_iris()
X = iris.data
y = iris.target

# 2. Dividi dati in training e test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 3. Crea la rete neurale MLP
mlp = MLPClassifier(hidden_layer_sizes=(10,), learning_rate_init=0.01, max_iter=500, momentum=0.9, random_state=1)

# 4. Addestra la rete
mlp.fit(X_train, y_train)

# 5. Valuta la rete su test
y_pred = mlp.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, y_pred)}")

# 6. Disegna l'andamento dell'errore (loss curve)
plt.plot(mlp.loss_curve_)
plt.title("Errore durante l'addestramento")
plt.xlabel("Iterazioni")
plt.ylabel("Errore (Loss)")
plt.show()
