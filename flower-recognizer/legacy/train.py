# train.py
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from mlp import MLP

# ---------- caricamento dati ----------
iris = load_iris()
X = iris.data
y_raw = iris.target

# one-hot encoding
y = np.zeros((y_raw.size, y_raw.max() + 1))
y[np.arange(y_raw.size), y_raw] = 1

# split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=1)

# ---------- iperparametri ----------
input_size = X_train.shape[1]
hidden_size = 5
output_size = y_train.shape[1]

initial_lr = 0.1      # learning rate iniziale
momentum = 0.9
epochs = 100
decay = 0.01          # coeff. per lr variabile: lr = initial_lr / (1 + decay * epoch)
# (puoi cambiare decay a piacere)

# ---------- inizializza rete ----------
mlp = MLP(input_size=input_size,
          hidden_size=hidden_size,
          output_size=output_size,
          learning_rate=initial_lr,
          momentum=momentum)

train_errors = []
test_errors = []

# ---------- ciclo di training ----------
for epoch in range(epochs):
    # aggiorna learning rate secondo schedule semplice
    lr = initial_lr / (1 + decay * epoch)
    mlp.lr = lr

    # shuffle dei dati di training
    indices = np.random.permutation(len(X_train))

    epoch_train_loss = 0.0

    for idx in indices:
        xi = X_train[idx].reshape(1, -1)          # forma (1, input_size)
        yi = y_train[idx].reshape(1, -1)          # forma (1, output_size)

        # forward e backward (backward aggiorna i pesi internamente)
        output = mlp.forward(xi)
        loss = mlp.backward(xi, yi, output)

        epoch_train_loss += loss

    epoch_train_loss /= len(X_train)
    train_errors.append(epoch_train_loss)

    # valutazione su test set (solo forward)
    output_test = mlp.forward(X_test)
    epoch_test_loss = np.mean((y_test - output_test) ** 2)
    test_errors.append(epoch_test_loss)

    print(f"Epoch {epoch+1}/{epochs} - lr: {mlp.lr:.5f} - Train Loss: {epoch_train_loss:.4f} - Test Loss: {epoch_test_loss:.4f}")

# ---------- salva pesi ed errori ----------
np.save('W1.npy', mlp.W1)
np.save('W2.npy', mlp.W2)
np.save('train_errors.npy', np.array(train_errors))
np.save('test_errors.npy', np.array(test_errors))

# ---------- stampa accuratezza finale sul test set ----------
pred_probs = mlp.forward(X_test)
pred_labels = np.argmax(pred_probs, axis=1)
true_labels = np.argmax(y_test, axis=1)
accuracy = np.mean(pred_labels == true_labels)
print(f"\nAccuracy finale sul test set: {accuracy * 100:.2f}%")

# se vuoi anche salvare i pesi in formato "tutto insieme" (opzionale)
# np.savez('mlp_weights.npz', W1=mlp.W1, W2=mlp.W2)
# Salva pesi su file
np.save("W1.npy", mlp.W1)
np.save("W2.npy", mlp.W2)

print("Pesi salvati in W1.npy e W2.npy")
