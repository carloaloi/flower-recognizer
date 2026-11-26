import numpy as np
from load_iris_data import load_data
from mlp import MLP

# Carica dati
X_train, X_test, y_train, y_test = load_data()

# Parametri
input_size = X_train.shape[1]
hidden_size = 5
output_size = y_train.shape[1]
learning_rate = 0.1
momentum = 0.9
epochs = 100

# Inizializza rete
mlp = MLP(input_size, hidden_size, output_size, learning_rate, momentum)

# Training
for epoch in range(epochs):
    train_loss = 0
    for xi, target in zip(X_train, y_train):
        output = mlp.forward(xi.reshape(1, -1))
        loss = mlp.backward(xi.reshape(1, -1), target.reshape(1, -1), output)
        train_loss += loss
    train_loss /= len(X_train)
    
    # Calcola loss test
    test_output = mlp.forward(X_test)
    test_loss = np.mean((y_test - test_output) ** 2)
    
    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Test Loss: {test_loss:.4f}")

# Salva pesi
np.save('W1.npy', mlp.W1)
np.save('W2.npy', mlp.W2)
