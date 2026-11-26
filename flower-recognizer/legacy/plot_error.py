import numpy as np
import matplotlib.pyplot as plt

# carica gli errori salvati
train_errors = np.load("train_errors.npy")
test_errors = np.load("test_errors.npy")

# plot
plt.figure(figsize=(8, 5))
plt.plot(train_errors, label="Train Loss")
plt.plot(test_errors, label="Test Loss")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("Andamento errore MLP")
plt.legend()
plt.grid(True)
plt.show()
