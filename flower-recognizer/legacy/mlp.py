import numpy as np

class MLP:
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.01, momentum=0.9):
        self.lr = learning_rate
        self.momentum = momentum
        self.W1 = np.random.randn(input_size, hidden_size) * 0.1
        self.W2 = np.random.randn(hidden_size, output_size) * 0.1
        self.dW1_prev = np.zeros_like(self.W1)
        self.dW2_prev = np.zeros_like(self.W2)

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))
    
    def sigmoid_derivative(self, x):
        return x * (1 - x)
    
    def forward(self, X):
        self.z1 = np.dot(X, self.W1)
        self.a1 = self.sigmoid(self.z1)
        self.z2 = np.dot(self.a1, self.W2)
        self.a2 = self.sigmoid(self.z2)
        return self.a2
    
    def backward(self, X, y, output):
        error = y - output
        d_output = error * self.sigmoid_derivative(output)
        error_hidden = d_output.dot(self.W2.T)
        d_hidden = error_hidden * self.sigmoid_derivative(self.a1)
        dW2 = self.a1.T.dot(d_output)
        dW1 = X.T.dot(d_hidden)
        self.W2 += self.lr * dW2 + self.momentum * self.dW2_prev
        self.W1 += self.lr * dW1 + self.momentum * self.dW1_prev
        self.dW2_prev = self.lr * dW2
        self.dW1_prev = self.lr * dW1
        loss = np.mean(error ** 2)
        return loss













