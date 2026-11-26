from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import numpy as np

def one_hot_encode(labels, num_classes=3):
    encoded = np.zeros((labels.size, num_classes))
    encoded[np.arange(labels.size), labels] = 1
    return encoded

def load_data(test_size=0.3, random_state=42):
    iris = load_iris()
    X = iris.data
    y = iris.target
    y_encoded = one_hot_encode(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = load_data()
    print("Training set:", X_train.shape, y_train.shape)
    print("Test set:", X_test.shape, y_test.shape)
