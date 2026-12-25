import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def computeCost(X, y, theta):
    p = sigmoid(X @ theta)
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()

def gradientDescent(X, y, theta, alpha=0.01):
    gradient = np.dot(X.T, (sigmoid(X @ theta) - y)) / y.shape[0]
    return theta - alpha * gradient

def train_one_vs_rest(X, y, target_class, iterations, alpha=0.03):
    theta = np.zeros(X.shape[1])
    y = (y == target_class).astype(int)
    for i in range(iterations):
        theta = gradientDescent(X, y, theta, alpha)
    return theta


def predict_one_vs_rest(X, thetas):
    probabilities = {}
    for i in range(10):
        p = sigmoid(X @ thetas[i])
        probabilities[i] = p

    probability_matrix = np.column_stack([probabilities[digit] for digit in range(10)])
    classes = np.argmax(probability_matrix, axis=1)
    return classes
