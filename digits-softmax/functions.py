import numpy as np


def softmax(z):
    z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def computeCost(X, y, theta):
    z = X @ theta
    p = softmax(z)
    rows = np.arange(len(y))
    p_true = p[rows, y]
    return -np.log(p_true).mean()


def gradientDescent(X, y, theta, alpha=0.1):
    p = softmax(X @ theta)
    rows = np.arange(len(y))
    p[rows, y] -= 1
    gradient = X.T @ p / len(y)
    return theta - alpha * gradient


def train_softmax(X, y, iterations, alpha=0.1):
    theta = np.zeros((X.shape[1], 10))
    for i in range(iterations):
        theta = gradientDescent(X, y, theta, alpha)
    return theta


def predict_softmax(X, theta):
    p = softmax(X @ theta)
    classes = np.argmax(p, axis=1)
    return classes
