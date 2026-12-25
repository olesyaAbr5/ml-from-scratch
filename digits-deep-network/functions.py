import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def initialize_weights(sizes, activation):
    rng = np.random.default_rng(1)
    weights, biases = [], []
    for inputs, outputs in zip(sizes[:-1], sizes[1:]):
        if activation == 'tanh':
            limit = np.sqrt(6 / (inputs + outputs))
            w = rng.uniform(-limit, limit, (inputs, outputs))
        else:
            w = rng.normal(0, np.sqrt(2 / inputs), (inputs, outputs))
        weights.append(w.astype(np.float32))
        biases.append(np.zeros(outputs, dtype=np.float32))
    return weights, biases


def forward(X, weights, biases, activation):
    layers = [X]
    for w, b in zip(weights[:-1], biases[:-1]):
        z = layers[-1] @ w + b
        if activation == 'tanh':
            layers.append(np.tanh(z))
        else:
            layers.append(np.maximum(z, 0))

    logits = layers[-1] @ weights[-1] + biases[-1]
    layers.append(softmax(logits))
    return layers


def backward(layers, targets, weights, activation):
    delta = (layers[-1] - targets) / len(targets)
    dw = [None] * len(weights)
    db = [None] * len(weights)
    for i in reversed(range(len(weights))):
        dw[i] = layers[i].T @ delta
        db[i] = delta.sum(axis=0)
        if i > 0:
            hidden = layers[i]
            if activation == 'tanh':
                derivative = 1 - hidden**2
            else:
                derivative = hidden > 0
            delta = (delta @ weights[i].T) * derivative
    return dw, db


def train(X, y, sizes, activation, rate, steps=1000):
    weights, biases = initialize_weights(sizes, activation)
    targets = np.eye(sizes[-1], dtype=X.dtype)[y]

    for step in range(steps):
        layers = forward(X, weights, biases, activation)
        if step % 200 == 0:
            correct = layers[-1][np.arange(len(y)), y]
            loss = -np.log(np.maximum(correct, 1e-15)).mean()
            print(f'Шаг {step:4d}, потери: {loss:.4f}')

        dw, db = backward(layers, targets, weights, activation)
        for i in range(len(weights)):
            weights[i] -= rate * dw[i]
            biases[i] -= rate * db[i]

    return weights, biases
