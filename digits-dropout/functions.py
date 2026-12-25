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


def forward(X, weights, biases, activation, dropout=0, rng=None):
    layers = [X]
    hidden_values = []
    masks = []

    for w, b in zip(weights[:-1], biases[:-1]):
        z = layers[-1] @ w + b
        if activation == 'tanh':
            hidden = np.tanh(z)
        else:
            hidden = np.maximum(z, 0)
        hidden_values.append(hidden)

        mask = 1
        if dropout > 0:
            keep = rng.random(hidden.shape, dtype=np.float32) >= dropout
            mask = keep.astype(hidden.dtype) / (1 - dropout)

        masks.append(mask)
        layers.append(hidden * mask)

    logits = layers[-1] @ weights[-1] + biases[-1]
    layers.append(softmax(logits))
    return layers, hidden_values, masks


def backward(layers, hidden_values, masks, targets, weights, activation):
    delta = (layers[-1] - targets) / len(targets)
    dw = [None] * len(weights)
    db = [None] * len(weights)

    for i in reversed(range(len(weights))):
        dw[i] = layers[i].T @ delta
        db[i] = delta.sum(axis=0)

        if i > 0:
            # Производная активации считается по значениям до dropout.
            hidden = hidden_values[i - 1]
            if activation == 'tanh':
                derivative = 1 - hidden**2
            else:
                derivative = hidden > 0

            # Пропускаем градиент через ту же маску, что в forward.
            delta = (delta @ weights[i].T) * masks[i - 1] * derivative

    return dw, db


def train(X, y, sizes, activation, rate, steps=1000, dropout=0):
    if not 0 <= dropout < 1:
        raise ValueError('Укажи вероятность dropout от 0 до 1, исключая 1.')

    weights, biases = initialize_weights(sizes, activation)
    targets = np.eye(sizes[-1], dtype=X.dtype)[y]
    rng = np.random.default_rng(42)

    for step in range(steps):
        layers, hidden_values, masks = forward(
            X, weights, biases, activation, dropout, rng,
        )
        if step % 200 == 0:
            correct = layers[-1][np.arange(len(y)), y]
            loss = -np.log(np.maximum(correct, 1e-15)).mean()
            print(f'Шаг {step:4d}, потери: {loss:.4f}')

        dw, db = backward(layers, hidden_values, masks, targets, weights, activation)
        for i in range(len(weights)):
            weights[i] -= rate * dw[i]
            biases[i] -= rate * db[i]

    return weights, biases
