import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def predict_digits(X, theta1, theta2):
    # Входной слой
    a1 = np.column_stack((np.ones(len(X)), X))

    # Скрытый слой
    z2 = a1 @ theta1.T
    a2 = sigmoid(z2)

    a2 = np.column_stack((np.ones(len(a2)), a2))

    z3 = a2 @ theta2.T
    a3 = sigmoid(z3)
    return (a3.argmax(axis=1) + 1) % 10



def train(X, y, epochs=100, batch_size=128, rate=0.5):
    """Обучение двух слоёв по бинарной кросс-энтропии для десяти выходов."""
    rng = np.random.default_rng(42)
    inputs = np.column_stack((np.ones(len(X)), X))
    # Выходы сети соответствуют цифрам 1, 2, ..., 9, 0.
    # В знаковом типе 0 - 1 даёт -1, а не 255, как в uint8.
    class_indices = (np.asarray(y, dtype=np.int64) - 1) % 10
    targets = np.eye(10)[class_indices]
    theta1 = rng.normal(0, 0.06, (25, inputs.shape[1]))
    theta2 = rng.normal(0, 0.25, (10, 26))
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch_size):
            idx = order[start:start + batch_size]
            batch = inputs[idx]
            hidden = sigmoid(batch @ theta1.T)
            activations = np.column_stack((np.ones(len(idx)), hidden))
            output = sigmoid(activations @ theta2.T)
            delta = (output - targets[idx]) / len(idx)
            hidden_delta = (delta @ theta2[:, 1:]) * hidden * (1 - hidden)
            theta1 -= rate * (hidden_delta.T @ batch)
            theta2 -= rate * (delta.T @ activations)
    return theta1, theta2
