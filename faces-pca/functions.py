import numpy as np


def compress_pca(X, k):
    mean = X.mean(axis=0) # считаем среднее для каждой позиции пикселя
    centered = X - mean # центрируем

    _, vectors = np.linalg.eigh(centered.T @ centered) # Собственные векторы матрицы рассеяния
    components = vectors[:, -k:]
    scores = centered @ components
    return mean, components, scores


def restore_pca(mean, components, scores):
    return scores @ components.T + mean
