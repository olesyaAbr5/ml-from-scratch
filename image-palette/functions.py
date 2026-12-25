import numpy as np
from PIL import Image


def nearest_centers(pixels, centers):
    distances = ((pixels[:, None] - centers) ** 2).sum(axis=2)
    return distances.argmin(axis=1)


def fit_palette(pixels, k):
    if not 1 <= k <= 256:
        raise ValueError('Укажи k от 1 до 256.')

    colors = np.unique(pixels, axis=0)
    k = min(k, len(colors))
    rng = np.random.default_rng(42)

    centers = rng.choice(colors, size=k, replace=False)

    for _ in range(20):
        labels = nearest_centers(pixels, centers)
        for i in range(k):
            group = pixels[labels == i]
            if len(group):
                centers[i] = group.mean(axis=0)

    return centers.round().astype(np.uint8)


def compress_colors(image, centers):
    pixels = np.asarray(image.convert("RGB")).reshape(-1, 3).astype(np.float32)
    labels = nearest_centers(pixels, centers).astype(np.uint8)
    result = Image.frombytes('P', image.size, labels.tobytes())
    result.putpalette(centers.ravel().tolist())
    return result
