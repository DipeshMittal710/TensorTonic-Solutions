import numpy as np

def leaky_relu(x: list | float, alpha: float = 0.01) -> np.ndarray:
    return np.where(np.array(x) >= 0, np.array(x), alpha * np.array(x))