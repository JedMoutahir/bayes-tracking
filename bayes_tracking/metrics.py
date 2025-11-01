import numpy as np

def rmse_position(X_true: np.ndarray, X_est: np.ndarray) -> float:
    """RMSE on position components (px, py)."""
    dx = X_true[:, :2] - X_est[:, :2]
    return float(np.sqrt(np.mean(np.sum(dx*dx, axis=1))))
