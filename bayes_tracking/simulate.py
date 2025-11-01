from dataclasses import dataclass
import numpy as np

@dataclass
class Simulation:
    X: np.ndarray   # (N, 4) true states
    Z: np.ndarray   # (N, 2) measurements
    A: np.ndarray
    H: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    x0: np.ndarray

def _cv_matrices(dt: float, process_var: float, meas_var: float):
    # State: [px, py, vx, vy]
    A = np.array([[1, 0, dt, 0],
                  [0, 1, 0, dt],
                  [0, 0, 1,  0],
                  [0, 0, 0,  1]], dtype=float)
    # Continuous white-noise acceleration model (discrete Q)
    dt2, dt3, dt4 = dt**2, dt**3, dt**4
    q = process_var
    Q = q * np.array([[dt4/4,     0,   dt3/2,  0],
                      [0,     dt4/4,   0,   dt3/2],
                      [dt3/2,   0,   dt2,     0],
                      [0,     dt3/2,   0,    dt2]], dtype=float)
    H = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]], dtype=float)
    R = np.eye(2) * meas_var
    return A, H, Q, R

def simulate_cv2d(N: int, dt: float, process_var: float, meas_var: float,
                  x0: np.ndarray, rng: np.random.Generator) -> Simulation:
    A, H, Q, R = _cv_matrices(dt, process_var, meas_var)
    X = np.zeros((N, 4), dtype=float)
    Z = np.zeros((N, 2), dtype=float)
    x = x0.copy()
    for k in range(N):
        # process noise ~ N(0,Q)
        w = rng.multivariate_normal(mean=np.zeros(4), cov=Q)
        x = A @ x + w
        v = rng.multivariate_normal(mean=np.zeros(2), cov=R)
        z = H @ x + v
        X[k] = x
        Z[k] = z
    return Simulation(X=X, Z=Z, A=A, H=H, Q=Q, R=R, x0=x0)
