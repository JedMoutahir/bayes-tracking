import numpy as np

class KalmanFilter:
    """Linear Kalman Filter for x_{k+1}=A x_k + w,   z_k = H x_k + v."""
    def __init__(self, A, H, Q, R, x0, P0):
        self.A = np.array(A, float)
        self.H = np.array(H, float)
        self.Q = np.array(Q, float)
        self.R = np.array(R, float)
        self.x = np.array(x0, float)
        self.P = np.array(P0, float)

        # measurement dim
        self.I = np.eye(self.P.shape[0])

    def predict(self):
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q

    def update(self, z):
        z = np.array(z, float)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        y = z - (self.H @ self.x)
        self.x = self.x + K @ y
        self.P = (self.I - K @ self.H) @ self.P

    def run(self, Z):
        out = []
        for z in Z:
            self.predict()
            self.update(z)
            out.append(self.x.copy())
        return np.asarray(out)