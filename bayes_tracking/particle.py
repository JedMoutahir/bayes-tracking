import numpy as np

def _systematic_resample(weights, rng: np.random.Generator):
    N = len(weights)
    positions = (rng.random() + np.arange(N)) / N
    indexes = np.zeros(N, dtype=int)
    cumsum = np.cumsum(weights)
    i = j = 0
    while i < N:
        if positions[i] < cumsum[j]:
            indexes[i] = j
            i += 1
        else:
            j += 1
    return indexes

class ParticleFilter:
    """Bootstrap PF with linear-Gaussian dynamics & Gaussian likelihood."""
    def __init__(self, Np, A, H, Q, R, init_mean, init_cov, rng=None):
        self.Np = int(Np)
        self.A = np.array(A, float)
        self.H = np.array(H, float)
        self.Q = np.array(Q, float)
        self.R = np.array(R, float)
        self.rng = np.random.default_rng() if rng is None else rng

        self.particles = self.rng.multivariate_normal(init_mean, init_cov, size=self.Np)
        self.weights = np.full(self.Np, 1.0/self.Np)

        # precompute constants for likelihood (Gaussian)
        self.R_inv = np.linalg.inv(self.R)
        self.R_logdet = np.linalg.slogdet(self.R)[1]
        self.meas_dim = self.R.shape[0]

    def predict(self):
        noise = self.rng.multivariate_normal(np.zeros(self.A.shape[0]), self.Q, size=self.Np)
        self.particles = (self.A @ self.particles.T).T + noise

    def update(self, z):
        # Gaussian likelihood: p(z | x) ~ N(Hx, R)
        innov = z - (self.H @ self.particles.T).T
        # log-likelihoods up to constant
        expo = -0.5 * np.sum(innov @ self.R_inv * innov, axis=1)
        # numerical stability: subtract max before exp
        expo -= np.max(expo)
        w = np.exp(expo)
        w /= np.sum(w)
        self.weights = w

        # resample
        idx = _systematic_resample(self.weights, self.rng)
        self.particles = self.particles[idx]
        self.weights = np.full(self.Np, 1.0/self.Np)

    def estimate(self):
        return np.average(self.particles, axis=0, weights=self.weights)

    def run(self, Z):
        est = []
        for z in Z:
            self.predict()
            self.update(np.asarray(z))
            est.append(self.estimate())
        return np.asarray(est)
