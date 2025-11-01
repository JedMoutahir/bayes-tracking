import numpy as np
import matplotlib.pyplot as plt

from bayes_tracking.simulate import simulate_cv2d
from bayes_tracking.kalman import KalmanFilter
from bayes_tracking.particle import ParticleFilter
from bayes_tracking.metrics import rmse_position

def main():
    rng = np.random.default_rng(42)
    N, dt = 200, 1.0
    process_var = 0.1     # acceleration spectral density
    meas_var = 2.0        # per-axis variance

    sim = simulate_cv2d(N=N, dt=dt, process_var=process_var, meas_var=meas_var,
                        x0=np.array([0., 0., 1., 0.5]), rng=rng)

    # --- Kalman Filter
    kf = KalmanFilter(A=sim.A, H=sim.H, Q=sim.Q, R=sim.R,
                      x0=sim.x0.copy(), P0=np.eye(4)*10.0)
    kf_states = kf.run(sim.Z)

    # --- Particle Filter
    pf = ParticleFilter(Np=2000, A=sim.A, H=sim.H, Q=sim.Q, R=sim.R,
                        init_mean=sim.x0, init_cov=np.eye(4)*10.0, rng=rng)
    pf_states = pf.run(sim.Z)

    raw_rmse = rmse_position(sim.X, sim.Z)      # RMSE of raw measurements
    kf_rmse = rmse_position(sim.X, kf_states)
    pf_rmse = rmse_position(sim.X, pf_states)

    print(f"RMSE (raw) = {raw_rmse:.3f}")
    print(f"RMSE (KF)  = {kf_rmse:.3f}")
    print(f"RMSE (PF)  = {pf_rmse:.3f}")

    # Plot
    plt.figure()
    plt.plot(sim.X[:,0], sim.X[:,1], label="True", linewidth=2)
    plt.scatter(sim.Z[:,0], sim.Z[:,1], s=10, alpha=0.4, label="Measurements")
    plt.plot(kf_states[:,0], kf_states[:,1], label="Kalman", linewidth=2)
    plt.plot(pf_states[:,0], pf_states[:,1], label="Particle", linewidth=2)
    plt.axis("equal")
    plt.legend()
    plt.title("2D Constant-Velocity Tracking")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
