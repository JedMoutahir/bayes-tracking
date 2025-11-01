import numpy as np
from bayes_tracking.simulate import simulate_cv2d
from bayes_tracking.particle import ParticleFilter
from bayes_tracking.kalman import KalmanFilter
from bayes_tracking.metrics import rmse_position

def test_particle_reasonable():
    rng = np.random.default_rng(123)
    sim = simulate_cv2d(N=120, dt=1.0, process_var=0.1, meas_var=2.0,
                        x0=np.array([0.,0.,1.,0.5]), rng=rng)
    pf = ParticleFilter(Np=1500, A=sim.A, H=sim.H, Q=sim.Q, R=sim.R,
                        init_mean=sim.x0, init_cov=np.eye(4)*10.0, rng=rng)
    Xp = pf.run(sim.Z)

    # Compare to KF baseline on same data
    kf = KalmanFilter(A=sim.A, H=sim.H, Q=sim.Q, R=sim.R,
                      x0=sim.x0.copy(), P0=np.eye(4)*10.0)
    Xk = kf.run(sim.Z)

    raw = rmse_position(sim.X, sim.Z)
    pfr = rmse_position(sim.X, Xp)
    kfr = rmse_position(sim.X, Xk)

    assert pfr < raw
    # PF may be a bit noisier; keep loose margin vs. KF
    assert pfr <= 1.25 * kfr + 0.05
