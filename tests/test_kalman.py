import numpy as np
from bayes_tracking.simulate import simulate_cv2d
from bayes_tracking.kalman import KalmanFilter
from bayes_tracking.metrics import rmse_position

def test_kalman_beats_raw():
    rng = np.random.default_rng(0)
    sim = simulate_cv2d(N=150, dt=1.0, process_var=0.1, meas_var=2.0,
                        x0=np.array([0.,0.,1.,0.5]), rng=rng)
    kf = KalmanFilter(A=sim.A, H=sim.H, Q=sim.Q, R=sim.R,
                      x0=sim.x0.copy(), P0=np.eye(4)*10.0)
    Xk = kf.run(sim.Z)
    raw = rmse_position(sim.X, sim.Z)
    kfr = rmse_position(sim.X, Xk)
    # KF must significantly improve over raw and be under measurement std
    assert kfr < raw
    assert kfr < np.sqrt(2.0) + 0.1
