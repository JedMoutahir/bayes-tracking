# Bayes Tracking: Kalman & Particle Filters (2D CV model)

Fully working, well-tested 2D constant-velocity (CV) tracking with:
- **Kalman Filter (KF)** for linear-Gaussian case
- **Particle Filter (PF)** with systematic resampling
- Synthetic simulator with tunable process/measurement noise
- Small, dependency-light test suite (`pytest`)

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
python demo_cv2d.py
```

## Model
State: x = [px, py, vx, vy]^T
Transition: CV with dt (discrete white-noise acceleration variance process_var)
Measurement: z = [px, py] + N(0, R)

## Files
bayes_tracking/simulate.py : dataset generator & model matrices

bayes_tracking/kalman.py : KalmanFilter class

bayes_tracking/particle.py : ParticleFilter class (systematic resampling)

bayes_tracking/metrics.py : RMSE utilities

demo_cv2d.py : plot true vs. noisy vs. KF vs. PF

## Notes
Designed to be tiny and reliable (NumPy + Matplotlib for demo only).

Tests ensure filters beat raw measurements in RMSE and remain stable.