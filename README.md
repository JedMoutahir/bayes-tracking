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
