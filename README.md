# Warehouse World Model (Problem Statement 9)

A neural network learns how a small warehouse changes over time, predicts
the future for a robot's plan, and compares it with the simulator.

## Environment
- 8x8 grid with shelves and one forklift moving along row 3
- State: robot x, robot y, forklift x, forklift direction
- Actions: up, down, left, right, wait
- Each robot move has a 10% chance of slipping (robot stays still)

## How to run (Windows)
    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    python generate_data.py
    python train.py
    python evaluate.py
    streamlit run app.py

## Training
- Data: 2,000 trajectories x 20 steps = 40,000 transitions (seed 1)
- Test: 300 separate trajectories x 20 steps = 6,000 transitions (seed 2)
- Model: two scikit-learn MLPClassifiers (robot move, forklift move)
- Input: 93 features (positions, direction and action)
- Parameters: hidden layers (128, 64), max_iter=60, early stopping,
  random_state=0, default Adam optimiser

## Results
One-step test accuracy: robot 93.9%, forklift 100%.

| Steps ahead | Model error (cells) | No-change baseline (cells) |
|---|---|---|
| 1 | 0.05 | 0.50 |
| 5 | 0.34 | 1.49 |
| 10 | 0.60 | 2.10 |
| 20 | 1.15 | 2.88 |

## Limitations
- Random slips cannot be predicted
- Errors grow with longer plans
- Works only for this warehouse layout