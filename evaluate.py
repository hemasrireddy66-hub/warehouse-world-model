import numpy as np
import joblib
import matplotlib.pyplot as plt
from train import encode, DELTAS

models = joblib.load("model.joblib")

def predict_batch(states, actions, rng=None):
    """rng=None gives the most likely future; otherwise samples one."""
    X = np.array([encode(s, a) for s, a in zip(states, actions)])
    labels = {}
    for name, m in models.items():
        p = m.predict_proba(X)
        if rng is None:
            idx = p.argmax(axis=1)
        else:
            idx = [rng.choice(len(row), p=row / row.sum()) for row in p]
        labels[name] = m.classes_[idx]

    out = []
    for (rx, ry, fx, d), r, f in zip(states, labels["robot"], labels["fork"]):
        dx, dy = DELTAS[r]
        out.append((np.clip(rx + dx, 0, 7), np.clip(ry + dy, 0, 7),
                    np.clip(fx + f // 2 - 1, 0, 7), 1 if f % 2 else -1))
    return np.array(out)

if __name__ == "__main__":
    data = np.load("test.npz")
    true, actions = data["states"], data["actions"]
    start = true[:, 0]
    pred = start.copy()
    model_err, base_err, exact = [], [], []

    for t in range(actions.shape[1]):
        pred = predict_batch(pred, actions[:, t])  # feeds on its own predictions
        real = true[:, t + 1]
        model_err.append(np.abs(pred[:, :2] - real[:, :2]).sum(axis=1).mean())
        base_err.append(np.abs(start[:, :2] - real[:, :2]).sum(axis=1).mean())
        exact.append((pred == real).all(axis=1).mean())

    for h in [1, 5, 10, 20]:
        print(f"step {h:2d}: model error {model_err[h-1]:.2f}, "
              f"baseline error {base_err[h-1]:.2f}, exact state {exact[h-1]:.1%}")

    steps = range(1, len(model_err) + 1)
    plt.plot(steps, model_err, label="World model")
    plt.plot(steps, base_err, label="No-change baseline")
    plt.xlabel("Prediction horizon (steps)")
    plt.ylabel("Robot position error (cells)")
    plt.legend()
    plt.savefig("error_vs_horizon.png")
    print("Saved error_vs_horizon.png")
