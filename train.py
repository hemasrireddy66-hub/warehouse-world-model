import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier

DELTAS = [(0, -1), (0, 1), (-1, 0), (1, 0), (0, 0)]  # robot: up, down, left, right, stay

def encode(state, action):
    rx, ry, fx, d = state
    x = np.zeros(64 + 8 + 15 + 1 + 5)
    x[ry * 8 + rx] = 1          # robot cell
    x[64 + fx] = 1              # forklift position
    x[72 + (rx - fx) + 7] = 1   # robot position relative to forklift
    x[87] = d                   # forklift direction
    x[88 + action] = 1
    return x

def load(name):
    data = np.load(f"{name}.npz")
    X, y_robot, y_fork = [], [], []
    for states, actions in zip(data["states"], data["actions"]):
        for s, a, ns in zip(states[:-1], actions, states[1:]):
            X.append(encode(s, a))
            y_robot.append(DELTAS.index((ns[0] - s[0], ns[1] - s[1])))
            y_fork.append((ns[2] - s[2] + 1) * 2 + int(ns[3] == 1))
    return np.array(X), np.array(y_robot), np.array(y_fork)

if __name__ == "__main__":
    X, y_robot, y_fork = load("train")
    X_test, t_robot, t_fork = load("test")
    models = {}
    for name, y, t in [("robot", y_robot, t_robot), ("fork", y_fork, t_fork)]:
        m = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60,
                          early_stopping=True, random_state=0, verbose=True)
        m.fit(X, y)
        print(name, "test accuracy:", round(m.score(X_test, t), 4))
        models[name] = m
    joblib.dump(models, "model.joblib")
    print("Saved model.joblib")
