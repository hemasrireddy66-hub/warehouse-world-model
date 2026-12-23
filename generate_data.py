import random
import numpy as np
from simulator import random_state, ACTIONS
from mujoco_sim import step

def generate(n_traj, length, seed):
    rng = random.Random(seed)  # fixed seed = reproducible data
    states, actions = [], []
    for _ in range(n_traj):
        s = random_state(rng)
        traj_s, traj_a = [s], []
        for _ in range(length):
            a = rng.randrange(len(ACTIONS))
            s = step(s, ACTIONS[a], rng)
            traj_s.append(s)
            traj_a.append(a)
        states.append(traj_s)
        actions.append(traj_a)
    return np.array(states), np.array(actions)

for name, n_traj, seed in [("train", 2000, 1), ("test", 300, 2)]:
    states, actions = generate(n_traj, 20, seed)
    np.savez(f"{name}.npz", states=states, actions=actions)
    print(name, states.shape, actions.shape)
