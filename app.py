import random
import subprocess
import sys
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from simulator import SHELVES, FORKLIFT_ROW, ACTIONS
from mujoco_sim import step
from evaluate import predict_batch

st.set_page_config(page_title="Warehouse World Model", page_icon="📦", layout="wide")

with st.sidebar:
    st.header("Starting state")
    rx = st.slider("Robot x", 0, 7, 0)
    ry = st.slider("Robot y", 0, 7, 2)
    fx = st.slider("Forklift x", 0, 7, 4)
    d = st.radio("Forklift heading", [1, -1], horizontal=True,
                 format_func=lambda v: "Right" if v == 1 else "Left")
    seed = st.number_input("Simulator seed", 0, 9999, 0)

st.title("Warehouse World Model")
st.write("Test two robot plans and compare what the model predicts "
         "with what the MuJoCo simulator does.")

if (rx, ry) in SHELVES or (rx, ry) == (fx, FORKLIFT_ROW):
    st.error("The robot is on a shelf or the forklift. Move it in the sidebar.")
    st.stop()
start = (rx, ry, fx, d)

def run(plan):
    acts = ["UDLRW".index(ch) for ch in plan]
    likely, real = [start], [start]
    samples = [np.array([start] * 100)]
    rng, sim_rng = np.random.default_rng(0), random.Random(seed)
    for a in acts:
        likely.append(tuple(predict_batch([likely[-1]], [a])[0]))
        samples.append(predict_batch(samples[-1], [a] * 100, rng))
        real.append(step(real[-1], ACTIONS[a], sim_rng))
    return np.array(likely), np.array(real), np.array(samples)

def draw(likely, real, samples):
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.axhspan(FORKLIFT_ROW - .5, FORKLIFT_ROW + .5, color="#FFE8C2")
    for x, y in SHELVES:
        ax.add_patch(plt.Rectangle((x - .5, y - .5), 1, 1, color="#7B8794"))
    for i in range(20):
        ax.plot(samples[:, i, 0], samples[:, i, 1], color="#2563EB", alpha=.07, lw=4)
    ax.plot(likely[:, 0], likely[:, 1], "--o", color="#2563EB", label="Predicted")
    ax.plot(real[:, 0], real[:, 1], "-x", color="#15803D", label="Actual")
    ax.plot(start[0], start[1], "o", color="#DC2626", ms=16, label="Robot")
    ax.plot(start[2], FORKLIFT_ROW, "s", color="#D96C00", ms=16, label="Forklift")
    ax.set(xlim=(-.5, 7.5), ylim=(7.5, -.5), aspect="equal")
    ax.set_xticks(range(8))
    ax.set_yticks(range(8))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.07), ncol=4,
              frameon=False, fontsize=8, markerscale=.6)
    st.pyplot(fig, width=450)
    plt.close(fig)

demo, results = st.tabs(["Compare plans", "Model accuracy"])

with demo:
    st.caption("U up, D down, L left, R right, W wait")
    for col, name, default in zip(st.columns(2), ["Plan A", "Plan B"],
                                  ["RRRDDDD", "WWDDRRR"]):
        with col, st.container(border=True):
            plan = st.text_input(name, default).upper().strip()
            if not plan or not set(plan) <= set("UDLRW"):
                st.error("Use only U, D, L, R and W.")
                continue
            likely, real, samples = run(plan)
            error = np.abs(likely[1:, :2] - real[1:, :2]).sum(axis=1)
            sure = (samples[-1][:, :2] == likely[-1, :2]).all(axis=1).mean()
            m = st.columns(3)
            m[0].metric("Final error", f"{error[-1]} cells")
            m[1].metric("Average error", f"{error.mean():.2f}")
            m[2].metric("Confidence", f"{sure:.0%}")
            draw(likely, real, samples)
            if sys.platform == "win32" and st.button("Watch in 3D", key=name):
                subprocess.Popen([sys.executable, "mujoco_sim.py", plan,
                                  *map(str, start), str(seed)])

with results:
    st.image("error_vs_horizon.png", width=650)
    st.info("Limitations: random 10% slips can't be predicted, errors grow with "
            "longer plans, and the model only knows this warehouse layout.")
