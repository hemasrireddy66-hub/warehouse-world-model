import random
import time
import mujoco
from simulator import SIZE, SHELVES, FORKLIFT_ROW, ACTIONS, MOVES, SLIP

def box(x, y, hx, hy, color):
    return (f'<geom type="box" pos="{x} {-y} 0.3" size="{hx} {hy} 0.3" '
            f'rgba="{color}"/>')

shelves = "".join(box(x, y, .45, .45, "0.5 0.55 0.6 1") for x, y in SHELVES)
walls = "".join([box(-.6, 3.5, .05, 4.1, "0.3 0.3 0.3 1"),
                 box(7.6, 3.5, .05, 4.1, "0.3 0.3 0.3 1"),
                 box(3.5, -.6, 4.1, .05, "0.3 0.3 0.3 1"),
                 box(3.5, 7.6, 4.1, .05, "0.3 0.3 0.3 1")])

XML = f"""
<mujoco>
  <worldbody>
    <light pos="3.5 -3.5 10"/>
    <geom type="plane" pos="3.5 -3.5 0" size="5 5 0.1" contype="0" conaffinity="0"/>
    {shelves}{walls}
    <body name="forklift" mocap="true">
      <geom type="box" size="0.45 0.45 0.3" rgba="0.9 0.5 0 1"/>
    </body>
    <body name="robot" pos="0 0 0.3">
      <joint name="x" type="slide" axis="1 0 0" damping="20"/>
      <joint name="y" type="slide" axis="0 1 0" damping="20"/>
      <geom type="cylinder" size="0.35 0.2" mass="1" rgba="0.85 0.15 0.15 1"/>
    </body>
  </worldbody>
  <actuator>
    <position joint="x" kp="100"/>
    <position joint="y" kp="100"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

def step(state, action, rng=random, viewer=None):
    rx, ry, fx, d = state

    nfx = fx + d  # forklift turns around if blocked
    if not 0 <= nfx < SIZE or (nfx, FORKLIFT_ROW) == (rx, ry):
        d, nfx = -d, fx

    dx, dy = MOVES[action]
    if rng.random() < SLIP:  # wheels slip, so the command is lost
        dx, dy = 0, 0

    mujoco.mj_resetData(model, data)
    data.qpos[:] = [rx, -ry]
    data.mocap_pos[0] = [nfx, -FORKLIFT_ROW, 0.3]
    data.ctrl[:] = [rx + dx, -(ry + dy)]

    if viewer is None:
        mujoco.mj_step(model, data, nstep=750)  # physics decides the result
    else:
        for _ in range(750):
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)

    return (int(round(data.qpos[0])), int(round(-data.qpos[1])), nfx, d)

if __name__ == "__main__":
    import sys
    import mujoco.viewer

    plan = sys.argv[1] if len(sys.argv) > 1 else "RRRDDDD"
    rx, ry, fx, d, seed = [int(a) for a in sys.argv[2:]] or [0, 2, 4, 1, 0]
    state, rng = (rx, ry, fx, d), random.Random(seed)

    data.qpos[:] = [rx, -ry]
    data.mocap_pos[0] = [fx, -FORKLIFT_ROW, 0.3]
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as v:
        v.cam.lookat[:] = [3.5, -3.5, 0]
        v.cam.distance = 14
        v.cam.azimuth = 90
        v.cam.elevation = -65
        v.sync()
        time.sleep(2)
        for ch in plan:
            state = step(state, ACTIONS["UDLRW".index(ch)], rng, viewer=v)
            print(ch, state)
        time.sleep(3)