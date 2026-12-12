import numpy as np
import mujoco

# Load the Booster T1 robot and its floor
model = mujoco.MjModel.from_xml_path("mujoco_menagerie/booster_t1/scene.xml")
data = mujoco.MjData(model)

MAX_STEPS = 2500  # one episode lasts at most 2500 steps = 5 seconds


def reward(data):
    # Same reward as before: body height in metres
    return data.qpos[2]


def run_episode(noise):
    """Run one episode with a policy that adds random noise of this size."""
    mujoco.mj_resetDataKeyframe(model, data, 0)   # start from the "home" standing pose
    home_ctrl = data.ctrl.copy()
    total = 0.0
    for step in range(MAX_STEPS):
        action = home_ctrl + np.random.uniform(-noise, noise, size=model.nu)
        data.ctrl[:] = action
        mujoco.mj_step(model, data)
        total += reward(data)
        if data.qpos[2] < 0.3:                  # fell over: episode ends early
            return total, step + 1
    return total, MAX_STEPS                     # survived the full 5 seconds


# Three "policies": no noise, a little noise, a lot of noise
for noise in [0.0, 0.3, 0.8]:
    returns, lengths = [], []
    for episode in range(5):
        ret, length = run_episode(noise)
        returns.append(ret)
        lengths.append(length)
    print(f"noise {noise:.1f}:  average return {np.mean(returns):7.1f}   "
          f"average steps survived {np.mean(lengths):6.0f} / {MAX_STEPS}")