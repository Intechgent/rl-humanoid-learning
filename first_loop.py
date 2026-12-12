import time
import numpy as np
import mujoco
import mujoco.viewer

# Load the robot (the "environment")
model = mujoco.MjModel.from_xml_path("mujoco_menagerie/booster_t1/scene.xml")
data = mujoco.MjData(model)

print("Number of motors (size of the action):", model.nu)


def reset():
    # Start from the standing pose saved in the model ("home" keyframe)
    mujoco.mj_resetDataKeyframe(model, data, 0)


def reward(data):
    # Our first reward: height of the robot's body above the floor.
    # Standing tall = high reward, lying on the floor = low reward.
    return data.qpos[2]


reset()
home_ctrl = data.ctrl.copy()   # motor targets that hold the standing pose
total = 0.0
step = 0
with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # POLICY: here it's random. A trained network would go here.
        # Each motor gets a target joint angle: the standing pose plus random noise.
        action = home_ctrl + np.random.uniform(-0.3, 0.3, size=model.nu)
        data.ctrl[:] = action

        mujoco.mj_step(model, data)      # simulator moves forward one tiny step
        r = reward(data)
        total += r
        step += 1

        if step % 100 == 0:
            print(f"step {step:5d}   height reward {r:.2f}   total so far {total:.1f}")

        # EPISODE ENDS when the robot has fallen
        if data.qpos[2] < 0.3:
            print(f"--- Fell over after {step} steps. Episode return = {total:.1f}. Resetting.\n")
            reset()
            total, step = 0.0, 0

        viewer.sync()
        time.sleep(model.opt.timestep)