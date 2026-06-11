import time
import math
import mujoco
import mujoco.viewer


model = mujoco.MjModel.from_xml_path("models/cartpole.xml")
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # 人为给一个较强的周期推力
        data.ctrl[0] = 40.0 * math.sin(3.0 * data.time)

        mujoco.mj_step(model, data)

        if int(data.time * 1000) % 200 == 0:
            theta = data.qpos[1]
            angle_error = ((theta - math.pi + math.pi) % (2 * math.pi)) - math.pi

            print(
                f"time={data.time:.3f}, "
                f"x={data.qpos[0]:.3f}, "
                f"theta={theta:.3f}, "
                f"angle_error={angle_error:.3f}, "
                f"ctrl={data.ctrl[0]:.3f}"
            )

        viewer.sync()
        time.sleep(model.opt.timestep)