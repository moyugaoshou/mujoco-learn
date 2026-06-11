import time
import math
import mujoco
import mujoco.viewer


model = mujoco.MjModel.from_xml_path("models/pendulum.xml")
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # 给电机输入一个周期变化的力矩
        data.ctrl[0] = 1.0 * math.sin(2.0 * data.time)

        # 前进一步
        mujoco.mj_step(model, data)

        # 打印状态
        print(
            f"time={data.time:.3f}, "
            f"angle={data.qpos[0]:.4f}, "
            f"velocity={data.qvel[0]:.4f}, "
            f"ctrl={data.ctrl[0]:.4f}"
        )

        viewer.sync()
        time.sleep(model.opt.timestep)