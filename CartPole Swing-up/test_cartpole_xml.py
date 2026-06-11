import time
import math
import mujoco
import mujoco.viewer


model = mujoco.MjModel.from_xml_path("models/cartpole.xml")
data = mujoco.MjData(model)

print("nq =", model.nq)
print("nv =", model.nv)
print("nu =", model.nu) 

print("qpos meaning:")
print("qpos[0] = cart x")
print("qpos[1] = pole theta")

print("qvel meaning:")
print("qvel[0] = cart x velocity")
print("qvel[1] = pole angular velocity")

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # 给小车一个周期性水平推力，先观察模型能不能正常动
        data.ctrl[0] = 10.0 * math.sin(2.0 * data.time)

        mujoco.mj_step(model, data)

        if int(data.time * 1000) % 200 == 0:
            print(
                f"time={data.time:.3f}, "
                f"x={data.qpos[0]:.4f}, "
                f"theta={data.qpos[1]:.4f}, "
                f"x_dot={data.qvel[0]:.4f}, "
                f"theta_dot={data.qvel[1]:.4f}, "
                f"ctrl={data.ctrl[0]:.4f}"
            )

        viewer.sync()
        time.sleep(model.opt.timestep)