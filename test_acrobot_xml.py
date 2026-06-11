import time
import math
import mujoco
import mujoco.viewer


model = mujoco.MjModel.from_xml_path("models/acrobot.xml")
data = mujoco.MjData(model)

print("nq =", model.nq)
print("nv =", model.nv)
print("nu =", model.nu)

print("qpos[0] = shoulder angle theta1")
print("qpos[1] = elbow angle theta2")
print("qvel[0] = shoulder angular velocity")
print("qvel[1] = elbow angular velocity")
print("ctrl[0] = elbow torque")

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        # 先给肘关节一个周期性力矩，观察双摆是否能动
        data.ctrl[0] = 6.0 * math.sin(2.0 * data.time)

        mujoco.mj_step(model, data)

        tip_id = model.site("tip").id
        tip_pos = data.site_xpos[tip_id]

        if int(data.time * 1000) % 200 == 0:
            print(
                f"time={data.time:.3f}, "
                f"theta1={data.qpos[0]:.4f}, "
                f"theta2={data.qpos[1]:.4f}, "
                f"theta1_dot={data.qvel[0]:.4f}, "
                f"theta2_dot={data.qvel[1]:.4f}, "
                f"tip_z={tip_pos[2]:.4f}, "
                f"ctrl={data.ctrl[0]:.4f}"
            )

        viewer.sync()
        time.sleep(model.opt.timestep)