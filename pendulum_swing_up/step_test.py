import mujoco

XML = """
<mujoco>
    <option timestep="0.01" gravity="0 0 -9.81"/>

    <worldbody>
        <geom name="floor" type="plane" size="2 2 0.1"/>

        <body name="box" pos="0 0 1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1"/>
        </body>
    </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

for i in range(100):
    mujoco.mj_step(model, data)
    print(f"step={i}, time={data.time:.3f}, z={data.qpos[2]:.4f}")