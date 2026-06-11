import mujoco
import mujoco.viewer

XML = """
<mujoco>
    <option gravity="0 0 -9.81"/>

    <worldbody>
        <light pos="0 0 3"/>
        <geom name="floor" type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>

        <body name="box" pos="0 0 1">
            <freejoint/>
            <geom type="box" size="0.1 0.1 0.1" rgba="0.2 0.5 0.9 1"/>
        </body>
    </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)

mujoco.viewer.launch(model, data)