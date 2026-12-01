
import mujoco
import mujoco.viewer

MODEL_XML = """
<mujoco model="first_visual_scene">
    <worldbody>
        <light pos="0 0 3" dir="0 0 -1"/>

        <geom name="ground"
              type="plane"
              size="2 2 0.1"
              rgba="0.7 0.7 0.7 1"/>

        <body name="box" pos="0 0 0.5">
            <freejoint/>
            <geom type="box"
                  size="0.15 0.15 0.15"
                  mass="1"
                  rgba="0.2 0.5 0.9 1"/>
        </body>
    </worldbody>
</mujoco>
"""


def main():
    model = mujoco.MjModel.from_xml_string(MODEL_XML)
    data = mujoco.MjData(model)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            mujoco.mj_step(model, data)
            viewer.sync()


if __name__ == "__main__":
    main()
