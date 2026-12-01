import mujoco


MODEL_XML = """
<mujoco model="first_physics_test">
    <option timestep="0.002" gravity="0 0 -9.81"/>

    <worldbody>
        <geom name="ground"
              type="plane"
              size="2 2 0.1"
              rgba="0.7 0.7 0.7 1"/>

        <body name="falling_sphere" pos="0 0 1">
            <freejoint/>
            <geom name="sphere"
                  type="sphere"
                  size="0.1"
                  mass="1"
                  rgba="0.2 0.4 0.9 1"/>
        </body>
    </worldbody>
</mujoco>
"""


def main() -> None:
    model = mujoco.MjModel.from_xml_string(MODEL_XML)
    data = mujoco.MjData(model)

    initial_height = data.qpos[2]

    for _ in range(500):
        mujoco.mj_step(model, data)

    final_height = data.qpos[2]

    print(f"MuJoCo version: {mujoco.__version__}")
    print(f"Initial sphere height: {initial_height:.3f} m")
    print(f"Final sphere height:   {final_height:.3f} m")
    print(f"Simulation time:       {data.time:.3f} s")


if __name__ == "__main__":
    main()
