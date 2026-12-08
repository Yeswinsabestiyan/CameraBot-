import mujoco
import mujoco.viewer

# Check what launch_passive returns
import inspect
print("launch_passive signature:")
print(inspect.signature(mujoco.viewer.launch_passive))

# Check the returned object type
model = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><geom name="floor" type="plane" size="1 1 0.1"/></worldbody></mujoco>""")
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    print(f"\nViewer type: {type(viewer)}")
    print(f"Viewer dir: {[x for x in dir(viewer) if not x.startswith('_')]}")