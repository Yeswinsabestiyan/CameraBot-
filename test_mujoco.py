import mujoco

# Test basic model loading
xml = """<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
  </worldbody>
</mujoco>"""

m = mujoco.MjModel.from_xml_string(xml)
print("MuJoCo version:", mujoco.__version__)
print("Model loaded successfully!")
print("Number of velocities (nv):", m.nv)
print("Number of positions (nq):", m.nq)
print("Number of bodies:", m.nbody)
print("Number of geoms:", m.ngeom)