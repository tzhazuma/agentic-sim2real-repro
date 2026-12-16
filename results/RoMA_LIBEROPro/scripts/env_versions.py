import platform
import sys
import importlib.metadata as md

print("python", sys.version.split()[0], platform.platform())
for pkg in ["libero", "robosuite", "mujoco", "bddl", "numpy", "scipy", "torch", "roma-robotics", "huggingface_hub", "Pillow", "matplotlib", "gym", "opencv-python"]:
    try:
        print(pkg, md.version(pkg))
    except Exception as e:
        print(pkg, "MISSING", repr(e))
