"""Files generated at launch time: a TurtleBot 4 description with a sharper camera, and Nav2 parameters
with AMCL's initial pose set (the robot always starts at map (0, 0), facing +x)."""
from __future__ import annotations

import re
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory

OUT_DIR = Path.home() / ".ros" / "pf_bringup"


def robot_description(width=640, height=480):
    """TurtleBot 4 URDF with the OAK-D RGB-D camera at width x height (stock: 320 x 240). Returns the path."""
    import xacro
    src = Path(get_package_share_directory("nav2_minimal_tb4_description")) / "urdf" / "standard" / "turtlebot4.urdf.xacro"
    urdf = xacro.process_file(str(src)).toprettyxml(indent="  ")
    urdf, n = re.subn(r"<width>\s*320\s*</width>(\s*)<height>\s*240\s*</height>",
                      rf"<width>{width}</width>\1<height>{height}</height>", urdf)
    if n != 1:
        raise RuntimeError(f"expected exactly one 320 x 240 camera in the TurtleBot 4 description, found {n}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"turtlebot4_{width}x{height}.urdf"
    path.write_text(urdf)
    return path


def nav2_params(x=0.0, y=0.0, yaw=0.0):
    """Nav2's default parameters, with AMCL told where the robot starts. Returns the path."""
    src = Path(get_package_share_directory("nav2_bringup")) / "params" / "nav2_params.yaml"
    params = yaml.safe_load(src.read_text())
    amcl = params["amcl"]["ros__parameters"]
    amcl["set_initial_pose"] = True
    amcl["initial_pose"] = {"x": x, "y": y, "z": 0.0, "yaw": yaw}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "nav2_params.yaml"
    path.write_text(yaml.safe_dump(params, sort_keys=False))
    return path
