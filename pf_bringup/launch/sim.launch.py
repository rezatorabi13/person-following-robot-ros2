"""The whole system with one command:
Gazebo (depot warehouse + walking people) + TurtleBot 4 (640 x 480 RGB-D camera) + Nav2 (AMCL on the depot map)
+ pf_perception + pf_follower.

    ros2 launch pf_bringup sim.launch.py                       # demo scenario, Gazebo + RViz windows
    ros2 launch pf_bringup sim.launch.py scenario:=aisle headless:=True device:=cpu
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    from pf_bringup.scenarios import write_world
    from pf_bringup.sim_files import nav2_params, robot_description

    arg = lambda name: LaunchConfiguration(name).perform(context)
    headless = arg("headless")
    width, height = (int(v) for v in arg("camera").lower().split("x"))
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(get_package_share_directory("nav2_bringup"), "launch",
                                                   "tb4_simulation_launch.py")),
        launch_arguments={
            "world": str(write_world(arg("scenario"))),
            "robot_sdf": str(robot_description(width, height)),
            "params_file": str(nav2_params()),
            "headless": headless,
            "use_rviz": "False" if headless == "True" else "True",
        }.items())

    camera = {"~/image": "/rgbd_camera/image", "~/depth": "/rgbd_camera/depth_image",
              "~/camera_info": "/rgbd_camera/camera_info"}
    perception = Node(
        package="pf_perception", executable="perception", output="screen",
        parameters=[os.path.join(get_package_share_directory("pf_perception"), "config", "perception.yaml"),
                    {"use_sim_time": True, "device": arg("device"), "registration_mode": arg("registration")}],
        remappings=list(camera.items()))
    follower = Node(
        package="pf_follower", executable="follower", output="screen",
        parameters=[os.path.join(get_package_share_directory("pf_follower"), "config", "follower.yaml"),
                    {"use_sim_time": True}])
    # start our nodes once Nav2 is up
    return [sim, TimerAction(period=float(arg("start_delay")), actions=[perception, follower])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("scenario", default_value="demo", description="demo | open | aisle | crossing"),
        DeclareLaunchArgument("headless", default_value="False", description="True: no Gazebo / RViz windows"),
        DeclareLaunchArgument("device", default_value="", description="YOLO device: '' (GPU if available) or cpu"),
        DeclareLaunchArgument("camera", default_value="640x480", description="RGB-D camera resolution"),
        DeclareLaunchArgument("registration", default_value="auto",
                              description="gesture | closest | auto (gesture, else the closest person after 8 s)"),
        DeclareLaunchArgument("start_delay", default_value="15.0", description="seconds before starting our nodes"),
        OpaqueFunction(function=setup),
    ])
