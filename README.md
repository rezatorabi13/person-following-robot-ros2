![banner](media/banner.png)

# ros2-person-following-robot

**A mobile robot that finds the person who raises a hand and follows them through a warehouse, avoiding obstacles along the way.** Built with ROS 2 Jazzy, Nav2 and Gazebo Harmonic, on a simulated TurtleBot 4.

![demo](media/demo.gif)

*Left: the robot's camera, with every detected person (green), the target (red) and its pose skeleton. Right: the map, with the robot's path, the detected people and the follow / lost state. The target stops while another person crosses in front of the robot, then walks into an aisle between the racks. Full video: [media/demo.mp4](media/demo.mp4).*

## Gesture registration

A person raises a hand and holds it for one second to become the robot's target. Below, the robot's perception code runs on a real stock video:

![gesture registration](media/gesture.gif)

*Video: [Pexels #10374292](https://www.pexels.com/video/man-waving-his-hand-while-looking-at-the-camera-10374292/) (Pexels License). The clip is not redistributed here; `tools/gesture_demo.py` downloads it.*

## Architecture

```mermaid
flowchart LR
    subgraph Gazebo["Gazebo Harmonic: depot warehouse + walking people"]
        CAM["RGB-D camera<br/>640 x 480, 10 Hz"]
        LIDAR["2D lidar"]
    end
    subgraph Perception["pf_perception"]
        YOLO["YOLO26-pose<br/>boxes + 17 keypoints"] --> TRACK["BoT-SORT<br/>track IDs"]
        TRACK --> DEPTH["depth → 3D<br/>tf2 → map frame"]
        TRACK --> GEST["raised-hand<br/>detection"]
        DEPTH --> TARGET["target selection<br/>registration · plausibility · re-acquisition"]
        GEST --> TARGET
    end
    subgraph Follower["pf_follower"]
        SM["FOLLOW / LOST / SEARCH / STOP"]
    end
    subgraph Nav2["Nav2"]
        AMCL["AMCL"]
        PLAN["planner + MPPI controller<br/>+ collision monitor"]
    end
    CAM --> YOLO
    CAM --> DEPTH
    LIDAR --> AMCL
    LIDAR --> PLAN
    TARGET -- "/person_follower/target" --> SM
    SM -- "NavigateToPose / Spin" --> PLAN
    PLAN -- "/cmd_vel" --> Gazebo
```

## Perception pipeline

| Step | How | Output |
|---|---|---|
| Detection + pose | **YOLO26s-pose** (Ultralytics): person boxes and 17 COCO body keypoints in one network | boxes, keypoints |
| Tracking | **BoT-SORT** with camera-motion compensation (sparse optical flow), tuned for a low-mounted camera that often sees people cut off at the shoulders | a stable ID per person |
| 3D localization | **RGB-D**: the 25th percentile of the depth over each person's upper body (robust to the background visible between the legs), back-projected with the camera intrinsics and transformed into the **map frame** with **tf2** | `vision_msgs/Detection3DArray` |
| Gesture registration | a wrist clearly above its shoulder, held for 1 s, makes that person the target. In simulation, where the animated people cannot raise a hand, the closest person in front is chosen after 8 s. | the target ID |
| Keeping the target | the target's track is followed. A measurement implying an impossible jump (> 2 m/s) is rejected. When the target's track is lost, a new track near the last-seen position (in a radius that grows with the time lost) is accepted as the target. | `/person_follower/target` |
| Visualisation | RViz markers for people and the target; an annotated camera image | `/person_follower/markers`, `/person_follower/debug_image` |

The follower turns the target's position into **Nav2** goals: it drives to a point 1.2 m in front of the person, facing them. When the person disappears, it goes to where they were last seen, then spins on the spot to search.

## Results

From the demo run above (57 s of walking, YOLO on the GPU):

| Metric | Value |
|---|---|
| Target in view (after the walk starts) | 77% of the time |
| Target position error (median / 90th percentile) | 0.18 m / 0.43 m |
| Following the wrong person | about 1 s (2.5% of the time), during the crossing |
| Closest approach to any person | 0.69 m (the crossing person walking past the robot) |
| Final distance to the target | 1.53 m (follow distance: 1.2 m) |
| Perception time per frame (YOLO26s-pose + BoT-SORT, 640 px, RTX 4070 laptop GPU in WSL2) | about 54 ms |
| Gesture registration on the real video | target registered 1.25 s into the clip (the rule requires a 1 s hold) |

## Limitations

- **All simulated people look the same** (one Gazebo actor model), so identity is kept from *where* people are, not how they look. During the crossing, the robot briefly took the other person as the target before correcting itself. Appearance re-identification would remove that, and needs people that look different.
- **The robot lags behind on turns.** The TurtleBot 4 is limited to 0.5 m/s by Nav2's configuration, so the simulated people walk at 0.45 m/s. With a 72° camera mounted 24 cm above the floor, a person who turns a corner leaves the image quickly; the LOST and SEARCH states then bring them back.
- **Simulation only.** On a real robot, the same nodes would subscribe to the real camera's topics. The parameters (thresholds, follow distance) would need tuning.

## Run it

**Requirements:** Ubuntu 24.04 with ROS 2 Jazzy, Nav2, Gazebo Harmonic and the TurtleBot 4 simulation:
```bash
sudo apt install ros-jazzy-desktop ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-ros-gz \
                 ros-jazzy-nav2-minimal-tb4-sim ros-jazzy-vision-msgs python3-venv
```
**Python packages:** in a virtual environment that can also see the system's ROS packages:
```bash
python3 -m venv --system-site-packages ~/venvs/ros-yolo && source ~/venvs/ros-yolo/bin/activate
pip install ultralytics lap "numpy<2"
```
**Build and run:**
```bash
mkdir -p ~/pfr_ws/src && cd ~/pfr_ws/src && git clone <this repository>
source /opt/ros/jazzy/setup.bash && cd ~/pfr_ws && python -m colcon build --symlink-install
source install/setup.bash
ros2 launch pf_bringup sim.launch.py            # Gazebo + RViz; scenario:=demo | open | aisle | crossing
```
The YOLO weights are taken from the `model` path in `pf_perception/config/perception.yaml`; if that file does not exist, Ultralytics downloads `yolo26s-pose.pt` automatically. Run colcon with the venv's Python (`python -m colcon`), so the nodes can import Ultralytics.

**Re-create the media:**
```bash
python3 tools/record_demo.py --scenario demo --out media/run_demo                       # in the ROS environment
python tools/render_demo.py media/run_demo --mp4 media/demo.mp4 --gif media/demo.gif    # any Python: no ROS needed
python tools/gesture_demo.py --mp4 media/gesture.mp4 --gif media/gesture.gif
```

## Repository layout

```
pf_perception/   perception node: YOLO26-pose, BoT-SORT, depth → 3D, gesture, target selection, drawing
pf_follower/     follow / lost / search / stop state machine on Nav2 actions
pf_bringup/      launch file, scenarios (walking people), generated robot description (640 x 480 camera)
tools/           record a run, render the demo video, gesture demo on a real clip
media/           demo videos and GIFs
```

## Credits

- [Ultralytics YOLO26 and BoT-SORT](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
- [Nav2](https://github.com/ros-navigation/navigation2): depot world, map and TurtleBot 4 simulation
- Gazebo walking-actor model: [Gazebo Fuel](https://fuel.gazebosim.org/1.0/Mingfei/models/actor)
- Gesture video: [Pexels #10374292](https://www.pexels.com/video/man-waving-his-hand-while-looking-at-the-camera-10374292/)

License: [AGPL-3.0](LICENSE).
