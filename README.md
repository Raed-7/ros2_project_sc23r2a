# Autonomous Robot: Navigation and Colour Detection (ROS 2)

A ROS 2 Humble package that drives a TurtleBot3 around a mapped environment in Gazebo, detects red, green and blue boxes from its camera in real time, and stops within about 1 metre of the blue box.

Built for the Intelligent Systems and Robotics module at the University of Leeds (April to May 2026).

**Demo video (6x speed):** https://youtu.be/MQVjmoShTaI

## What it does

1. Loads a pre-built map (`map/map.yaml`) and uses Nav2 for localisation and path planning.
2. Drives through a fixed sequence of waypoints with the `NavigateToPose` action: out of the start room, past the red box, past the green box, and into the area where the blue box is.
3. Runs colour detection on every camera frame and marks each detected box on a live camera window.
4. At the last waypoint, it switches to visual control. It turns until the blue box is centred in the image, then moves forwards or backwards until the box appears at the size that corresponds to roughly 1 m away, and stops.

## How it works

### Colour detection (OpenCV)

- Each camera frame (`/camera/image_raw`) is converted from BGR to HSV.
- `cv2.inRange` builds a mask for each colour. Red needs two hue ranges because it wraps around 0/180 in OpenCV's HSV, so the two masks are combined.
- `cv2.findContours` finds blobs in each mask, and the largest one is kept.
- Small blobs are ignored (area under 100 px for red and green, under 1,200 px for blue) to cut down on noise.
- For the blue box, the contour's centre x position and area are stored and used for the final approach.

### Navigation (Nav2)

- Waypoints are `(x, y, yaw)` poses in the map frame. Yaw is converted to a quaternion before each goal is sent.
- Goals are sent one at a time with the `NavigateToPose` action client. When a goal finishes or is rejected, the robot moves on to the next waypoint.
- Blue detections are ignored while the robot follows the route, so a glimpse of the blue box can't pull it off course.

### Stopping at about 1 m

The camera gives no depth, so contour area stands in for distance:

| Situation | Action |
|---|---|
| Blue box not visible | Rotate slowly for up to 8 s, then stop at the waypoint |
| Box off centre (more than 70 px) | Turn towards it |
| Area well below target (18,000 px ± 5,000) | Creep forwards |
| Area above target | Back up |
| Area in range for 3 frames in a row | Stop: mission complete |

The control loop is a simple state machine: `FOLLOW_PATH` → `FINAL_BLUE` → `DONE`.

## Repository layout

```
ros2_project_sc23r2a/
├── ros2_project_sc23r2a/
│   └── robot_controller.py   # detection, navigation and control node
├── map/
│   ├── map.pgm               # occupancy grid
│   └── map.yaml              # 0.05 m/pixel
├── package.xml
├── setup.py
└── setup.cfg
```

## Running it

Requires ROS 2 Humble, Nav2, TurtleBot3 packages, `cv_bridge` and OpenCV. The Gazebo world used in the module isn't included in this repo.

```bash
# in your ROS 2 workspace
cd ~/ros2_ws/src
git clone https://github.com/Raed-7/ros2_project_sc23r2a.git
cd ~/ros2_ws
colcon build --packages-select ros2_project_sc23r2a
source install/setup.bash

# with the simulation and Nav2 running (using map/map.yaml), start the node
ros2 run ros2_project_sc23r2a robot_controller
```

## Limitations

- The waypoints are hard-coded for this map, so a new environment needs new coordinates.
- Distance comes from contour area, which depends on the box size and the camera, and it needed tuning for this setup.
- The fixed HSV thresholds work in simulation but would need recalibrating under real lighting.

## Built with

Python, ROS 2 Humble, Nav2, OpenCV, Gazebo, TurtleBot3
