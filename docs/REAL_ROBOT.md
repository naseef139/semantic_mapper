# Real-robot test, 31 December 2026

The mapping package was run on recordings from a real four-wheel-steering robot in an indoor test area. The robot was **driven by hand**
(keyboard); there was no autonomous exploration, Nav2 or live detection. Everything was recorded first and the objects were
detected afterwards with [`real_robot/run.sh`](../real_robot/run.sh).

**Result:** one 34 m drive (250 s) gave a consistent map with 49 confirmed objects. Object positions have **not** been compared with
tape measurements, so there is no recall, precision or position error for the real robot yet.

![Object map of the test area](real_object_map.png)

What the camera saw, with the detected objects and their distances (pictures without people):

![Detections in four camera pictures](real_detections.jpg)

The recorded drive in RViz2 after 110 s, with camera picture, lidar map, robot path and object markers:

![Recorded drive in RViz2](real_rviz.png)

## Setup

| Part | Hardware / software |
|---|---|
| Computer | NVIDIA Jetson AGX Orin (SLAM, wheel control, recording, detection); second Jetson for the camera |
| Lidar | Unitree L1, Point-LIO odometry, map builder with loop closure |
| Camera | Luxonis OAK-D Pro W, colour 1280x720, aligned depth 640x360, 10 Hz |
| Detector | YOLO-World `yolov8l-worldv2`, 1 image per second of recording |

## Hardware tests

| Test | Result |
|---|---|
| Sensor rates, robot parked | colour and depth 10 Hz without gaps, lidar 9.75 Hz |
| SLAM health | parked 638 of 638 checks good, short drive 2722 of 2722, main drive 2502 of 2502 |
| SLAM drift, robot parked | about 3 cm |
| Steering servos on the CAN bus | all 4 sending at 50 Hz; longest gap 31 ms (short drive) and 28 ms (main drive); no new bus errors |
| Stereo calibration of the camera | median row error 0.17 px over 749 matches: no recalibration needed |
| Camera tilt in the robot model | was 4.6 deg, measured about 0.5 deg: corrected. The floor was seen 9 cm too high at 2 m and 21 cm at 3.6 m, now within 0.2 cm (1.6 to 3.6 m) |
| Box at about 2 m | camera 2.08 m, lidar 2.06 m |
| Lidar angle (yaw) in the robot model | wrong by about 3.6 deg: corrected, see below |
| False obstacles 0.6 to 1.0 m ahead | 49 to 57 map cells from very near lidar returns; 0 with a minimum range of 0.68 m |
| Short straight drive | SLAM 1.570 m, raw lidar scan matching 1.575 m, wheels 1.676 m |

### Camera tilt

The camera looked at a flat floor. With the old tilt the floor seemed to rise with distance, which also raises every object.

![Measured floor height before and after the tilt fix](real_floor.png)

### Steering servos

Every servo sends a message every 20 ms. A long gap would mean a loose cable or a failing bus. No gap was longer than 31 ms.

![Longest time without a message for each servo](real_servo_gaps.png)

### Lidar angle

The angle could not be measured with the robot parked. When the robot drives straight, the lidar must see it move straight ahead, so
older drives were used: the lidar saw a sideways motion of 3.4 to 4.3 deg. After correcting the robot model by 3.6 deg,
the main drive shows 1.2 deg. The rest can be the lidar or the robot pulling slightly to one side.

![Sideways angle while driving straight](real_lidar_yaw.png)

An independent check with the camera: both sensors must see the same thing in the same direction.

![Direction difference between camera and lidar](real_camera_lidar.png)

### Wheel distance

The wheels count 3 to 7 % too much compared with SLAM, most likely because the wheel radius in the controller is slightly too large.
The map uses SLAM, so the object positions are not affected.

![SLAM distance divided by wheel distance](real_wheel_distance.png)

Over the 34 m drive the wheel path and the SLAM path end 1.6 m apart. The true path was not measured, but the walls in the SLAM map are
single and sharp, which would not be the case with a wrong path.

![Path from the wheels and from SLAM](real_paths.png)

## Objects

| Observation in the first result | Change |
|---|---|
| Chairs, a bin and desks beside people were missing: every object within 0.8 m of a person was deleted | people are still never stored, but furniture next to them is kept (`--person-radius 0`) |
| Bar stools were called "table" | new detector word "stool" |
| Pillars, walls and ceilings with garlands were called "potted plant" | a plant must be lower than 2.2 m, stand on the floor or a desk, be wider than 15 cm and not be cut off at the top of the picture |
| One thing could get two labels | only the most confident label is kept for boxes that overlap strongly |

![Confirmed objects before and after](real_objects.png)

The new and removed objects were checked by eye in the camera pictures. A second, shorter recording gives the same 4 objects before and after the changes.
The rules were chosen on the same recording that is shown here, so they still need a test in another room.

**Known errors:** a television on a stand is called "potted plant" and a reindeer decoration is called "chair". Adding the word
"television" was tried and rejected: it renamed all monitors.

## People

People are never stored in the object map. Furniture they use is kept: in the last picture the person is left out, but the chair stays.
For this page every person is covered in solid red.

![People covered in red, furniture still detected](real_people_masked.jpg)

- None of the 69 stored objects (49 confirmed, 20 candidates) is a person or has a vote for "person".
- One person walked in front of the robot. At 28 positions along that route the final lidar map has no obstacle cell within 0.3 m (square window).
- People who sat still were not checked in the lidar map. They can appear there as obstacles without a label.

## Limits and next steps

- The number of confirmed objects depends on one counting rule (`min_gap`). Pictures come 1.0 s apart, and a sighting counts only when at least 1.0 s
  has passed since the last one. With 0.9 s the same recording gives 54 objects, with 1.1 s it gives 45.
- Measure 8 to 12 object positions with a tape measure and score them with `--truth` (recall, precision, position error).
- Repeat the drive 3 to 5 times and end at the start position, to test loop closure there.
- Camera distance beyond 3 m has not been checked.

## Tools

| Tool in `real_robot/` | Use |
|---|---|
| `record_semantic.sh`, `preflight.py`, `start_oak_rgbd.sh` | check the sensors, then record a drive |
| `run.sh`, `bag_semantic.py` | check a recording and make the object map |
| `mask_people.sh` | cover every person with solid red in the camera pictures |
| `rviz_video.sh`, `rviz_play.py`, `light_urdf.py`, `semantic.rviz` | show a finished recording in RViz2 and film it, separate from the robot |
| `combined_video.py`, `hide_faces.py` | older side-by-side video |
| `make_real_figures.py` | the charts on this page, partly from `docs/data/` |

Robot-specific names are set with environment variables: `ROBOT_WS` (the robot's ROS workspace), `WHEEL_ODOM` (its wheel odometry
topic, default `/wheel_odom`), `ROBOT_XACRO` (its URDF), `CAMERA_SERVICE` and `OAK_PKG` (its camera service and launch package).

Recordings and videos are not in this repository because people are in them; the pictures shown here have no people or have them covered.
