# xlerobot-tools

Diagnostic scripts for an XLeRobot (2-wheel base, two SO-101 arms) running LeRobot and ROS 2 Jazzy: servo checks, lidar / odometry / localization diagnostics, Nav2 docking with an AprilTag, SLAM replay, LeRobot dataset checks

Each script is standalone: `python3 <script> --help` prints its purpose and usage

| Folder | Needs |
| --- | --- |
| `servo/`, `dataset/` | LeRobot 0.7 with XLeRobot plugins (`lerobot_robot_xlerobot_2wheels`) |
| `nav/`, `docking/`, `slam_replay/` | ROS 2 Jazzy, sourced; `docking/`: opennav_docking, apriltag_ros, scipy |
| `camera/` | `zed_check.cpp`: ZED SDK (build line in the file); USB-camera scripts: OpenCV 4.7+ (`focus_camera.py` also Tk, Pillow) |
| `jetson/` | pyserial, on the workstation the Jetson's debug USB is plugged into |

## servo/ (LeRobot, Feetech STS3215)

Ports come from `ROBOT_PORT1`, `ROBOT_PORT2` (follower buses) and `LEADER_LEFT`, `LEADER_RIGHT`; defaults `/dev/ttyACM0`-`3` (see `_ports.py`)

With udev names, export them once in `~/.bashrc`

| Script | What it does | Moves? |
| --- | --- | --- |
| `scan_ids.py` | Servo IDs answering on every follower and leader bus | no |
| `torque_state.py` | Which follower arm servos have torque | no |
| `leader_volts.py` | Supply voltage seen by each leader servo | no |
| `leader_readout.py` | One leader arm's joints as teleop reads them, with each joint's range | no |
| `gripper_range.py` | Both follower grippers' closed and open readings, moved by hand with torque off | no |
| `swap_ids.py` | Swap two servo IDs on a bus (two servos assembled in each other's places) | writes IDs |
| `drive_test.py` | Drive 1 m straight or N turns through `cmd_vel` and compare with wheel encoders | **drives** |
| `check_voltage.py` | Servo supply voltage on follower and leader boards, before teleop or recording | no |
| `power_check.py` | Live current draw and bus voltage per servo board, arms holding their pose | holds pose |
| `read_joints.py` | Arm joint angles live, torque off; captures twin's joint offsets | no |
| `calibrate_head.py` | Calibrate only the head's pan / tilt servos (IDs 7 and 8, bus 1), keeping arms' calibration | by hand |
| `set_head.py` | Point the head (pan / tilt) and leave it holding there | **moves head** |

## nav/ (ROS 2)

| Script | What it does |
| --- | --- |
| `scan_check.py` | Lidar rate, valid points, blank sectors, and closest returns per sector |
| `mask_check.py` | Returns robot-body scan filter removes, in robot coordinates |
| `loc_monitor.py` | Localization quality while driving: share of scan points on map walls, AMCL pose and spread |
| `turn_monitor.py` | Total turn from wheel odometry, EKF and gyro while you turn robot a known amount |
| `turn720.py` | Wheelbase calibration, **moves base**: backs out of dock, turns 720° left, and then right on wheel odometry, measures real angle by matching lidar scans. Prints effective wheel separation (`--dry`: no motion) |
| `tf_gaps.py` | Rate, gaps, and arrival lag of one TF transform |
| `cmd_log.py` | Velocity commands, one line per change of direction |
| `drive_log.py` | A drive at 10 Hz to CSV: map pose, speed after controller, twist_mux and collision monitor, odometry, monitor's action and zone; on Ctrl-C prints where the robot was slowed and by which zone |
| `joy_log.py` | Gamepad button and axis numbers, for teleop config |
| `bg_launch.py` | Start launch in the background so `kill -INT` still stops it cleanly |
| `cam_bridge.sh` | Foxglove bridge serving only the runner's three cameras and skill status, for screen sharing without nav stack UI |
| `loop_check.py` | From a bag: odometry drift over a closed loop |
| `odom_map.py` | From a bag: map from odometry alone (checks odometry and lidar mount) |
| `yaw_sweep.py` | From a bag: lidar mounting yaw that makes that map sharpest |
| `rot_analyze.py` | From a bag of in-place turns: scan handedness, scan timing offset, returns that turn with robot |

## docking/ (opennav_docking + AprilTag)

Dock scripts read external_detection_* offsets, frames, and dock poses from your docking_server YAML(s) (`--config`; several are merged in order, like ROS: the platform's `docking.yaml`, then a robot profile's overrides)

| Script | What it does |
| --- | --- |
| `docking_rotation.py` | Measured tag -> robot rotation (roll, pitch, yaw) to `external_detection_rotation_*` values the server expects (uses tf2's setEuler(pitch, roll, yaw), not standard RPY) |
| `tag_view.py` | Browser view of camera with tag detection, distance and angles, for placing tag |
| `tag_rel.py` | Tag position and facing angle relative to camera (TF) |
| `det_frac.py` | Tag detection rate and decision margin, dock poses reaching server |
| `dock_stats.py` | Robot standing still: noise and offset of dock pose computed from detections |
| `dock_err.py` | After docking: position and heading error vs tag-derived dock |

## slam_replay/

Rebuild a map from a recorded run with different settings, in an isolated ROS domain, without robot:
- `run_variant.sh` (slam_toolbox parameter files)
- `run_carto.sh` (Cartographer, start from `cartographer_2d.lua`)
- `tf_relay.py` replays bag's TF without its old map -> odom (can override lidar mount yaw)
- `map_view.py` shows map building live in a browser. Settings are environment variables listed at top of each script

## dataset/ (LeRobot)

| Script | What it does |
| --- | --- |
| `feat_check.py` | Will real-robot recordings merge with an existing dataset (e.g. simulated demos)? No hardware opened |
| `dataset_test.py` | Can this machine write datasets fast enough? Synthetic episodes, encode, read back |
| `camrec_test.py` | Can this machine record the cameras? 5 s from each into a throwaway dataset |
| `bench_policy.py` | How fast does a trained policy run here? Per-step and per-chunk inference time |

## jetson/

`jetson_console.py`: log a Jetson's serial debug console (or all of its ports) through reboots, for boot and flash problems that leave the screen blank

## camera/

- `zed_check.cpp`: list ZED cameras, open each one, save its left image and depth view, print depth statistics
- `calibrate_camera.py`: lens calibration (intrinsics, distortion) of the USB cameras with a printed ChArUco board;
  writes a ROS camera_info YAML (xlerobot-sim's twin cameras read these)
- `focus_camera.py`: live focus helper for the USB cameras' screw-in lenses
- `stream_check.py`: stream several USB cameras together; frames, rate, read failures, longest gap and kernel USB disconnects during the run (finds cameras that drop only when the others stream: hub power)
