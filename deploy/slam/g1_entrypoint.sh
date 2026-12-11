#!/bin/bash
# Source ROS 2 Humble and the g1 workspace (livox_ros_driver2, DLIO), then run the command.
source /opt/ros/humble/setup.bash
source /opt/g1_ws/install/setup.bash
exec "$@"
