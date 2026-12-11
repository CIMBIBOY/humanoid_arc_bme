"""Launch the Livox MID-360 driver (PointCloud2 + IMU) and DLIO for the G1.

Written from memory of the upstream launch files and NOT yet run: after the first image build, compare it with
  /opt/g1_ws/src/direct_lidar_inertial_odometry/launch/dlio.launch.py  (node names, remappings, parameter files)
  /opt/g1_ws/src/livox_ros_driver2/launch/msg_MID360_launch.py          (driver parameters)
Topics produced:  /livox/lidar (PointCloud2), /livox/imu, /dlio/odom_node/odom (nav_msgs/Odometry, odom frame).
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    livox_cfg = "/g1_config/MID360_config.json"
    dlio_share = get_package_share_directory("direct_lidar_inertial_odometry")
    dlio_yaml = os.path.join(dlio_share, "cfg", "dlio.yaml")
    dlio_params = os.path.join(dlio_share, "cfg", "params.yaml")
    g1_override = "/g1_config/dlio_g1.yaml"

    livox = Node(
        package="livox_ros_driver2",
        executable="livox_ros_driver2_node",
        name="livox_lidar_publisher",
        output="screen",
        parameters=[{
            "xfer_format": 0,            # 0 = sensor_msgs/PointCloud2 (x, y, z, intensity, tag, line, timestamp)
            "multi_topic": 0,
            "data_src": 0,
            "publish_freq": 10.0,
            "output_data_type": 0,
            "frame_id": "livox_frame",
            "lvx_file_path": "",
            "user_config_path": livox_cfg,
            "cmdline_input_bd_code": "livox0000000001",
        }],
    )

    odom = Node(
        package="direct_lidar_inertial_odometry",
        executable="dlio_odom_node",
        output="screen",
        parameters=[dlio_yaml, dlio_params, g1_override],
        remappings=[
            ("pointcloud", "/livox/lidar"),
            ("imu", "/livox/imu"),
            ("odom", "dlio/odom_node/odom"),
            ("pose", "dlio/odom_node/pose"),
            ("path", "dlio/odom_node/path"),
            ("kf_pose", "dlio/odom_node/keyframes"),
            ("kf_cloud", "dlio/odom_node/pointcloud/keyframe"),
            ("deskewed", "dlio/odom_node/pointcloud/deskewed"),
        ],
    )

    map_node = Node(
        package="direct_lidar_inertial_odometry",
        executable="dlio_map_node",
        output="screen",
        parameters=[dlio_yaml, dlio_params, g1_override],
        remappings=[("keyframes", "dlio/odom_node/pointcloud/keyframe")],
    )

    return LaunchDescription([livox, odom, map_node])
