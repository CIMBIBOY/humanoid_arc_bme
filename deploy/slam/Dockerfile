# g1_slam: ROS 2 Humble + Livox-SDK2 + livox_ros_driver2 + DLIO, derived from the robot's existing ROS image.
#
# Adds a NEW image only; unitree_vision / unitree_manipulation / unitree_converse are not modified.
# Build:  ./build_image.sh        (long on the Orin NX: PCL + nano_gicp; run it when nothing else needs the CPU)
#
# First build (2026-11-13): DLIO (feature/ros2) compiled; the driver needed -DDISTRO_ROS=humble (fixed below). The commits that were actually built are written to /opt/g1_ws/BUILD_INFO.
ARG BASE=unitree_vision:latest
FROM ${BASE}

SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git curl ca-certificates \
        libpcl-dev libeigen3-dev libomp-dev libboost-system-dev libboost-thread-dev libboost-filesystem-dev \
        ros-humble-pcl-ros ros-humble-pcl-conversions ros-humble-tf2-eigen ros-humble-tf2-ros \
        ros-humble-nav-msgs ros-humble-sensor-msgs ros-humble-visualization-msgs \
        python3-colcon-common-extensions python3-pip \
    && rm -rf /var/lib/apt/lists/*

# --- Livox SDK2 (C++ library the ROS driver links against)
RUN git clone --depth 1 https://github.com/Livox-SDK/Livox-SDK2.git /opt/src/Livox-SDK2 \
    && cmake -S /opt/src/Livox-SDK2 -B /opt/src/Livox-SDK2/build -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/src/Livox-SDK2/build -j3 \
    && cmake --install /opt/src/Livox-SDK2/build && ldconfig

# --- workspace: livox_ros_driver2 + DLIO (ROS 2 branch)
RUN mkdir -p /opt/g1_ws/src \
    && git clone --depth 1 https://github.com/Livox-SDK/livox_ros_driver2.git /opt/g1_ws/src/livox_ros_driver2 \
    && git clone --depth 1 -b feature/ros2 https://github.com/vectr-ucla/direct_lidar_inertial_odometry.git /opt/g1_ws/src/direct_lidar_inertial_odometry

# livox_ros_driver2 ships ROS 1 and ROS 2 manifests; select the ROS 2 ones (this is what its build.sh does)
RUN cd /opt/g1_ws/src/livox_ros_driver2 \
    && cp -f package_ROS2.xml package.xml && rm -rf launch && cp -rf launch_ROS2 launch

# 16 GB RAM: PCL/nano_gicp compile units are large, so build one package at a time with 3 jobs.
# Two RUN steps so a failure in the second does not throw away the (long) DLIO compile.
RUN source /opt/ros/humble/setup.bash && cd /opt/g1_ws \
    && MAKEFLAGS=-j3 colcon build --executor sequential --parallel-workers 1 --packages-select direct_lidar_inertial_odometry \
        --cmake-args -DCMAKE_BUILD_TYPE=Release

# livox_ros_driver2's CMake selects its ROS 2 branch with -DDISTRO_ROS=humble (the older -DHUMBLE_ROS flag is ignored: its
# interface-include variable is then NOTFOUND and the configure step fails; found on the first build, 2026-11-13).
RUN source /opt/ros/humble/setup.bash && cd /opt/g1_ws \
    && MAKEFLAGS=-j3 colcon build --executor sequential --parallel-workers 1 --packages-select livox_ros_driver2 \
        --cmake-args -DCMAKE_BUILD_TYPE=Release -DROS_EDITION=ROS2 -DDISTRO_ROS=humble \
    && { for d in /opt/src/Livox-SDK2 /opt/g1_ws/src/*; do echo "$d $(git -C $d rev-parse HEAD)"; done > /opt/g1_ws/BUILD_INFO; }

COPY g1_entrypoint.sh /g1_entrypoint.sh
RUN chmod +x /g1_entrypoint.sh
ENTRYPOINT ["/g1_entrypoint.sh"]
CMD ["bash"]
