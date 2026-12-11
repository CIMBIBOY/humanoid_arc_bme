"""Spin the rclpy nodes the sensor sources create.

`ros_subscribe` (sensors/livox.py) creates an rclpy node when none is injected and says "the caller must spin that node".
Nothing in the autonomy path did, so a real LivoxSource / DlioSource would never have received a message. This helper owns
that: one executor thread for all source nodes. rclpy is imported lazily (only on the robot, inside the ROS container).
"""

from __future__ import annotations

import threading
from typing import Any


class RosSpinner:
    def __init__(self, sources: list[Any]):
        nodes = [getattr(s, "_node", None) for s in sources if s is not None]
        self.nodes = [n for n in nodes if n is not None]
        self._exec = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.nodes or self._thread is not None:
            return
        from rclpy.executors import MultiThreadedExecutor    # lazy: ROS only on the robot

        self._exec = MultiThreadedExecutor(num_threads=2)
        for n in self.nodes:
            self._exec.add_node(n)
        self._thread = threading.Thread(target=self._exec.spin, name="ros-spin", daemon=True)
        self._thread.start()

    def close(self) -> None:
        if self._exec is not None:
            self._exec.shutdown()
