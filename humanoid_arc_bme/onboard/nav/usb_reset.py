"""A USB-level reset of the depth camera (RealSense D435i, 8086:0b3a) for a camera that no longer answers (2026-12-15).

`hardware_reset()` of librealsense needs a working control channel: a camera wedged by an unclean stop ("set_xu ... Connection timed out" /
"Protocol error") ignores it and the operator had to replug the cable. USBDEVFS_RESET re-enumerates the device from the host side, like a
replug. It needs write access to /dev/bus/usb/BBB/DDD: root, which is what the runtime container is (go.sh passes /dev/bus/usb with the
cgroup rule for char 189). Only the matching vendor/product is ever touched, never another device.
"""

from __future__ import annotations

import fcntl
import glob
import os
import time

USBDEVFS_RESET = (ord("U") << 8) | 20            # _IO('U', 20)
REALSENSE_VID, D435_PIDS = 0x8086, (0x0B3A, 0x0B07, 0x0B5C)


def find_devices(root: str = "/dev/bus/usb", vid: int = REALSENSE_VID, pids=D435_PIDS) -> list[str]:
    """Device nodes under `root` whose descriptor says vendor `vid` and one of `pids`."""
    out = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*"))):
        try:
            with open(path, "rb") as fh:
                d = fh.read(18)
        except OSError:
            continue
        if len(d) >= 12 and int.from_bytes(d[8:10], "little") == vid and int.from_bytes(d[10:12], "little") in pids:
            out.append(path)
    return out


def usb_reset(root: str = "/dev/bus/usb", ioctl=fcntl.ioctl, settle_s: float = 4.0) -> list[str]:
    """Reset every matching camera; returns the nodes reset ([] = none found or no permission). Never raises."""
    done = []
    for path in find_devices(root):
        try:
            fd = os.open(path, os.O_WRONLY)
            try:
                ioctl(fd, USBDEVFS_RESET, 0)
            finally:
                os.close(fd)
            done.append(path)
        except OSError as e:
            print(f"usb reset of {path} failed: {e}", flush=True)
    if done:
        print(f"depth camera: USB reset of {', '.join(done)}", flush=True)
        time.sleep(settle_s)
    return done
