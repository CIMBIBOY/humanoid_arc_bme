"""USB reset of the depth camera: only the matching device is touched, the ioctl is the replug-like USBDEVFS_RESET, nothing raises."""
import os

from humanoid_arc_bme.onboard.nav import usb_reset as U


def node(root, bus, dev, vid, pid):
    d = root / bus
    d.mkdir(exist_ok=True)
    desc = bytearray(18)
    desc[8:10], desc[10:12] = vid.to_bytes(2, "little"), pid.to_bytes(2, "little")
    (d / dev).write_bytes(bytes(desc))
    return str(d / dev)


def test_only_the_realsense_is_found(tmp_path):
    cam = node(tmp_path, "002", "004", 0x8086, 0x0B3A)
    node(tmp_path, "002", "002", 0x1D6B, 0x0003)             # a hub
    node(tmp_path, "001", "003", 0x8086, 0x1234)             # another Intel device
    assert U.find_devices(str(tmp_path)) == [cam]


def test_reset_sends_usbdevfs_reset_to_that_node_only(tmp_path):
    cam = node(tmp_path, "002", "004", 0x8086, 0x0B3A)
    node(tmp_path, "002", "002", 0x1D6B, 0x0003)
    calls = []
    assert U.usb_reset(str(tmp_path), ioctl=lambda fd, req, arg: calls.append((os.readlink(f"/proc/self/fd/{fd}"), req)), settle_s=0) == [cam]
    assert calls == [(cam, 0x5514)]


def test_no_camera_or_no_permission_is_not_an_error(tmp_path):
    assert U.usb_reset(str(tmp_path), settle_s=0) == []
    cam = node(tmp_path, "002", "004", 0x8086, 0x0B3A)

    def deny(fd, req, arg):
        raise PermissionError(13, "denied")
    assert U.usb_reset(str(tmp_path), ioctl=deny, settle_s=0) == []
    assert os.path.exists(cam)


def test_device_nodes_follow_the_kernel(tmp_path):
    sysr, dev = tmp_path / "sys", tmp_path / "dev"
    (dev).mkdir()
    for n, (ma, mi) in {"video6": (81, 6), "video7": (81, 7)}.items():
        d = sysr / "video4linux" / n
        d.mkdir(parents=True)
        (d / "dev").write_text(f"{ma}:{mi}\n")
    made = []
    U.sync_device_nodes(str(sysr), str(dev), mknod=lambda p, mode, rdev: made.append((os.path.basename(p), os.major(rdev), os.minor(rdev))))
    assert made == [("video6", 81, 6), ("video7", 81, 7)]
    assert U.sync_device_nodes(str(tmp_path / "none"), str(dev), mknod=lambda *a: made.append("x")) == []
