#!/usr/bin/env python3
"""Add v4l2loopback devices on the fly, without reloading the module
(so without cutting DroidCam). Needs root and a module >= 0.13.

Usage: sudo /usr/bin/python3 -I scripts/v4l2lb_add.py 20 21
(Ubuntu's v4l2loopback-ctl tool, version 0.12.7, has no `add` command)
"""
import fcntl
import struct
import sys

# struct v4l2_loopback_config (v4l2loopback.h, 0.15.x):
# output_nr, unused, card_label[32], min_w, max_w, min_h, max_h,
# max_buffers, max_openers, debug, announce_all_caps
FMT = "=ii32sIIIIiiii"
SIZE = struct.calcsize(FMT)  # 72 bytes


def _iow(magic, nr, size):
    return (1 << 30) | (size << 16) | (ord(magic) << 8) | nr


CTL_ADD = _iow("~", 1, SIZE)


def add(fd, nr):
    label = f"DroidCam copy {nr}".encode()[:31]
    # 0 = module default; announce_all_caps=0 => exclusive_caps
    buf = bytearray(struct.pack(FMT, nr, nr, label, 0, 0, 0, 0, 0, 0, 0, 0))
    return fcntl.ioctl(fd, CTL_ADD, buf, True)


def main():
    nrs = [int(a) for a in sys.argv[1:]] or [20, 21]
    with open("/dev/v4l2loopback", "rb") as f:
        for nr in nrs:
            try:
                got = add(f.fileno(), nr)
                print(f"created: /dev/video{got}")
            except OSError as e:
                print(f"/dev/video{nr}: failed ({e})", file=sys.stderr)


if __name__ == "__main__":
    main()
