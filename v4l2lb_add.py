#!/usr/bin/env python3
"""Ajoute des périphériques v4l2loopback à chaud, sans recharger le module
(donc sans couper DroidCam). Nécessite root et un module >= 0.13.

Usage : sudo /usr/bin/python3 -I v4l2lb_add.py 20 21
(l'outil v4l2loopback-ctl d'Ubuntu, en 0.12.7, n'a pas la commande `add`)
"""
import fcntl
import struct
import sys

# struct v4l2_loopback_config (v4l2loopback.h, 0.15.x) :
# output_nr, unused, card_label[32], min_w, max_w, min_h, max_h,
# max_buffers, max_openers, debug, announce_all_caps
FMT = "=ii32sIIIIiiii"
SIZE = struct.calcsize(FMT)  # 72 octets


def _iow(magic, nr, size):
    return (1 << 30) | (size << 16) | (ord(magic) << 8) | nr


CTL_ADD = _iow("~", 1, SIZE)


def add(fd, nr):
    label = f"DroidCam copy {nr}".encode()[:31]
    # 0 = valeur par défaut du module ; announce_all_caps=0 => exclusive_caps
    buf = bytearray(struct.pack(FMT, nr, nr, label, 0, 0, 0, 0, 0, 0, 0, 0))
    return fcntl.ioctl(fd, CTL_ADD, buf, True)


def main():
    nrs = [int(a) for a in sys.argv[1:]] or [20, 21]
    with open("/dev/v4l2loopback", "rb") as f:
        for nr in nrs:
            try:
                got = add(f.fileno(), nr)
                print(f"créé : /dev/video{got}")
            except OSError as e:
                print(f"/dev/video{nr} : échec ({e})", file=sys.stderr)


if __name__ == "__main__":
    main()
