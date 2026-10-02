"""Test en boucle des caméras (par défaut /dev/video4 et /dev/video5) : connectée ou déconnectée.

Usage : python cams_test.py [index ...]   (Ctrl+C pour quitter)
"""

import os
import sys
import time

import cv2

INDICES = [int(a) for a in sys.argv[1:]] or [4, 5]


def check(idx: int) -> str:
    if not os.path.exists(f"/dev/video{idx}"):
        return "\033[31mDÉCONNECTÉE\033[0m"
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return "\033[32mCONNECTÉE\033[0m" if ok else "\033[33mPAS DE FRAME\033[0m"


try:
    while True:
        status = "  ".join(f"[video{i}] {check(i)}" for i in INDICES)
        print(f"\r{time.strftime('%H:%M:%S')}  {status}\033[K", end="", flush=True)
        time.sleep(0.2)
except KeyboardInterrupt:
    print()
