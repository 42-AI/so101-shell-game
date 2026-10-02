import cv2, rerun as rr

rr.init("cameras", spawn=True)

caps = {4: cv2.VideoCapture(4), 6: cv2.VideoCapture(6)}
for i, c in caps.items():
    if not c.isOpened():
        raise SystemExit(f"Impossible d'ouvrir la caméra {i}")

while True:
    for i, c in caps.items():
        ok, frame = c.read()
        if ok:
            rr.log(f"camera_{i}", rr.Image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
