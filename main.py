import cv2

from vision.camera import OpenCVCamera
from vision.detector import Detector


def main() -> None:
    camera = OpenCVCamera(camera_index=1)
    detector = Detector(
        model_path="yolo26n.pt",
        conf_threshold=0.5,
    )
    try:
        while True:
            frame = camera.read()
            scene = detector.detect(frame)
            print(scene.to_dict())
            cv2.imshow("iPhone Camera", frame)
            if cv2.waitKey(1) == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
