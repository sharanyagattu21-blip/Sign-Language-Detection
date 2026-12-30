import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="models/hand_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
)

camera = cv2.VideoCapture(0)
if not camera.isOpened():
    raise SystemExit("Could not open the camera. Check macOS camera permission.")

start = time.monotonic()

with vision.HandLandmarker.create_from_options(options) as landmarker:
    while True:
        ok, frame = camera.read()
        if not ok:
            print("Could not read from the camera.")
            break

        frame = cv2.flip(frame, 1)  # mirror view
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.monotonic() - start) * 1000)
        result = landmarker.detect_for_video(image, timestamp_ms)

        height, width = frame.shape[:2]
        for hand in result.hand_landmarks:
            for point in hand:
                centre = (int(point.x * width), int(point.y * height))
                cv2.circle(frame, centre, 5, (0, 255, 0), -1)

        cv2.putText(frame, f"Hands: {len(result.hand_landmarks)}  (q to quit)",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Hand test", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
