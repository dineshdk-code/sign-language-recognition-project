
from pathlib import Path
from collections import deque, Counter
import json
import cv2
import numpy as np
import tensorflow as tf

# -----------------------------
# FILE LOCATIONS
# -----------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "gesture_model.keras"
LABEL_PATH = BASE_DIR / "models" / "class_names.json"

# -----------------------------
# SETTINGS
# -----------------------------

ROI_TOP, ROI_BOTTOM = 100, 300
ROI_LEFT, ROI_RIGHT = 150, 350

BACKGROUND_FRAMES = 60
ACCUMULATED_WEIGHT = 0.5
THRESHOLD = 25
CONFIDENCE_LIMIT = 0.70

# -----------------------------
# LOAD MODEL
# -----------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError("Trained model not found!")

model = tf.keras.models.load_model(MODEL_PATH)

with open(LABEL_PATH, "r") as f:
    class_names = json.load(f)

print("Model loaded successfully!")
print("Gestures:", class_names)

# -----------------------------
# START WEBCAM
# -----------------------------

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    print("ERROR: Webcam could not open!")
    exit()

print("Webcam connected successfully!")

success, test_frame = camera.read()

if not success:
    print("ERROR: Webcam is not providing frames!")
    camera.release()
    exit()

print("Camera is working! Frame size:", test_frame.shape)

if not camera.isOpened():
    raise RuntimeError("Could not open webcam!")

background = None
frame_count = 0
predictions = deque(maxlen=7)

try:
    while True:

        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)
        display = frame.copy()

        height, width = frame.shape[:2]

        if width < ROI_RIGHT or height < ROI_BOTTOM:
            raise RuntimeError("Camera frame too small for ROI")

        roi = frame[
            ROI_TOP:ROI_BOTTOM,
            ROI_LEFT:ROI_RIGHT
        ]

        gray = cv2.cvtColor(
            roi,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.GaussianBlur(
            gray,
            (9, 9),
            0
        )

        # Background calibration
        if frame_count < BACKGROUND_FRAMES:

            if background is None:
                background = gray.astype("float32")
            else:
                cv2.accumulateWeighted(
                    gray,
                    background,
                    ACCUMULATED_WEIGHT
                )

            message = (
                f"Calibrating: "
                f"{frame_count + 1}/{BACKGROUND_FRAMES}"
            )

        else:

            difference = cv2.absdiff(
                background.astype("uint8"),
                gray
            )

            _, thresholded = cv2.threshold(
                difference,
                THRESHOLD,
                255,
                cv2.THRESH_BINARY
            )

            contours, _ = cv2.findContours(
                thresholded.copy(),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            valid_contours = [
                c for c in contours
                if cv2.contourArea(c) >= 500
            ]

            if valid_contours:

                hand = max(
                    valid_contours,
                    key=cv2.contourArea
                )

                # Prepare image exactly like training
                image = thresholded.astype(
                    np.float32
                ) / 255.0

                image = np.expand_dims(
                    image,
                    axis=(0, -1)
                )

                probabilities = model.predict(
                    image,
                    verbose=0
                )[0]

                index = int(np.argmax(probabilities))
                confidence = float(probabilities[index])

                if confidence >= CONFIDENCE_LIMIT:
                    predictions.append(class_names[index])
                else:
                    predictions.clear()

                if predictions:
                    stable_label = Counter(
                        predictions
                    ).most_common(1)[0][0]

                    message = (
                        f"Prediction: {stable_label} "
                        f"({confidence * 100:.1f}%)"
                    )
                else:
                    message = "Uncertain - show hand clearly"

                cv2.drawContours(
                    display,
                    [hand + (ROI_LEFT, ROI_TOP)],
                    -1,
                    (0, 255, 0),
                    2
                )

                cv2.imshow(
                    "Segmented Hand",
                    thresholded
                )

            else:
                predictions.clear()
                message = "Show your hand inside ROI"

        # Draw ROI
        cv2.rectangle(
            display,
            (ROI_LEFT, ROI_TOP),
            (ROI_RIGHT, ROI_BOTTOM),
            (255, 128, 0),
            2
        )

        cv2.putText(
            display,
            message,
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2
        )

        cv2.putText(
            display,
            "Press ESC to exit",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Real-Time Sign Language Recognition",
            display
        )

        frame_count += 1

        if cv2.waitKey(1) & 0xFF == 27:
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
