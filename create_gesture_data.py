
from pathlib import Path
import cv2

# Change this value before collecting each sign
GESTURE_LABEL = "Hello"

# Data collection settings
IMAGES_TO_CAPTURE = 300
BACKGROUND_FRAMES = 60

ROI_TOP, ROI_BOTTOM = 100, 300
ROI_LEFT, ROI_RIGHT = 150, 350

ACCUMULATED_WEIGHT = 0.5
THRESHOLD = 25

# Dataset storage location
DATA_DIR = (
    Path(__file__).resolve().parent
    / "gesture_data"
    / GESTURE_LABEL
)


def update_background(gray_frame, background):
    """Update the running background image."""

    if background is None:
        return gray_frame.astype("float")

    cv2.accumulateWeighted(
        gray_frame,
        background,
        ACCUMULATED_WEIGHT
    )

    return background


def segment_hand(gray_frame, background):
    """Detect and segment the hand."""

    if background is None:
        return None

    difference = cv2.absdiff(
        background.astype("uint8"),
        gray_frame
    )

    _, thresholded = cv2.threshold(
        difference,
        THRESHOLD,
        255,
        cv2.THRESH_BINARY
    )

    # OpenCV 4 and 5 compatible
    contours, hierarchy = cv2.findContours(
        thresholded.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        return None

    largest_contour = max(
        contours,
        key=cv2.contourArea
    )

    if cv2.contourArea(largest_contour) < 500:
        return None

    return thresholded, largest_contour


def main():

    # Create dataset directory
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Start webcam
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not open camera.")
        return

    background = None
    frame_count = 0
    saved_count = 0

    print("\nSIGN LANGUAGE DATA COLLECTION")
    print("--------------------------------")
    print(f"Gesture: {GESTURE_LABEL}")
    print(f"Images required: {IMAGES_TO_CAPTURE}")
    print(f"Save location: {DATA_DIR}")
    print("--------------------------------")

    print("Keep the background still during calibration.")
    print("Show your hand inside the rectangle.")
    print("Press ESC to stop collection.")

    try:

        while saved_count < IMAGES_TO_CAPTURE:

            success, frame = camera.read()

            if not success:
                print("ERROR: Could not read camera frame.")
                break

            # Flip camera image
            frame = cv2.flip(frame, 1)

            display = frame.copy()

            height, width = frame.shape[:2]

            if width < ROI_RIGHT or height < ROI_BOTTOM:
                print("ERROR: Camera frame is too small.")
                break

            # Extract Region of Interest
            roi = frame[
                ROI_TOP:ROI_BOTTOM,
                ROI_LEFT:ROI_RIGHT
            ]

            # Convert to grayscale
            gray = cv2.cvtColor(
                roi,
                cv2.COLOR_BGR2GRAY
            )

            # Apply Gaussian blur
            gray = cv2.GaussianBlur(
                gray,
                (9, 9),
                0
            )

            # Background calibration
            if frame_count < BACKGROUND_FRAMES:

                background = update_background(
                    gray,
                    background
                )

                message = (
                    f"Calibrating background: "
                    f"{frame_count + 1}/{BACKGROUND_FRAMES}"
                )

            else:

                # Detect hand
                result = segment_hand(
                    gray,
                    background
                )

                message = (
                    f"Gesture: {GESTURE_LABEL} | "
                    f"Images: {saved_count}/{IMAGES_TO_CAPTURE}"
                )

                if result is not None:

                    thresholded, hand_contour = result

                    # Draw hand contour
                    cv2.drawContours(
                        display,
                        [
                            hand_contour + (ROI_LEFT, ROI_TOP)
                        ],
                        -1,
                        (255, 0, 0),
                        2
                    )

                    # Save gesture image
                    image_path = (
                        DATA_DIR / f"{saved_count:04d}.jpg"
                    )

                    if cv2.imwrite(
                        str(image_path),
                        thresholded
                    ):
                        saved_count += 1

                    # Display segmented hand
                    cv2.imshow(
                        "Thresholded Hand",
                        thresholded
                    )

                else:
                    message += " | No hand detected"

            # Draw ROI rectangle
            cv2.rectangle(
                display,
                (ROI_LEFT, ROI_TOP),
                (ROI_RIGHT, ROI_BOTTOM),
                (255, 128, 0),
                2
            )

            # Display status
            cv2.putText(
                display,
                message,
                (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

            cv2.putText(
                display,
                "Press ESC to stop",
                (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

            cv2.imshow(
                "Sign Language Recognition - Data Collection",
                display
            )

            frame_count += 1

            # Exit when ESC is pressed
            if cv2.waitKey(1) & 0xFF == 27:
                print("Collection stopped by user.")
                break

    finally:

        # Release camera and close windows
        camera.release()
        cv2.destroyAllWindows()

    print("\nDATA COLLECTION FINISHED")
    print("--------------------------------")
    print(f"Gesture: {GESTURE_LABEL}")
    print(f"Images saved: {saved_count}")
    print(f"Dataset location: {DATA_DIR}")
    print("--------------------------------")


if __name__ == "__main__":
    main()
