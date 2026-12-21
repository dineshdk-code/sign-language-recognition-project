import tkinter as tk
from tkinter import ttk
from pathlib import Path
from collections import deque, Counter
import json

import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageTk


# =====================================================
# FILE LOCATIONS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "gesture_model.keras"
LABEL_PATH = BASE_DIR / "models" / "class_names.json"


# =====================================================
# CAMERA SETTINGS
# =====================================================

ROI_TOP = 100
ROI_BOTTOM = 300
ROI_LEFT = 150
ROI_RIGHT = 350

BACKGROUND_FRAMES = 60
ACCUMULATED_WEIGHT = 0.5
THRESHOLD = 25

CONFIDENCE_LIMIT = 0.70


# =====================================================
# WINDOW CONFIGURATION
# =====================================================

root = tk.Tk()

root.title("GESTURE / 01 - Recognition Workstation")
root.geometry("1250x760")
root.minsize(1000, 650)
root.configure(bg="#EAE7DC")


# =====================================================
# COLORS
# =====================================================

BG = "#EAE7DC"
DARK = "#202D25"
PANEL = "#F8F7F1"
CAMERA_BG = "#35443C"
ACCENT = "#B66A45"
TEXT = "#202D25"
MUTED = "#85877D"
GREEN = "#63816B"


# =====================================================
# APPLICATION VARIABLES
# =====================================================

session_active = False

camera = None
model = None
class_names = []

background = None
frame_count = 0

predictions = deque(maxlen=7)
history = []

last_recorded = None

photo_reference = None
after_id = None


# =====================================================
# HELPER FUNCTIONS
# =====================================================

def set_status(message, color=GREEN):

    status_label.config(
        text=f"● {message}",
        fg=color
    )


def add_history_item(number, gesture):

    item = tk.Label(
        history_frame,
        text=f"{number:02d} / {gesture}",
        font=("Segoe UI", 10),
        bg=PANEL,
        fg=TEXT,
        anchor="w"
    )

    item.pack(
        fill="x",
        pady=9,
        padx=20
    )


def refresh_history():

    for widget in history_frame.winfo_children():
        widget.destroy()

    for i in range(3):

        if i < len(history):
            gesture = history[i]
        else:
            gesture = "NO DATA"

        add_history_item(i + 1, gesture)


def release_camera():

    global camera

    if camera is not None:

        camera.release()
        camera = None


# =====================================================
# LOAD CLASS NAMES
# =====================================================

def load_class_names():

    with open(LABEL_PATH, "r", encoding="utf-8") as file:

        labels = json.load(file)

    if isinstance(labels, dict):

        try:
            labels = [
                labels[key]
                for key in sorted(labels, key=lambda x: int(x))
            ]
        except ValueError:
            labels = list(labels.values())

    if not isinstance(labels, list) or not labels:

        raise ValueError("Invalid class_names.json file!")

    return labels


# =====================================================
# PREPARE IMAGE FOR MODEL
# =====================================================

def prepare_model_image(thresholded):

    input_shape = model.input_shape

    if isinstance(input_shape, list):
        input_shape = input_shape[0]

    target_height = input_shape[1] or 200
    target_width = input_shape[2] or 200
    channels = input_shape[3] or 1

    resized = cv2.resize(
        thresholded,
        (target_width, target_height)
    )

    if channels == 3:

        image = cv2.cvtColor(
            resized,
            cv2.COLOR_GRAY2RGB
        )

    else:

        image = resized

        if channels != 1:
            raise ValueError("Unsupported model input channels!")

        image = np.expand_dims(image, axis=-1)

    image = image.astype("float32") / 255.0

    image = np.expand_dims(image, axis=0)

    return image


# =====================================================
# START SESSION
# =====================================================

def start_session():

    global session_active
    global camera, model, class_names
    global background, frame_count
    global last_recorded

    if session_active:
        return

    try:

        set_status("LOADING MODEL...", ACCENT)
        root.update_idletasks()

        if not MODEL_PATH.exists():

            raise FileNotFoundError(
                f"Model not found:\n{MODEL_PATH}"
            )

        if not LABEL_PATH.exists():

            raise FileNotFoundError(
                f"Class names not found:\n{LABEL_PATH}"
            )

        # Load trained model

        if model is None:

            model = tf.keras.models.load_model(
                MODEL_PATH
            )

        class_names = load_class_names()

        print("MODEL LOADED SUCCESSFULLY")
        print("GESTURES:", class_names)

        # Open webcam

        set_status("CONNECTING CAMERA...", ACCENT)
        root.update_idletasks()

        camera = cv2.VideoCapture(
            0,
            cv2.CAP_DSHOW
        )

        if not camera.isOpened():

            release_camera()

            raise RuntimeError(
                "Could not open webcam. Close other camera apps and retry."
            )

        success, test_frame = camera.read()

        if not success:

            release_camera()

            raise RuntimeError(
                "Webcam opened but could not capture a frame."
            )

        # Reset session variables

        background = None
        frame_count = 0

        predictions.clear()
        last_recorded = None

        session_active = True

        gesture_label.config(text="WAITING")
        confidence_label.config(text="0.0%")
        confidence_bar["value"] = 0

        set_status("SYSTEM READY - CAMERA CONNECTED", GREEN)

        camera_view.config(
            text="",
            image=""
        )

        update_camera()

    except Exception as error:

        session_active = False

        release_camera()

        set_status(
            f"ERROR: {error}",
            ACCENT
        )

        print("START SESSION ERROR:", error)


# =====================================================
# UPDATE CAMERA AND PREDICT GESTURES
# =====================================================

def update_camera():

    global background
    global frame_count
    global predictions
    global photo_reference
    global last_recorded
    global after_id

    if not session_active or camera is None:
        return

    success, frame = camera.read()

    if not success:

        stop_session()

        set_status("CAMERA CONNECTION LOST", ACCENT)

        return

    frame = cv2.flip(frame, 1)

    display = frame.copy()

    height, width = frame.shape[:2]

    if width < ROI_RIGHT or height < ROI_BOTTOM:

        stop_session()

        set_status("CAMERA FRAME TOO SMALL", ACCENT)

        return

    # Extract hand region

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

    message = ""

    # -------------------------------------------------
    # BACKGROUND CALIBRATION
    # -------------------------------------------------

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
            f"CALIBRATING: "
            f"{frame_count + 1}/{BACKGROUND_FRAMES}"
        )

        gesture_label.config(text="CALIBRATING")

    # -------------------------------------------------
    # HAND DETECTION AND PREDICTION
    # -------------------------------------------------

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
            contour
            for contour in contours
            if cv2.contourArea(contour) >= 500
        ]

        if valid_contours:

            hand = max(
                valid_contours,
                key=cv2.contourArea
            )

            # Prepare input for trained model

            image = prepare_model_image(
                thresholded
            )

            # Predict gesture

            probabilities = model.predict(
                image,
                verbose=0
            )[0]

            if len(probabilities) != len(class_names):

                raise ValueError(
                    "Model output and class names do not match!"
                )

            index = int(np.argmax(probabilities))

            confidence = float(
                probabilities[index]
            )

            # Confidence filtering

            if confidence >= CONFIDENCE_LIMIT:

                predictions.append(
                    class_names[index]
                )

                stable_label = Counter(
                    predictions
                ).most_common(1)[0][0]

                gesture_label.config(
                    text=stable_label.upper()
                )

                confidence_label.config(
                    text=f"{confidence * 100:.1f}%"
                )

                confidence_bar["value"] = (
                    confidence * 100
                )

                message = stable_label

                # Record new gestures

                if stable_label != last_recorded:

                    last_recorded = stable_label

                    history.insert(
                        0,
                        stable_label
                    )

                    history[:] = history[:3]

                    refresh_history()

            else:

                predictions.clear()
                last_recorded = None

                gesture_label.config(
                    text="UNCERTAIN"
                )

                confidence_label.config(
                    text=f"{confidence * 100:.1f}%"
                )

                confidence_bar["value"] = (
                    confidence * 100
                )

                message = "LOW CONFIDENCE"

            # Draw hand contour

            cv2.drawContours(
                display,
                [
                    hand + np.array([[
                        ROI_LEFT,
                        ROI_TOP
                    ]])
                ],
                -1,
                (0, 255, 0),
                2
            )

        else:

            predictions.clear()
            last_recorded = None

            gesture_label.config(
                text="WAITING"
            )

            confidence_label.config(
                text="0.0%"
            )

            confidence_bar["value"] = 0

            message = "SHOW YOUR HAND INSIDE ROI"

    # -------------------------------------------------
    # DRAW ROI
    # -------------------------------------------------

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

    # -------------------------------------------------
    # DISPLAY CAMERA INSIDE TKINTER
    # -------------------------------------------------

    rgb = cv2.cvtColor(
        display,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(rgb)

    image = image.resize(
        (640, 400),
        Image.Resampling.LANCZOS
    )

    photo_reference = ImageTk.PhotoImage(
        image
    )

    camera_view.config(
        image=photo_reference,
        text=""
    )

    camera_view.image = photo_reference

    frame_count += 1

    # Schedule next frame

    after_id = root.after(
        15,
        update_camera
    )


# =====================================================
# STOP SESSION
# =====================================================

def stop_session():

    global session_active
    global after_id

    session_active = False

    if after_id is not None:

        try:
            root.after_cancel(after_id)
        except tk.TclError:
            pass

        after_id = None

    release_camera()

    camera_view.config(
        image="",
        text="SESSION STOPPED"
    )

    camera_view.image = None

    set_status(
        "SESSION STOPPED",
        ACCENT
    )


# =====================================================
# RESET SESSION
# =====================================================

def reset_session():

    global background
    global frame_count
    global last_recorded

    stop_session()

    history.clear()

    predictions.clear()

    background = None
    frame_count = 0
    last_recorded = None

    gesture_label.config(
        text="WAITING"
    )

    confidence_label.config(
        text="0.0%"
    )

    confidence_bar["value"] = 0

    camera_view.config(
        image="",
        text="CAMERA OFFLINE"
    )

    camera_view.image = None

    refresh_history()

    set_status(
        "SYSTEM READY",
        GREEN
    )


# =====================================================
# HEADER
# =====================================================

header = tk.Frame(
    root,
    bg=BG
)

header.pack(
    fill="x",
    padx=35,
    pady=(25, 8)
)

tk.Label(
    header,
    text="GESTURE / 01",
    font=("Segoe UI", 27, "bold"),
    bg=BG,
    fg=TEXT
).pack(side="left")

status_label = tk.Label(
    header,
    text="● SYSTEM READY",
    font=("Segoe UI", 10, "bold"),
    bg=BG,
    fg=GREEN
)

status_label.pack(
    side="right",
    pady=15
)

tk.Label(
    root,
    text=(
        "C O M P U T E R   V I S I O N   "
        "W O R K S T A T I O N   /   L I V E   S E S S I O N"
    ),
    font=("Segoe UI", 9),
    bg=BG,
    fg=MUTED
).pack(
    anchor="w",
    padx=38,
    pady=(0, 20)
)


# =====================================================
# MAIN CONTENT
# =====================================================

main = tk.Frame(
    root,
    bg=BG
)

main.pack(
    fill="both",
    expand=True,
    padx=30
)

main.columnconfigure(0, weight=6)
main.columnconfigure(1, weight=4)
main.rowconfigure(0, weight=1)


# =====================================================
# LEFT CAMERA PANEL
# =====================================================

camera_panel = tk.Frame(
    main,
    bg=DARK,
    padx=17,
    pady=17
)

camera_panel.grid(
    row=0,
    column=0,
    sticky="nsew",
    padx=(5, 12)
)

tk.Label(
    camera_panel,
    text="01 / LIVE CAPTURE",
    font=("Segoe UI", 10, "bold"),
    bg=DARK,
    fg="#F5F2E9"
).pack(
    anchor="w",
    pady=(0, 12)
)

camera_screen = tk.Frame(
    camera_panel,
    bg=CAMERA_BG,
    highlightbackground="#77847B",
    highlightthickness=1
)

camera_screen.pack(
    fill="both",
    expand=True
)

camera_view = tk.Label(
    camera_screen,
    text="CAMERA OFFLINE",
    font=("Segoe UI", 17, "bold"),
    bg=CAMERA_BG,
    fg="#EAE7DC"
)

camera_view.pack(
    fill="both",
    expand=True
)

camera_footer = tk.Label(
    camera_screen,
    text="CAM 01 / AWAITING CONNECTION",
    font=("Segoe UI", 8),
    bg=CAMERA_BG,
    fg="#B8C1B8"
)

camera_footer.place(
    relx=0.02,
    rely=0.97,
    anchor="sw"
)


# =====================================================
# RIGHT PANEL
# =====================================================

right_panel = tk.Frame(
    main,
    bg=BG
)

right_panel.grid(
    row=0,
    column=1,
    sticky="nsew",
    padx=(5, 5)
)

right_panel.rowconfigure(0, weight=1)
right_panel.rowconfigure(1, weight=1)
right_panel.columnconfigure(0, weight=1)


# =====================================================
# RECOGNITION PANEL
# =====================================================

recognition_panel = tk.Frame(
    right_panel,
    bg=PANEL,
    padx=22,
    pady=18
)

recognition_panel.grid(
    row=0,
    column=0,
    sticky="nsew",
    pady=(0, 10)
)

tk.Label(
    recognition_panel,
    text="02 / RECOGNISED GESTURE",
    font=("Segoe UI", 10, "bold"),
    bg=PANEL,
    fg=MUTED
).pack(anchor="w")

gesture_label = tk.Label(
    recognition_panel,
    text="WAITING",
    font=("Segoe UI", 32, "bold"),
    bg=PANEL,
    fg=TEXT
)

gesture_label.pack(
    anchor="w",
    pady=(18, 10)
)

tk.Label(
    recognition_panel,
    text="CONFIDENCE LEVEL",
    font=("Segoe UI", 9, "bold"),
    bg=PANEL,
    fg=MUTED
).pack(anchor="w")

confidence_label = tk.Label(
    recognition_panel,
    text="0.0%",
    font=("Segoe UI", 22, "bold"),
    bg=PANEL,
    fg=ACCENT
)

confidence_label.pack(
    anchor="w",
    pady=5
)

style = ttk.Style()

style.theme_use("clam")

style.configure(
    "Custom.Horizontal.TProgressbar",
    troughcolor="#DCDACF",
    background=ACCENT,
    bordercolor="#DCDACF",
    thickness=15
)

confidence_bar = ttk.Progressbar(
    recognition_panel,
    style="Custom.Horizontal.TProgressbar",
    maximum=100,
    value=0
)

confidence_bar.pack(
    fill="x",
    pady=5
)


# =====================================================
# SESSION HISTORY
# =====================================================

history_panel = tk.Frame(
    right_panel,
    bg=PANEL,
    padx=0,
    pady=15
)

history_panel.grid(
    row=1,
    column=0,
    sticky="nsew",
    pady=(10, 0)
)

tk.Label(
    history_panel,
    text="03 / SESSION HISTORY",
    font=("Segoe UI", 10, "bold"),
    bg=PANEL,
    fg=MUTED
).pack(
    anchor="w",
    padx=20
)

history_frame = tk.Frame(
    history_panel,
    bg=PANEL
)

history_frame.pack(
    fill="both",
    expand=True
)

refresh_history()


# =====================================================
# BUTTONS
# =====================================================

button_frame = tk.Frame(
    root,
    bg=BG
)

button_frame.pack(
    fill="x",
    padx=35,
    pady=20
)


def create_button(parent, text, color, command):

    return tk.Button(
        parent,
        text=text,
        font=("Segoe UI", 9, "bold"),
        bg=color,
        fg="white",
        activebackground=color,
        activeforeground="white",
        relief="flat",
        cursor="hand2",
        padx=20,
        pady=12,
        command=command
    )


create_button(
    button_frame,
    "START SESSION",
    ACCENT,
    start_session
).pack(
    side="left",
    padx=(0, 12)
)

create_button(
    button_frame,
    "STOP SESSION",
    "#B9B7AF",
    stop_session
).pack(
    side="left"
)

create_button(
    button_frame,
    "RESET",
    DARK,
    reset_session
).pack(
    side="right"
)


# =====================================================
# FOOTER
# =====================================================

footer = tk.Frame(
    root,
    bg=BG
)

footer.pack(
    fill="x",
    padx=38,
    pady=(0, 18)
)

tk.Label(
    footer,
    text="GESTURE RECOGNITION SYSTEM",
    font=("Segoe UI", 8),
    bg=BG,
    fg=MUTED
).pack(side="left")

tk.Label(
    footer,
    text="BUILD 02.0",
    font=("Segoe UI", 8),
    bg=BG,
    fg=MUTED
).pack(
    side="left",
    padx=55
)


# =====================================================
# APPLICATION CLOSE
# =====================================================

def close_application():

    stop_session()
    root.destroy()


root.protocol(
    "WM_DELETE_WINDOW",
    close_application
)


# =====================================================
# RUN APPLICATION
# =====================================================

root.mainloop()