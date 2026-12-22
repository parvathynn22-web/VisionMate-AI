
import threading
import time
import cv2
from ultralytics import YOLO
from detection.scene_understanding import describe_scene
from object_memory.memory import remember_detected_objects
from utils.audio import speak, stop_speaking

_model = None
_model_lock = threading.Lock()


def load_yolo():
    global _model

    with _model_lock:
        if _model is None:
            _model = YOLO("yolo11n.pt")

        return _model


def run_scene_detection(stop_event, status_callback=None):

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        cap.release()
        speak(
            "Sorry, I could not access the webcam. "
            "Please check that another application is not using it."
        )
        return

    model = load_yolo()

    last_speech = 0.0
    last_memory = 0.0
    last_description = ""

    speak(
        "Scene understanding is starting. "
        "I am checking the camera view. "
        "Say stop whenever you want to finish."
    )

    try:
        while not stop_event.is_set():

            ok, frame = cap.read()

            if not ok:
                speak("The camera feed is unavailable.")
                break

            # Improved YOLO detection settings
            results = model(
                frame,
                verbose=False,
                conf=0.30,
                imgsz=960,
                max_det=100
            )

            # Display detected objects
            annotated_frame = results[0].plot()

            cv2.imshow(
                "VisionMate AI - Scene Understanding",
                annotated_frame
            )

            cv2.waitKey(1)

            now = time.monotonic()

            # Scene description every 4 seconds
            if now - last_speech >= 4.0:

                description = describe_scene(
                    results,
                    frame.shape[1],
                    frame.shape[0]
                )

                if (
                    description
                    and description != last_description
                    and not stop_event.is_set()
                ):

                    last_description = description

                    if status_callback:
                        status_callback(description)

                    speak(description)

                last_speech = time.monotonic()

            # Save detected objects every 10 seconds
            if now - last_memory >= 10.0:

                if not stop_event.is_set():

                    remember_detected_objects(
                        results,
                        frame.shape[1],
                        frame.shape[0]
                    )

                last_memory = time.monotonic()

    finally:
        cap.release()
        cv2.destroyAllWindows()

    if stop_event.is_set():

        stop_speaking()
        speak("Scene understanding stopped.")

    else:
        speak("Scene understanding finished.")

