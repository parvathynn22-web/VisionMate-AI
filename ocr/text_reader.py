import re
from pathlib import Path
import cv2
from rapidocr_onnxruntime import RapidOCR
from utils.audio import speak

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)
_ocr_engine = None


def _get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        _ocr_engine = RapidOCR()
    return _ocr_engine


def extract_text(image, confidence_threshold=0.45):
    result, _ = _get_ocr_engine()(image)
    if not result:
        return ""
    lines, annotated = [], image.copy()
    for item in result:
        box, text, confidence = item
        if float(confidence) < confidence_threshold:
            continue
        cleaned = re.sub(r"\s+", " ", str(text)).strip()
        if cleaned:
            lines.append(cleaned)
        pts = [(int(p[0]), int(p[1])) for p in box]
        for i in range(4):
            cv2.line(annotated, pts[i], pts[(i + 1) % 4], (0, 255, 0), 2)
    cv2.imwrite(str(ASSETS / "processed_ocr.png"), annotated)
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def read_text_from_camera(stop_event, capture_event):
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        speak("Sorry, I could not access the camera.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    captured = None
    speak("Smart Reader is ready. Point the camera at the text. When ready, say capture text. Say stop to cancel.")
    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                speak("The camera feed is unavailable.")
                return
            cv2.imshow("VisionMate AI - Smart Reader", frame)
            cv2.waitKey(1)
            if capture_event.is_set():
                captured = frame.copy()
                capture_event.clear()
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    if stop_event.is_set():
        speak("Text reading stopped.")
        return
    if captured is None:
        return
    speak("Image captured. I am extracting the text.")
    try:
        text = extract_text(captured)
    except Exception as exc:
        print("RapidOCR error:", exc)
        speak("Sorry, text extraction failed.")
        return
    if stop_event.is_set():
        return
    if not text:
        speak("I could not find readable text. Please try again with better lighting.")
        return
    print("Extracted text:", text)
    speak("I found the following text.")
    if not stop_event.is_set():
        speak(text)
    if not stop_event.is_set():
        speak("Text reading is complete.")
