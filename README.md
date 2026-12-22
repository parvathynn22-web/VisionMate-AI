# VisionMate AI — YOLO-only build (no LLM)

This version deliberately removes Gemini, `google-genai`, `genai_service.py`, and all LLM calls. Scene descriptions are generated locally from YOLO detections using deterministic rules for object names, camera-relative positions, duplicate filtering, and visual proximity. No internet connection is needed for scene descriptions or object memory. Google Speech Recognition still requires internet for voice-to-text.

## Features

- **Scene Understanding:** YOLOv8/Ultralytics `yolo11n.pt` detects objects. Rule-based language describes left/centre/right and upper/middle/lower positions. Duplicate detections are filtered. Nearby pairs are described only as appearing close in the camera view; no unsupported physical relationships or distances are claimed.
- **Object Memory:** Saves detections and camera-relative positions in SQLite (`database/object_memory.db`). Answers use saved records directly, without an LLM.
- **Smart Reader:** RapidOCR extracts text from a webcam snapshot and sends it to the speech queue.
- **Voice assistant:** SpeechRecognition listens for commands. All speech is routed through one dedicated thread that owns the Windows SAPI5 engine.
- **Streamlit dashboard:** `streamlit_app.py` provides the dashboard and live status.

## Requirements

- Windows 10/11 recommended
- Python 3.10 or 3.11 (the project was prepared for Python 3.11)
- Webcam and microphone
- Speakers/headphones
- Internet is required for Google Speech Recognition; YOLO scene detection, SQLite memory, RapidOCR and speech synthesis run locally after dependencies/models are installed.

## Setup

1. Extract this ZIP into a new folder, or back up your existing project before merging files.
2. Put `yolo11n.pt` in the project root. It is included in the full ZIP.
3. Create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

   If PyAudio fails to install, use a compatible wheel for your Python version/Windows architecture or install it using your established working environment. Do not switch Python versions in the middle of the project.

5. Run:

   ```powershell
   streamlit run streamlit_app.py
   ```

## Voice commands

- “Describe the scene”
- “Remember this scene”
- “Read text”, then “Capture text”
- “Where is my bottle?” / “Where did I last see my bottle?”
- “Help”
- “Stop”
- “Exit”

## Important implementation notes

- `utils/audio.py` creates and uses the SAPI5 engine on one dedicated speech-worker thread. Other threads enqueue speech; they never initialize or operate the engine directly.
- Stop clears queued speech. A sentence already being spoken may finish before the worker handles the next item; this avoids unsafe cross-thread SAPI calls.
- Voice-to-text uses `recognize_google`, which requires an internet connection. The speech output itself uses Windows SAPI5 locally.
- The camera is opened by OpenCV in a separate window. Close other applications using the webcam.
- Object positions are relative to the camera frame, not a verified physical room map. “Nearby” means visually close in the image, not touching or physically connected.
- The included SQLite database starts empty. Existing observations from an older database are not included in this archive.
- This ZIP contains source code and the YOLO weight file, but not a virtual environment. Install dependencies into your own `.venv`.
