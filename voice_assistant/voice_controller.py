import queue
import re
import threading
import speech_recognition as sr
from utils.audio import speak, stop_speaking
from detection.webcam_yolo import run_scene_detection
from object_memory.memory import find_object

commands = queue.Queue()
active_event = threading.Event()
capture_event = threading.Event()
shutdown_event = threading.Event()
state_lock = threading.Lock()
state = {"status": "Starting", "active_feature": None, "last_command": "", "error": None}
active_stop = None
_started = False


def get_voice_state():
    with state_lock:
        return dict(state)


def set_state(**values):
    with state_lock:
        state.update(values)


def _normalise(text):
    return re.sub(r"\s+", " ", text.lower().strip())


def microphone_callback(recognizer, audio):
    try:
        command = _normalise(recognizer.recognize_google(audio))
        if not command:
            return
        print("Recognised:", command)
        set_state(last_command=command)
        if active_event.is_set():
            if command in {"stop", "stop now", "please stop", "cancel", "cancel this", "exit", "quit"}:
                commands.put("stop")
            elif command in {"capture text", "capture the text", "read now", "capture", "take picture"}:
                commands.put("capture")
            return
        commands.put(command)
    except sr.UnknownValueError:
        pass
    except sr.RequestError as exc:
        set_state(error=f"Speech recognition service error: {exc}")


def _feature_worker(name, function, stop_event, with_capture=False):
    try:
        set_state(status=f"{name} is running", active_feature=name)
        if with_capture:
            function(stop_event, capture_event)
        else:
            function(stop_event)
    except Exception as exc:
        print("Feature error:", exc)
        set_state(error=str(exc))
        speak("Sorry, that feature encountered an error.")
    finally:
        active_event.clear()
        set_state(status="Listening for your next command", active_feature=None)


def start_feature(name, function, with_capture=False):
    global active_stop
    if active_event.is_set():
        speak("Another feature is running. Say stop first.")
        return
    active_stop = threading.Event()
    capture_event.clear()
    active_event.set()
    threading.Thread(target=_feature_worker,
                     args=(name, function, active_stop, with_capture),
                     daemon=True, name=f"VisionMate-{name.replace(' ', '')}").start()


def stop_feature():
    if active_stop is None or not active_event.is_set():
        speak("There is no active feature to stop.")
        return
    set_state(status="Stopping active feature")
    active_stop.set()
    capture_event.set()
    stop_speaking()


def extract_object(command):
    phrases = ("where did i last see ", "where did i see ", "where is my ",
               "where is the ", "where is ", "find my ", "find the ",
               "locate my ", "locate the ")
    for phrase in phrases:
        if phrase in command:
            return command.split(phrase, 1)[1].strip(" .?!")
    return None


def handle_command(command):
    command = _normalise(command)
    if command in {"stop", "stop now", "please stop", "cancel", "cancel this"}:
        stop_feature()
        return
    if command in {"exit", "quit", "close visionmate", "shutdown"}:
        stop_feature()
        shutdown_event.set()
        return
    if active_event.is_set():
        speak("A feature is already running. Say stop before starting another.")
        return
    if any(x in command for x in ("describe the scene", "describe scene", "describe my surroundings",
                                   "describe surroundings", "what is around me", "what can you see",
                                   "understand my surroundings")):
        start_feature("Scene Understanding", run_scene_detection)
        return
    if any(x in command for x in ("read text", "read this", "read the text", "read document", "smart reader")):
        from ocr.text_reader import read_text_from_camera
        start_feature("Smart Reader", read_text_from_camera, True)
        return
    if any(x in command for x in ("remember this scene", "remember my surroundings", "save this scene")):
        start_feature("Object Memory Capture", run_scene_detection)
        return
    name = extract_object(command)
    if name:
        set_state(status=f"Searching memory for {name}")
        speak(f"Searching saved observations for {name}.")
        find_object(name)
        set_state(status="Listening for your next command")
        return
    if "help" in command or "commands" in command:
        speak("Say describe the scene, remember this scene, read text, capture text, where did I last see my bottle, or stop.")
        return
    speak("Sorry, I did not understand. Say help to hear the commands.")


def start_voice_assistant():
    global _started
    if _started:
        return
    _started = True
    recognizer = sr.Recognizer()
    recognizer.dynamic_energy_threshold = True
    recognizer.pause_threshold = 0.8
    try:
        mic = sr.Microphone()
        set_state(status="Calibrating microphone")
        with mic as source:
            recognizer.adjust_for_ambient_noise(source, duration=1)
        speak("Welcome to VisionMate AI, your intelligent visual assistant. Say describe the scene to understand your surroundings. Say read text, then capture text to read a page. Say remember this scene to save observations. Ask where did I last see my bottle to search memory. Say help for commands, or stop to stop an activity. I am ready and listening.")
        stop_listening = recognizer.listen_in_background(mic, microphone_callback, phrase_time_limit=4)
        set_state(status="Listening for voice commands")
        try:
            while not shutdown_event.is_set():
                try:
                    command = commands.get(timeout=0.5)
                except queue.Empty:
                    continue
                if command == "stop":
                    stop_feature()
                elif command == "capture":
                    if active_event.is_set():
                        capture_event.set()
                        speak("Capturing text.")
                else:
                    handle_command(command)
        finally:
            stop_listening(wait_for_stop=False)
    except Exception as exc:
        print("Voice startup error:", exc)
        set_state(status="Voice assistant unavailable", error=str(exc))
        speak("I could not start the microphone. Check the microphone connection and Windows permissions.")


def start_background_voice_assistant():
    thread = threading.Thread(target=start_voice_assistant, daemon=True, name="VisionMateVoice")
    thread.start()
    return thread
