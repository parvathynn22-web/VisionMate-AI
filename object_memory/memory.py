from object_memory.database import create_database, save_object, get_latest_object, get_previous_object
from detection.scene_understanding import extract_scene_objects, get_natural_position
from utils.audio import speak
import json
from datetime import datetime


def remember_detected_objects(results, frame_width, frame_height):
    create_database()
    objects = extract_scene_objects(results, frame_width, frame_height)
    # Avoid saving repeated boxes of the same class in the same camera region.
    unique = {}
    for obj in objects:
        key = (obj["name"], obj["horizontal"], obj["vertical"])
        if key not in unique or obj["confidence"] > unique[key]["confidence"]:
            unique[key] = obj
    saved = []
    names = list(unique.values())
    for obj in names:
        nearby = []
        for other in names:
            if other["name"] == obj["name"]:
                continue
            dx = obj["center"][0] - other["center"][0]
            dy = obj["center"][1] - other["center"][1]
            if (dx * dx + dy * dy) ** 0.5 < min(frame_width, frame_height) * 0.28:
                nearby.append(other["name"])
        save_object(
            object_name=obj["name"], position=get_natural_position(obj),
            confidence=obj["confidence"], horizontal_position=obj["horizontal"],
            vertical_position=obj["vertical"], apparent_size=obj["size"],
            nearby_objects=list(dict.fromkeys(nearby)), possible_surface=None
        )
        saved.append(obj["name"])
    if saved:
        print("Saved observations:", saved)
    return saved


def _format_time(value):
    try:
        dt = datetime.fromisoformat(value)
        return dt.astimezone().strftime("%B %d, %Y at %I:%M %p")
    except Exception:
        return str(value)


def find_object(object_name):
    name = (object_name or "").strip().lower()
    if not name:
        speak("Please tell me which object you want to find.")
        return
    create_database()
    latest = get_latest_object(name)
    if latest is None:
        speak(f"I have not recorded a {name} yet. Say remember this scene while the object is visible to save a new observation.")
        return
    previous = get_previous_object(name)
    object_label = latest[0]
    position = latest[1] or "in an unspecified part of the camera view"
    observed = _format_time(latest[3])
    answer = f"The {object_label} was last observed on {observed}, {position}. This is its last saved camera observation, not confirmation that it is still there."
    try:
        nearby = json.loads(latest[7] or "[]")
        if nearby:
            answer += " Other detected objects appeared nearby in the camera view: " + ", ".join(nearby[:4]) + "."
    except Exception:
        pass
    if previous:
        answer += f" I also have an earlier observation from {_format_time(previous[3])}."
    print("Object memory:", answer)
    speak(answer)
