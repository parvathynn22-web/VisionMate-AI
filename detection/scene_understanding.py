
"""Rule-based YOLO scene descriptions. No LLM or network calls."""

from collections import defaultdict

# Accept detections with confidence >= 30%
CONFIDENCE_THRESHOLD = 0.30


def get_object_position(x1, x2, frame_width):

    cx = (x1 + x2) / 2

    if cx < frame_width / 3:
        return "left"

    if cx < 2 * frame_width / 3:
        return "centre"

    return "right"


def get_vertical_position(y1, y2, frame_height):

    cy = (y1 + y2) / 2

    if cy < frame_height / 3:
        return "upper"

    if cy < 2 * frame_height / 3:
        return "middle"

    return "lower"


def get_object_size(
    x1, y1, x2, y2, frame_width, frame_height
):

    area_ratio = (
        max(0, x2 - x1) *
        max(0, y2 - y1)
    ) / max(1, frame_width * frame_height)

    if area_ratio < 0.03:
        return "small"

    if area_ratio < 0.12:
        return "medium"

    return "large"


def extract_scene_objects(
    results, frame_width, frame_height
):

    found = []

    if not results or results[0].boxes is None:
        return found

    for box in results[0].boxes:

        confidence = float(box.conf[0])

        if confidence < CONFIDENCE_THRESHOLD:
            continue

        x1, y1, x2, y2 = map(
            float,
            box.xyxy[0].tolist()
        )

        if x2 <= x1 or y2 <= y1:
            continue

        class_id = int(box.cls[0])

        name = str(
            results[0].names[class_id]
        ).replace("_", " ").strip().lower()

        found.append({

            "name": name,

            "confidence": confidence,

            "horizontal": get_object_position(
                x1, x2, frame_width
            ),

            "vertical": get_vertical_position(
                y1, y2, frame_height
            ),

            "size": get_object_size(
                x1, y1, x2, y2,
                frame_width, frame_height
            ),

            "box": (x1, y1, x2, y2),

            "center": (
                (x1 + x2) / 2,
                (y1 + y2) / 2
            ),

        })

    return found


def _deduplicate(objects):

    unique = {}

    for obj in objects:

        key = (
            obj["name"],
            obj["horizontal"],
            obj["vertical"]
        )

        if (
            key not in unique
            or obj["confidence"] > unique[key]["confidence"]
        ):

            unique[key] = obj

    return list(unique.values())


def get_natural_position(obj):

    horizontal = {

        "left": "on the left side of the camera view",

        "centre": "near the centre of the camera view",

        "right": "on the right side of the camera view",

    }.get(obj["horizontal"], "in the camera view")

    vertical = {

        "upper": "towards the top",

        "lower": "towards the bottom",

    }.get(obj["vertical"])

    return (
        f"{horizontal}, {vertical}"
        if vertical
        else horizontal
    )


def _position_phrase(obj):

    phrase = {

        "left": "on your left",

        "centre": "near the centre",

        "right": "on your right",

    }[obj["horizontal"]]

    if obj["vertical"] == "upper":

        phrase += " towards the top"

    elif obj["vertical"] == "lower":

        phrase += " towards the bottom"

    return phrase


def _nearby_pairs(objects, frame_width, frame_height):

    pairs = []

    diagonal = max(
        1.0,
        (frame_width ** 2 + frame_height ** 2) ** 0.5
    )

    for i, first in enumerate(objects):

        for second in objects[i + 1:]:

            if first["name"] == second["name"]:
                continue

            dx = (
                first["center"][0]
                - second["center"][0]
            )

            dy = (
                first["center"][1]
                - second["center"][1]
            )

            distance = (
                (dx * dx + dy * dy) ** 0.5
            ) / diagonal

            if distance <= 0.28:

                pairs.append((
                    first["name"],
                    second["name"]
                ))

    return pairs[:3]


def describe_scene(
    results, frame_width, frame_height=None
):

    frame_height = frame_height or 720

    objects = _deduplicate(
        extract_scene_objects(
            results,
            frame_width,
            frame_height
        )
    )

    if not objects:

        return (
            "I cannot identify any clear objects in the camera view. "
            "Please slowly move the camera towards the area "
            "you want me to describe."
        )

    # Sort objects from left to right
    order = {

        "left": 0,

        "centre": 1,

        "right": 2,

    }

    objects.sort(
        key=lambda o: (
            order[o["horizontal"]],
            o["vertical"],
            -o["confidence"]
        )
    )

    # Group repeated objects
    by_name = defaultdict(list)

    for obj in objects:

        by_name[obj["name"]].append(obj)

    parts = []

    for name, matches in by_name.items():

        if len(matches) == 1:

            parts.append(
                f"a {name} {_position_phrase(matches[0])}"
            )

        else:

            positions = [

                _position_phrase(item)

                for item in matches[:3]

            ]

            count = len(matches)

            if count == 2:

                parts.append(
                    f"two {name}s, one {positions[0]} "
                    f"and another {positions[1]}"
                )

            else:

                parts.append(
                    f"{count} {name}s, including one "
                    f"{positions[0]} and another {positions[1]}"
                )

    if len(parts) == 1:

        description = f"I can see {parts[0]}."

    elif len(parts) == 2:

        description = (
            f"I can see {parts[0]} and {parts[1]}."
        )

    else:

        description = (
            "I can see "
            + ", ".join(parts[:-1])
            + f", and {parts[-1]}."
        )

    # Describe visually nearby objects
    nearby = _nearby_pairs(
        objects,
        frame_width,
        frame_height
    )

    if nearby:

        a, b = nearby[0]

        description += (
            f" The {a} and {b} appear close "
            "to each other in the camera view."
        )

    description += (
        " These positions describe the camera view, "
        "not exact distances."
    )

    return description

