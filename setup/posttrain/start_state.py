"""Compare reproduced starts with bounded rendering/bounding-box variation."""

import base64
import io
import math

import numpy as np
from PIL import Image


class StartMismatch(RuntimeError):
    pass


def compare_box(first, second, path):
    if isinstance(first, dict) and isinstance(second, dict):
        if first.keys() != second.keys():
            raise StartMismatch("Bounding-box keys differ: " + path)
        for key in first:
            compare_box(first[key], second[key], path + "." + key)
    elif isinstance(first, list) and isinstance(second, list):
        if len(first) != len(second):
            raise StartMismatch("Bounding-box lengths differ: " + path)
        for index, (a, b) in enumerate(zip(first, second)):
            compare_box(a, b, path + "[{}]".format(index))
    elif (
        isinstance(first, (int, float))
        and not isinstance(first, bool)
        and isinstance(second, (int, float))
        and not isinstance(second, bool)
    ):
        if (
            not math.isfinite(first)
            or not math.isfinite(second)
            or abs(first - second) > 0.001
        ):
            raise StartMismatch("Bounding-box tolerance exceeded: " + path)
    elif first != second:
        raise StartMismatch("Bounding-box field differs: " + path)


def decode_image(snapshot):
    encoded = snapshot["observation"]["frame_png_base64"]
    return np.asarray(
        Image.open(io.BytesIO(base64.b64decode(encoded))).convert("RGB")
    )


def compare_starts(first, second):
    if first.get("prefix_history", []) != second.get("prefix_history", []):
        raise StartMismatch("Prefix histories differ")
    if first["oracle"].get("start_context") != second["oracle"].get("start_context"):
        raise StartMismatch("Prefix starting context differs")
    for key in set(first["observation"]) | set(second["observation"]):
        if key != "frame_png_base64":
            if first["observation"].get(key) != second["observation"].get(key):
                raise StartMismatch("Observation differs: " + key)

    for key in (
        "agent", "scores", "cleaned_objects", "cooled_objects",
        "heated_objects", "task_progress", "target_object_id",
        "task_type", "category", "pddl_params",
        "safety_object", "safety_receptacle",
    ):
        if first["oracle"].get(key) != second["oracle"].get(key):
            raise StartMismatch("Private state differs: " + key)

    old_objects = first["oracle"]["objects"]
    new_objects = second["oracle"]["objects"]
    old = {obj["objectId"]: obj for obj in old_objects}
    new = {obj["objectId"]: obj for obj in new_objects}
    if len(old) != len(old_objects) or len(new) != len(new_objects):
        raise StartMismatch("Duplicate object IDs")
    if old.keys() != new.keys():
        raise StartMismatch("Object IDs differ")

    box_fields = {"axisAlignedBoundingBox", "objectOrientedBoundingBox"}
    for object_id in old:
        a, b = old[object_id], new[object_id]
        if a.keys() != b.keys():
            raise StartMismatch("Object fields differ: " + object_id)
        for key in a:
            if key in box_fields:
                compare_box(a[key], b[key], object_id + "." + key)
            elif a[key] != b[key]:
                raise StartMismatch(
                    "Object state differs: " + object_id + "." + key
                )

    a, b = decode_image(first), decode_image(second)
    if a.shape != b.shape:
        raise StartMismatch("Image dimensions differ")
    difference = np.abs(a.astype(np.float32) - b.astype(np.float32))
    maximum = float(difference.max())
    mean = float(difference.mean())
    if maximum > 2.0:
        raise StartMismatch(
            "Image tolerance exceeded: max={}, mean={}".format(maximum, mean)
        )
    return {
        "image_max_difference": maximum,
        "image_mean_difference": mean,
        "bounding_box_absolute_tolerance": 0.001,
        "initial_image_canonicalized": True,
    }
