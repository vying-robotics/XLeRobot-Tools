"""opennav_docking helpers: read a SimpleNonChargingDock config and
    compute dock pose from a detected tag exactly the way docking server does (Nav2 Jazzy)

Server turns detected tag pose into the docked robot pose with plugin's external_detection_* offsets:
    rotation = tf2::Quaternion::setEuler(pitch, roll, yaw)   (arguments in that order, see docking_rotation.py)
    dock yaw = yaw of (tag orientation * rotation)
    dock xy = tag xy + (translation_x, translation_y) rotated by dock yaw
"""

import math

import numpy as np
import yaml
from scipy.spatial.transform import Rotation


def set_euler(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """tf2::Quaternion::setEuler(yaw, pitch, roll) exactly as in tf2's Quaternion.hpp (intrinsic Y-X-Z).

    Returns the quaternion as x, y, z, w."""
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    return np.array(
        [
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            sr * cp * cy - cr * sp * sy,
            cr * cp * cy + sr * sp * sy,
        ]
    )


def server_rotation(roll: float, pitch: float, yaw: float) -> Rotation:
    """The rotation SimpleNonChargingDock builds from external_detection_rotation_roll / _pitch / _yaw"""
    return Rotation.from_quat(set_euler(pitch, roll, yaw))


def _merge(base: dict, over: dict) -> dict:
    """Nested dicts merged like ROS parameter files given in order: later values win"""
    out = dict(base)
    for key, value in over.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


class DockConfig:
    """external_detection_* offsets, frames, and dock poses from docking_server YAML file(s), merged in order
    (e.g. xlerobot_navigation's docking.yaml, then a robot profile's overrides)"""

    def __init__(self, paths: str | list[str], plugin: str | None = None):
        params: dict = {}
        for path in [paths] if isinstance(paths, str) else paths:
            params = _merge(params, yaml.safe_load(open(path))["docking_server"]["ros__parameters"])
        self.plugin = plugin or params["dock_plugins"][0]
        p = params[self.plugin]
        self.translation = (p["external_detection_translation_x"], p["external_detection_translation_y"])
        self.rotation = server_rotation(
            p["external_detection_rotation_roll"],
            p["external_detection_rotation_pitch"],
            p["external_detection_rotation_yaw"],
        )

        self.base_frame = params.get("base_frame", "base_link")
        self.fixed_frame = params.get("fixed_frame", "odom")
        self.docks = {name: params[name] for name in params.get("docks", [])}  # dock id -> {type, frame, pose}

    def dock_pose(self, tag_position, tag_quaternion) -> tuple[float, float, float]:
        """Docked robot pose (x, y, yaw) in tag pose's frame, from the tag position and quaternion (x, y, z, w)"""
        yaw = (Rotation.from_quat(tag_quaternion) * self.rotation).as_euler("zyx")[0]
        tx, ty = self.translation
        x = tag_position[0] + math.cos(yaw) * tx - math.sin(yaw) * ty
        y = tag_position[1] + math.sin(yaw) * tx + math.cos(yaw) * ty
        return x, y, yaw


def transform_parts(t) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    """(position, quaternion x y z w) of a geometry_msgs TransformStamped"""
    p, q = t.transform.translation, t.transform.rotation
    return (p.x, p.y, p.z), (q.x, q.y, q.z, q.w)
