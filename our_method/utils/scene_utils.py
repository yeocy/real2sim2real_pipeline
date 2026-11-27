"""SAPIEN scene geometry helpers operating on saved mesh metadata."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def _pose_matrix(position, quaternion_xyzw):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(quaternion_xyzw).as_matrix()
    result[:3, 3] = position
    return result


def _geometry_bounds(obj):
    if isinstance(obj, (str, bytes)):
        return trimesh.load(obj, force="mesh").bounds
    if not isinstance(obj, dict):
        raise TypeError("Pass SAPIEN scene object metadata or a generated mesh path")
    geometry = obj.get("geometry", obj)
    if geometry.get("kind") == "proxy_box":
        half = np.asarray(geometry["size"], dtype=float) / 2
        return np.stack([-half, half])
    visual = geometry.get("visual")
    if not visual:
        raise ValueError("SAPIEN object metadata needs geometry.visual")
    bounds = trimesh.load(visual, force="mesh").bounds
    scale = np.asarray(geometry.get("scale", [1, 1, 1]), dtype=float)
    return bounds * scale


def compute_relative_cam_pose_from(z_dir, origin_pos, init_quat=None):
    """Return world camera pose from the floor up vector and origin in camera axes."""
    up = np.asarray(z_dir, dtype=float)
    up /= np.linalg.norm(up)
    rotation, _ = Rotation.align_vectors([[0, 0, 1]], [up])
    if init_quat is not None:
        rotation *= Rotation.from_quat(init_quat)
    position = -rotation.apply(np.asarray(origin_pos, dtype=float))
    return position, rotation.as_quat()


def align_model_pose(obj, pc_obj, obj_z_angle, obj_ori_offset, z_dir,
                     cam_pos, cam_quat, is_articulated=False, verbose=False):
    """Fit generated mesh scale and pose to a camera-frame object point cloud.

    SAPIEN mesh scale is fixed when an actor is built, so this returns the
    required scale and pose; callers rebuild the actor with those values.
    """
    points = np.asarray(pc_obj, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        raise ValueError("pc_obj needs at least three XYZ points")
    world = Rotation.from_quat(cam_quat).apply(points) + np.asarray(cam_pos)
    bounds = np.stack([world.min(0), world.max(0)])
    extent = bounds[1] - bounds[0]
    mesh_extent = np.maximum(np.diff(_geometry_bounds(obj), axis=0)[0], 1e-6)
    scale = extent / mesh_extent
    offset = Rotation.from_euler("xyz", obj_ori_offset) if obj_ori_offset is not None else Rotation.identity()
    orientation = Rotation.from_euler("z", obj_z_angle) * offset
    object_tf = _pose_matrix(bounds.mean(0), orientation.as_quat())
    camera_tf = _pose_matrix(cam_pos, cam_quat)
    return scale, extent, np.linalg.inv(camera_tf) @ object_tf


def align_model_quat(cam_pos, cam_quat, tilt_angle=0.0, obj_z_angle=0.0):
    """Return world object orientation as an XYZW quaternion."""
    return (Rotation.from_quat(cam_quat) *
            Rotation.from_euler("xz", [tilt_angle, obj_z_angle])).as_quat()


def align_obj_with_wall(obj, cam_pos, cam_quat, wall_normal, wall_point,
                        wall_is_vertical=True, resize_only=False):
    """Fit a generated mesh against a plane and return scale, extent, pose."""
    if not isinstance(obj, dict):
        raise TypeError("SAPIEN wall alignment requires saved object metadata")
    cam_rotation = Rotation.from_quat(cam_quat)
    normal = cam_rotation.apply(np.asarray(wall_normal, dtype=float))
    point = cam_rotation.apply(np.asarray(wall_point, dtype=float)) + np.asarray(cam_pos)
    if wall_is_vertical:
        normal[2] = 0
    normal /= np.linalg.norm(normal)
    position = np.asarray(obj["position"], dtype=float)
    orientation = Rotation.from_quat(obj["orientation_xyzw"])
    if not resize_only:
        yaw = np.arctan2(normal[1], normal[0])
        orientation = Rotation.from_euler("z", yaw)
    bounds = _geometry_bounds(obj)
    extent = bounds[1] - bounds[0]
    world_bounds = compute_obj_bbox_info({**obj, "orientation_xyzw": orientation.as_quat().tolist()})
    wall_distance = np.dot(position - point, normal)
    position -= normal * (wall_distance - max(extent[0], extent[1]) / 2)
    object_tf = _pose_matrix(position, orientation.as_quat())
    return np.asarray(obj.get("geometry", {}).get("scale", [1, 1, 1]), dtype=float), \
        world_bounds["upper"] - world_bounds["lower"], \
        np.linalg.inv(_pose_matrix(cam_pos, cam_quat)) @ object_tf


def compute_obj_bbox_info(obj):
    """Return oriented box corners and world AABB for saved SAPIEN metadata."""
    bounds = _geometry_bounds(obj)
    low, high = bounds
    bottom = np.array([[low[0], low[1], low[2]], [high[0], low[1], low[2]],
                       [high[0], high[1], low[2]], [low[0], high[1], low[2]]])
    top = bottom.copy()
    top[:, 2] = high[2]
    transform = _pose_matrix(obj["position"], obj["orientation_xyzw"])
    vertices = trimesh.transformations.transform_points(np.vstack([bottom, top]), transform)
    return {"lower": vertices.min(0), "center": vertices.mean(0),
            "upper": vertices.max(0),
            "bbox_bottom_in_desired_frame": bottom,
            "bbox_top_in_desired_frame": top,
            "desired_frame_to_world": transform,
            "articulated": bool(obj.get("articulated", False))}


def _object_z_offset(target_obj_name, sorted_obj_bbox_info, threshold):
    names = list(sorted_obj_bbox_info)
    if target_obj_name not in names:
        raise KeyError(target_obj_name)
    target = sorted_obj_bbox_info[target_obj_name]
    low, high = np.asarray(target["lower"]), np.asarray(target["upper"])
    target_area = np.prod(np.maximum(high[:2] - low[:2], 0))
    for name in reversed(names[:names.index(target_obj_name)]):
        candidate = sorted_obj_bbox_info[name]
        c_low, c_high = np.asarray(candidate["lower"]), np.asarray(candidate["upper"])
        overlap = np.prod(np.maximum(np.minimum(high[:2], c_high[:2]) -
                                     np.maximum(low[:2], c_low[:2]), 0))
        candidate_area = np.prod(np.maximum(c_high[:2] - c_low[:2], 0))
        if overlap > 0 and (overlap / max(target_area, 1e-9) >= threshold or
                            overlap / max(candidate_area, 1e-9) >= threshold):
            return name, float(c_high[2] - low[2])
    return "floor", float(-low[2])


def compute_object_z_offset(target_obj_name, sorted_obj_bbox_info, verbose=False):
    target = sorted_obj_bbox_info[target_obj_name]
    threshold = 0.3 if target.get("articulated") else 0.5
    return _object_z_offset(target_obj_name, sorted_obj_bbox_info, threshold)


def compute_object_z_offset_non_articulated(target_obj_name, sorted_obj_bbox_info, verbose=False):
    return _object_z_offset(target_obj_name, sorted_obj_bbox_info, 0.3)


def get_vis_cam_trajectory(center_pos, cam_pos, cam_quat, d_tilt, radius, n_steps):
    """Orbit a camera about the center, returning world XYZ and XYZW poses."""
    center = np.asarray(center_pos, dtype=float)
    start = np.asarray(cam_pos, dtype=float)
    direction = start[:2] - center[:2]
    angle0 = np.arctan2(direction[1], direction[0])
    altitude = center[2] + radius * np.tan(np.deg2rad(d_tilt))
    trajectory = []
    for index in range(n_steps):
        angle = angle0 + 2 * np.pi * index / n_steps
        position = center + [radius * np.cos(angle), radius * np.sin(angle), altitude - center[2]]
        forward = center - position
        forward /= np.linalg.norm(forward)
        left = np.cross([0, 0, 1], forward)
        left /= np.linalg.norm(left)
        up = np.cross(forward, left)
        orientation = Rotation.from_matrix(np.column_stack([forward, left, up])).as_quat()
        trajectory.append([position, orientation])
    return trajectory
