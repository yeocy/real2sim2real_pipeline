"""SAPIEN manipulation skill foundations and pose trajectories."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation
import sapien
import torch

from our_method.envs.sapien.robot import SapienRobot
from our_method.utils.transform_utils import quat_slerp


DEFAULT_VISUALIZE_CAM_POSE = (
    torch.tensor([-0.36549226, 0.00287964, 1.33848734]),
    torch.tensor([-0.30662805, 0.31306809, 0.64211894, -0.62900785]),
)


def _array(value) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().astype(float)
    return np.asarray(value, dtype=float)


def _tensor(value) -> torch.Tensor:
    return torch.as_tensor(np.asarray(value).copy(), dtype=torch.float32)


class SyntheticSkill:
    """Base class for a skill acting on a SAPIEN articulation."""

    def __init__(self, robot: SapienRobot, visualize=False, visualize_cam_pose=None):
        if not isinstance(robot.scene, sapien.Scene):
            raise TypeError("SyntheticSkill requires a SAPIEN scene")
        self._robot = robot
        self._scene = robot.scene
        self._visualize = visualize
        self._visualize_cam_pose = (DEFAULT_VISUALIZE_CAM_POSE if visualize_cam_pose is None
                                    else (_tensor(visualize_cam_pose[0]), _tensor(visualize_cam_pose[1])))
        self._marker = None
        self.initialize()

    def initialize(self):
        pass

    def set_camera_to_visualize(self):
        camera = self._robot.camera
        if camera is None:
            raise RuntimeError("Attach a SAPIEN camera to the robot before visualizing")
        local_pos, local_quat = self._visualize_cam_pose
        root_pos, root_quat = self._robot.get_position_orientation()
        root_rotation = Rotation.from_quat(_array(root_quat))
        camera_pos = _array(root_pos) + root_rotation.apply(_array(local_pos))
        camera_quat = (root_rotation * Rotation.from_quat(_array(local_quat))).as_quat()
        camera.entity.set_pose(sapien.Pose(p=camera_pos,
                                           q=[camera_quat[3], *camera_quat[:3]]))
        for _ in range(5):
            self._scene.update_render()

    def compute_current_subtrajectory(self, *args, **kwargs):
        raise NotImplementedError

    def reset(self):
        pass

    @property
    def steps(self):
        raise NotImplementedError


class ManipulationSkill(SyntheticSkill):
    def __init__(self, robot: SapienRobot, eef_z_offset=0.093,
                 visualize=False, visualize_cam_pose=None):
        if not isinstance(robot, SapienRobot):
            raise TypeError("ManipulationSkill requires SapienRobot")
        self._eef_z_offset = float(eef_z_offset)
        super().__init__(robot, visualize, visualize_cam_pose)

    def visualize_marker(self, eef_pos, eef_mat, pos_in_robot_frame=True):
        if self._marker is None:
            return
        if pos_in_robot_frame:
            eef_pos, _ = self.get_pose_in_world_frame(eef_pos, eef_mat)
        pose = self._marker.pose
        self._marker.set_pose(sapien.Pose(p=_array(eef_pos), q=pose.q))

    def get_pose_in_robot_frame(self, pos, mat, return_mat=False,
                                include_eef_offset=True):
        root_pos, root_quat = self._robot.get_position_orientation()
        root_rotation = Rotation.from_quat(_array(root_quat))
        local_rotation = root_rotation.inv() * Rotation.from_matrix(_array(mat))
        local_pos = root_rotation.inv().apply(_array(pos) - _array(root_pos))
        if include_eef_offset:
            local_pos -= local_rotation.apply([0, 0, self._eef_z_offset])
        orientation = local_rotation.as_matrix() if return_mat else local_rotation.as_rotvec()
        return _tensor(local_pos), _tensor(orientation)

    def get_pose_in_world_frame(self, pos, mat, return_mat=False):
        root_pos, root_quat = self._robot.get_position_orientation()
        root_rotation = Rotation.from_quat(_array(root_quat))
        world_rotation = root_rotation * Rotation.from_matrix(_array(mat))
        world_pos = (_array(root_pos) + root_rotation.apply(_array(pos)) +
                     world_rotation.apply([0, 0, self._eef_z_offset]))
        orientation = world_rotation.as_matrix() if return_mat else world_rotation.as_rotvec()
        return _tensor(world_pos), _tensor(orientation)

    def interpolate_to_pose(self, target_pos, target_quat, n_steps, return_aa=False):
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        current_pos, current_quat = self._robot.get_relative_eef_pose(mat=False)
        p0, p1 = _array(current_pos), _array(target_pos)
        q0, q1 = _array(current_quat), _array(target_quat)
        values = np.empty((n_steps, 6 if return_aa else 7), dtype=np.float32)
        for i in range(n_steps):
            fraction = (i + 1) / n_steps
            quat = quat_slerp(q0.copy(), q1.copy(), fraction)
            values[i, :3] = p0 + (p1 - p0) * fraction
            values[i, 3:] = Rotation.from_quat(quat).as_rotvec() if return_aa else quat
        return _tensor(values)
