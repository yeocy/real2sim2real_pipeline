"""URDF manipulation robot adapter for a SAPIEN scene."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import sapien
import torch


def _xyzw(pose: sapien.Pose) -> np.ndarray:
    return np.asarray(pose.q)[[1, 2, 3, 0]]


class SapienRobot:
    """Load an articulated URDF and expose pose and joint control to skills."""

    def __init__(self, scene: sapien.Scene, urdf_path: str | Path,
                 eef_link_name: str, *, arm_joint_names=None,
                 gripper_joint_names=None, base_pose: sapien.Pose | None = None,
                 camera=None, fix_root_link=True):
        self.scene = scene
        self.urdf_path = str(Path(urdf_path).expanduser().resolve())
        if not Path(self.urdf_path).is_file():
            raise FileNotFoundError(self.urdf_path)
        loader = scene.create_urdf_loader()
        loader.fix_root_link = fix_root_link
        self.articulation = loader.load(self.urdf_path)
        if self.articulation is None:
            raise RuntimeError(f"SAPIEN could not load URDF: {self.urdf_path}")
        self.links = {link.name: link for link in self.articulation.get_links()}
        if eef_link_name not in self.links:
            raise KeyError(f"EEF link {eef_link_name!r} not in {list(self.links)}")
        self.eef_link = self.links[eef_link_name]
        self.eef_link_index = list(self.links).index(eef_link_name)
        self.joints = self.articulation.get_active_joints()
        self.joint_names = [joint.name for joint in self.joints]
        self.joint_index = {name: i for i, name in enumerate(self.joint_names)}
        if arm_joint_names is None:
            arm_joint_names = [name for name in self.joint_names
                               if not any(word in name.lower() for word in ("finger", "gripper"))]
        if gripper_joint_names is None:
            gripper_joint_names = [name for name in self.joint_names if name not in arm_joint_names]
        self.arm_joint_names = list(arm_joint_names)
        self.gripper_joint_names = list(gripper_joint_names)
        self.arm_indices = np.asarray([self.joint_index[name] for name in self.arm_joint_names], dtype=int)
        self.gripper_indices = np.asarray([self.joint_index[name] for name in self.gripper_joint_names], dtype=int)
        self.default_arm = "main"
        self.arm_control_idx = {"main": self.arm_indices}
        self.eef_link_names = {"main": eef_link_name}
        self.camera = camera
        if base_pose is not None:
            self.articulation.set_pose(base_pose)
        self.initial_qpos = np.asarray(self.articulation.get_qpos()).copy()
        self.reset_joint_pos = self.initial_qpos.copy()
        for joint in self.joints:
            joint.set_drive_property(stiffness=1000, damping=100, force_limit=100)
            joint.set_drive_target(float(self.initial_qpos[self.joint_index[joint.name]]))
        self.scene.step()

    def get_position_orientation(self):
        pose = self.articulation.pose
        return (torch.as_tensor(np.asarray(pose.p).copy(), dtype=torch.float32),
                torch.as_tensor(_xyzw(pose).copy(), dtype=torch.float32))

    def get_relative_eef_pose(self, mat=False):
        base = self.articulation.pose
        eef = self.eef_link.pose
        rotation = Rotation.from_quat(_xyzw(base))
        relative_position = rotation.inv().apply(np.asarray(eef.p) - np.asarray(base.p))
        relative_rotation = rotation.inv() * Rotation.from_quat(_xyzw(eef))
        orientation = relative_rotation.as_matrix() if mat else relative_rotation.as_quat()
        return (torch.as_tensor(relative_position.copy(), dtype=torch.float32),
                torch.as_tensor(orientation.copy(), dtype=torch.float32))

    def get_relative_eef_orientation(self):
        return self.get_relative_eef_pose()[1]

    def get_joint_positions(self):
        return torch.as_tensor(np.asarray(self.articulation.get_qpos()).copy(), dtype=torch.float32)

    def set_joint_positions(self, positions, indices=None):
        current = np.asarray(self.articulation.get_qpos()).copy()
        values = np.asarray(positions, dtype=float)
        if indices is None:
            if values.shape != current.shape:
                raise ValueError(f"Expected {len(current)} joint positions, got {values.shape}")
            current[:] = values
        else:
            idx = np.asarray(indices, dtype=int)
            if len(values) != len(idx):
                raise ValueError("Joint index and position counts differ")
            current[idx] = values
        self.articulation.set_qpos(current)
        for joint, target in zip(self.joints, current):
            joint.set_drive_target(float(target))

    def drive_to(self, positions, steps=120, indices=None):
        target = np.asarray(self.articulation.get_qpos()).copy()
        values = np.asarray(positions, dtype=float)
        if indices is None:
            if values.shape != target.shape:
                raise ValueError(f"Expected {len(target)} joint targets")
            target[:] = values
        else:
            idx = np.asarray(indices, dtype=int)
            if len(values) != len(idx):
                raise ValueError("Joint index and target counts differ")
            target[idx] = values
        limits = np.asarray([joint.get_limits()[0] for joint in self.joints])
        target = np.clip(target, limits[:, 0], limits[:, 1])
        for joint, value in zip(self.joints, target):
            joint.set_drive_target(float(value))
        for _ in range(steps):
            self.scene.step()
        return self.get_joint_positions()

    def reset(self):
        self.set_joint_positions(self.initial_qpos)
        return self.get_joint_positions()

    def drive_eef_to(self, position, orientation_xyzw, steps=60,
                     gripper_command=None):
        """Solve arm IK for a target pose in the robot base frame."""
        position = np.asarray(position, dtype=float)
        quat = np.asarray(orientation_xyzw, dtype=float)
        if position.shape != (3,) or quat.shape != (4,):
            raise ValueError("EEF target requires XYZ position and XYZW quaternion")
        target = sapien.Pose(p=position, q=[quat[3], *quat[:3]])
        mask = np.zeros(len(self.joints), dtype=np.int32)
        mask[self.arm_indices] = 1
        model = self.articulation.create_pinocchio_model()
        solution, success, error = model.compute_inverse_kinematics(
            self.eef_link_index, target,
            initial_qpos=np.asarray(self.articulation.get_qpos()).copy(),
            active_qmask=mask)
        if not success:
            raise RuntimeError(f"SAPIEN arm IK failed, pose error {np.linalg.norm(error):.4f}")
        if gripper_command is not None:
            for idx in self.gripper_indices:
                low, high = self.joints[idx].get_limits()[0]
                solution[idx] = high if gripper_command > 0 else low
        return self.drive_to(solution, steps=steps)
