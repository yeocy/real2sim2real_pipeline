"""SAPIEN articulated joint opening and closing skill."""

from __future__ import annotations

from enum import IntEnum

import numpy as np
from scipy.spatial.transform import Rotation
import sapien
import torch

from our_method.skills.skill_base import ManipulationSkill


class OpenOrCloseStep(IntEnum):
    APPROACH = 0
    CONVERGE = 1
    GRASP = 2
    ARTICULATE = 3
    UNGRASP = 4
    RETREAT = 5


class OpenOrCloseSkill(ManipulationSkill):
    def __init__(self, robot, target_obj, target_link, eef_z_offset=0.093,
                 handle_dist=0.02, handle_offset=None, approach_dist=0.2,
                 flip_xy_scale_if_not_x_oriented=False, visualize=False,
                 visualize_cam_pose=None):
        self._target_obj = target_obj
        self._target_link = (target_link if not isinstance(target_link, str) else
                             next(link for link in target_obj.get_links()
                                  if link.name == target_link))
        self._handle_dist = float(handle_dist)
        self._handle_offset = np.zeros(3) if handle_offset is None else np.asarray(handle_offset, dtype=float)
        self._approach_dist = float(approach_dist)
        self._target_joint = None
        self._initial_target_qpos = None
        self.pending_joint_target = None
        super().__init__(robot, eef_z_offset, visualize, visualize_cam_pose)

    def initialize(self):
        if not isinstance(self._target_obj, sapien.physx.PhysxArticulation):
            raise TypeError("OpenOrCloseSkill target must be a SAPIEN articulation")
        for index, joint in enumerate(self._target_obj.get_active_joints()):
            if joint.get_child_link() == self._target_link:
                self._target_joint = joint
                self._joint_index = index
                break
        if self._target_joint is None:
            raise ValueError("Target link does not have an active articulation joint")
        self._initial_target_qpos = np.asarray(self._target_obj.get_qpos()).copy()
        self._target_joint.set_drive_property(stiffness=1000, damping=100,
                                              force_limit=100)

    @property
    def steps(self):
        return OpenOrCloseStep

    @property
    def target_obj(self):
        return self._target_obj

    @property
    def visualize_traj(self):
        return self._visualize

    def compute_grasp_pose(self, joint_to_grasp_pos=None, delta_jnt_val=0.0,
                           return_mat=False):
        link_pose = self._target_link.pose
        rotation = Rotation.from_quat(np.asarray(link_pose.q)[[1, 2, 3, 0]])
        offset = (self._handle_offset if joint_to_grasp_pos is None else
                  np.asarray(joint_to_grasp_pos, dtype=float))
        world_pos = np.asarray(link_pose.p) + rotation.apply(offset)
        return self.get_pose_in_robot_frame(world_pos, rotation.as_matrix(),
                                            return_mat=return_mat)

    def compute_robot_base_pose(self, **kwargs):
        return self._robot.get_position_orientation()

    def generate_no_ops(self, n_steps, return_aa=False, grasp_val=1.0):
        position, quat = self._robot.get_relative_eef_pose()
        orientation = (Rotation.from_quat(np.asarray(quat)).as_rotvec()
                       if return_aa else np.asarray(quat))
        action = np.r_[np.asarray(position), orientation, float(grasp_val)]
        return torch.as_tensor(np.tile(action, (n_steps, 1)), dtype=torch.float32)

    def compute_current_subtrajectory(self, step, should_open=True,
                                      joint_limits=None, n_approach_steps=150,
                                      n_converge_steps=200, n_grasp_steps=20,
                                      n_articulate_steps=200, n_buffer_steps=5,
                                      max_open_val=None, grasp_override_val=None,
                                      maintain_current_orientation=False,
                                      enable_finetune_trajopt=True):
        step = OpenOrCloseStep(step)
        counts = {OpenOrCloseStep.APPROACH: n_approach_steps,
                  OpenOrCloseStep.CONVERGE: n_converge_steps,
                  OpenOrCloseStep.GRASP: n_grasp_steps,
                  OpenOrCloseStep.ARTICULATE: n_articulate_steps,
                  OpenOrCloseStep.UNGRASP: n_grasp_steps,
                  OpenOrCloseStep.RETREAT: n_approach_steps}
        n = max(1, counts[step])
        grip = -1.0 if step in {OpenOrCloseStep.GRASP,
                                OpenOrCloseStep.ARTICULATE} else 1.0
        if grasp_override_val is not None:
            grip = float(grasp_override_val)
        if step in {OpenOrCloseStep.APPROACH, OpenOrCloseStep.CONVERGE,
                    OpenOrCloseStep.RETREAT}:
            link_pose = self._target_link.pose
            rotation = Rotation.from_quat(np.asarray(link_pose.q)[[1, 2, 3, 0]])
            dist = self._handle_dist if step == OpenOrCloseStep.CONVERGE else self._approach_dist
            world_pos = np.asarray(link_pose.p) + rotation.apply(self._handle_offset + [dist, 0, 0])
            local_pos, local_mat = self.get_pose_in_robot_frame(world_pos,
                                                               rotation.as_matrix(),
                                                               return_mat=True)
            local_quat = Rotation.from_matrix(np.asarray(local_mat)).as_quat()
            path = self.interpolate_to_pose(local_pos, local_quat, n, return_aa=True)
            cmds = torch.cat([path, torch.full((n, 1), grip)], dim=1)
        else:
            cmds = self.generate_no_ops(n, return_aa=True, grasp_val=grip)
        if step == OpenOrCloseStep.ARTICULATE:
            low, high = (joint_limits if joint_limits is not None else
                         self._target_joint.get_limits()[0])
            self.pending_joint_target = float(min(max_open_val, high) if should_open and max_open_val is not None
                                              else high if should_open else low)
        if n_buffer_steps > 0:
            cmds = torch.cat([cmds, cmds[-1:].repeat(n_buffer_steps, 1)])
        return cmds, None

    def articulate_joint(self, should_open=True, max_open_val=None, steps=200):
        low, high = self._target_joint.get_limits()[0]
        target = (min(float(max_open_val), float(high)) if max_open_val is not None and should_open
                  else float(high) if should_open else float(low))
        self._target_joint.set_drive_target(target)
        for _ in range(steps):
            self._scene.step()
        return float(self._target_obj.get_qpos()[self._joint_index])

    def reset_target_obj(self):
        self._target_obj.set_qpos(self._initial_target_qpos)
        self._target_joint.set_drive_target(float(self._initial_target_qpos[self._joint_index]))

    def compute_gripper2handle_vector(self):
        return torch.as_tensor(np.asarray(self._target_link.pose.p) -
                               np.asarray(self._robot.eef_link.pose.p), dtype=torch.float32)

    def visualize_traj_by_markers(self, cmds, pos_in_robot_frame=True):
        return None
