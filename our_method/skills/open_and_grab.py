"""SAPIEN cabinet opening and object transfer skill."""

from __future__ import annotations

from enum import IntEnum

import numpy as np
from scipy.spatial.transform import Rotation
import sapien
import torch

from our_method.skills.open_or_close_skill import OpenOrCloseSkill, OpenOrCloseStep as CabinetStep


class OpenOrCloseStep(IntEnum):
    CABINET_APPROACH = 0
    CABINET_CONVERGE = 1
    CABINET_GRASP = 2
    CABINET_ARTICULATE = 3
    CABINET_UNGRASP = 4
    CABINET_RETREAT = 5
    ROBOT_RETURN_TO_INITIAL = 6
    TARGET_APPROACH = 7
    TARGET_CONVERGE = 8
    TARGET_GRASP = 9
    TARGET_UP = 10
    TARGET_PLACE = 11
    TARGET_UNGRASP = 12
    TARGET_RELEASE = 13


class OpenandGrabSkill(OpenOrCloseSkill):
    """Scripted SAPIEN skill with a kinematic object attachment during transfer."""

    def __init__(self, robot, target_obj, target_child_obj, target_link,
                 eef_z_offset=0.093, handle_dist=0.02, handle_offset=None,
                 approach_dist=0.2, flip_xy_scale_if_not_x_oriented=False,
                 visualize=False, visualize_cam_pose=None, place_position=None):
        self._target_child_obj = target_child_obj
        self._initial_child_pose = sapien.Pose(p=target_child_obj.pose.p.copy(),
                                               q=target_child_obj.pose.q.copy())
        self._place_position = (np.asarray(place_position, dtype=float) if place_position is not None
                                else np.asarray(robot.articulation.pose.p) + [0.45, 0, 0.45])
        super().__init__(robot, target_obj, target_link, eef_z_offset,
                         handle_dist, handle_offset, approach_dist,
                         flip_xy_scale_if_not_x_oriented, visualize,
                         visualize_cam_pose)

    @property
    def steps(self):
        return OpenOrCloseStep

    @property
    def target_child_obj(self):
        return self._target_child_obj

    def _trajectory_to_world(self, world_pos, n, grip, buffer):
        current_quat = self._robot.get_relative_eef_orientation()
        root_pos, root_quat = self._robot.get_position_orientation()
        root_rotation = Rotation.from_quat(np.asarray(root_quat))
        local_pos = root_rotation.inv().apply(np.asarray(world_pos) - np.asarray(root_pos))
        path = self.interpolate_to_pose(local_pos, current_quat, max(1, n), return_aa=True)
        actions = torch.cat([path, torch.full((len(path), 1), float(grip))], dim=1)
        if buffer:
            actions = torch.cat([actions, actions[-1:].repeat(buffer, 1)])
        return actions, None

    def compute_current_subtrajectory(self, step, should_open=True,
                                      joint_limits=None, n_approach_steps=150,
                                      n_converge_steps=200, n_grasp_steps=20,
                                      n_articulate_steps=200, n_buffer_steps=5,
                                      max_open_val=None, grasp_override_val=None,
                                      maintain_current_orientation=False,
                                      enable_finetune_trajopt=True):
        step = OpenOrCloseStep(step)
        if step.value <= OpenOrCloseStep.CABINET_RETREAT.value:
            return super().compute_current_subtrajectory(
                CabinetStep(step.value), should_open=should_open,
                joint_limits=joint_limits, n_approach_steps=n_approach_steps,
                n_converge_steps=n_converge_steps, n_grasp_steps=n_grasp_steps,
                n_articulate_steps=n_articulate_steps,
                n_buffer_steps=n_buffer_steps, max_open_val=max_open_val,
                grasp_override_val=grasp_override_val,
                maintain_current_orientation=maintain_current_orientation,
                enable_finetune_trajopt=enable_finetune_trajopt)
        child = np.asarray(self._target_child_obj.pose.p)
        if step == OpenOrCloseStep.TARGET_APPROACH:
            return self._trajectory_to_world(child + [0, 0, self._approach_dist],
                                             n_approach_steps, 1, n_buffer_steps)
        if step == OpenOrCloseStep.TARGET_CONVERGE:
            return self._trajectory_to_world(child + [0, 0, 0.08],
                                             n_converge_steps, 1, n_buffer_steps)
        if step == OpenOrCloseStep.TARGET_UP:
            return self._trajectory_to_world(child + [0, 0, 0.25],
                                             n_approach_steps, -1, n_buffer_steps)
        if step == OpenOrCloseStep.TARGET_PLACE:
            return self._trajectory_to_world(self._place_position + [0, 0, 0.1],
                                             n_approach_steps, -1, n_buffer_steps)
        n = n_grasp_steps if step in {OpenOrCloseStep.TARGET_GRASP,
                                      OpenOrCloseStep.TARGET_UNGRASP} else n_approach_steps
        grip = -1 if step == OpenOrCloseStep.TARGET_GRASP else 1
        return self.generate_no_ops(max(1, n + n_buffer_steps), return_aa=True,
                                    grasp_val=grip), None

    def transfer_object(self, destination, steps=120):
        """Move a saved rigid scene actor along a SAPIEN kinematic trajectory."""
        target = np.asarray(destination, dtype=float)
        start = np.asarray(self._target_child_obj.pose.p).copy()
        quat = np.asarray(self._target_child_obj.pose.q).copy()
        for index in range(steps):
            fraction = (index + 1) / steps
            # Lift before moving horizontally, then lower at the destination.
            height = 0.15 * np.sin(np.pi * fraction)
            position = start * (1 - fraction) + target * fraction + [0, 0, height]
            self._target_child_obj.set_pose(sapien.Pose(p=position, q=quat))
            self._scene.step()
        return self._target_child_obj.pose.p.copy()

    def reset(self):
        self.reset_target_obj()
        self._target_child_obj.set_pose(self._initial_child_pose)
