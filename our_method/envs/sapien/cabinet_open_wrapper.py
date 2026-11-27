"""Cabinet opening task environment backed by SAPIEN articulations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sapien

from our_method.envs.sapien.env import EnvSapien
from our_method.skills.open_or_close_skill import OpenOrCloseSkill, OpenOrCloseStep


class OpenCabinetWrapper(EnvSapien):
    def __init__(self, *, target_urdf_path, target_link_name,
                 target_pose=None, max_open_val=None, skill_kwargs=None,
                 solve_steps=None, **env_kwargs):
        env_kwargs.setdefault("action_mode", "eef_axisangle_gripper")
        super().__init__(**env_kwargs)
        loader = self.scene.create_urdf_loader()
        loader.fix_root_link = True
        target_urdf = Path(target_urdf_path).expanduser().resolve()
        self.target_urdf_path = str(target_urdf)
        self.target_link_name = target_link_name
        self.target_pose = target_pose
        self.target_obj = loader.load(str(target_urdf))
        if self.target_obj is None:
            raise RuntimeError(f"Could not load SAPIEN cabinet URDF {target_urdf}")
        if target_pose is not None:
            position, quat = target_pose
            self.target_obj.set_pose(sapien.Pose(p=position, q=[quat[3], *quat[:3]]))
        self.scene.step()
        self.skill = OpenOrCloseSkill(self.robot, self.target_obj, target_link_name)
        self.max_open_val = max_open_val
        self.skill_kwargs = {"should_open": True,
                             "n_approach_steps": 15, "n_converge_steps": 15,
                             "n_grasp_steps": 1, "n_articulate_steps": 25,
                             "n_buffer_steps": 1, "max_open_val": max_open_val}
        if skill_kwargs:
            self.skill_kwargs.update(skill_kwargs)
        self.solve_steps = list(solve_steps) if solve_steps is not None else list(OpenOrCloseStep)

    def reset(self):
        observation = super().reset()
        self.skill.reset_target_obj()
        self.scene.step()
        return observation

    def get_skill_and_kwargs_at_step(self, solve_step):
        step = OpenOrCloseStep(solve_step)
        return self.skill, step, dict(self.skill_kwargs), True

    def is_success(self):
        joint = self.skill._target_joint
        current = float(self.target_obj.get_qpos()[self.skill._joint_index])
        high = float(joint.get_limits()[0][1])
        target = high if self.max_open_val is None else min(float(self.max_open_val), high)
        return {"task": bool(current >= target - 0.05)}

    def serialize(self):
        result = super().serialize()
        result["env_kwargs"].update({
            "target_urdf_path": self.target_urdf_path,
            "target_link_name": self.target_link_name,
            "target_pose": self.target_pose,
            "max_open_val": self.max_open_val,
            "skill_kwargs": self.skill_kwargs,
            "solve_steps": [int(step) for step in self.solve_steps]})
        return result

    @property
    def name(self):
        return "sapien_cabinet_open"
