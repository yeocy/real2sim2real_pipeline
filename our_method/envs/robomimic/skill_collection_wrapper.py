"""Collect SAPIEN skill actions as a robomimic HDF5 trajectory."""

from __future__ import annotations

import numpy as np
import sapien

from our_method.envs.robomimic.data_collection_wrapper import DataCollectionWrapper


class SkillCollectionWrapper(DataCollectionWrapper):
    def __init__(self, env, path, only_successes=True,
                 use_delta_commands=False, skill=None, solve_steps=None,
                 skill_kwargs=None):
        if use_delta_commands:
            raise ValueError("SAPIEN skill actions use absolute EEF poses")
        self.skill = skill
        self.solve_steps = solve_steps
        self.skill_kwargs = skill_kwargs or {}
        super().__init__(env=env, path=path, only_successes=only_successes)
        if self.env.action_mode != "eef_axisangle_gripper":
            raise ValueError("SkillCollectionWrapper needs eef_axisangle_gripper action mode")

    def collect_demo(self):
        if self.current_obs is None:
            self.reset()
        steps = self.solve_steps or getattr(self.env, "solve_steps", None)
        if steps is None and self.skill is not None:
            steps = list(self.skill.steps)
        if steps is None:
            raise ValueError("Specify a SAPIEN skill and its solve steps")
        for solve_step in steps:
            if hasattr(self.env, "get_skill_and_kwargs_at_step"):
                skill, step, kwargs, valid = self.env.get_skill_and_kwargs_at_step(solve_step)
                if not valid:
                    return False
            else:
                skill, step, kwargs = self.skill, solve_step, self.skill_kwargs
            if skill is None:
                raise ValueError("No SAPIEN skill assigned")
            actions, _ = skill.compute_current_subtrajectory(step=step, **kwargs)
            if actions is None:
                return False
            step_name = getattr(step, "name", str(step))
            if step_name in {"ARTICULATE", "CABINET_ARTICULATE"}:
                target = skill.pending_joint_target
                if target is None:
                    raise RuntimeError("Articulation skill did not set a joint target")
                skill._target_joint.set_drive_target(float(target))
            child = getattr(skill, "target_child_obj", None)
            start = np.asarray(child.pose.p).copy() if child is not None else None
            destination = getattr(skill, "_place_position", None)
            for index, command in enumerate(actions):
                values = np.asarray(command, dtype=float)
                if len(values) != self.env.action_dimension:
                    raise ValueError(f"Skill action has {len(values)} values; environment expects {self.env.action_dimension}")
                self.step(values)
                if step_name == "TARGET_PLACE" and child is not None:
                    fraction = (index + 1) / len(actions)
                    position = start * (1 - fraction) + destination * fraction
                    position[2] += 0.15 * np.sin(np.pi * fraction)
                    child.set_pose(sapien.Pose(p=position, q=child.pose.q))
                    next_obs = self.env.get_observation()
                    self.current_traj_history[-1]["next_obs"] = next_obs
                    self.current_obs = next_obs
        return self.env.is_success()["task"]
