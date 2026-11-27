"""SAPIEN articulated cabinet and object transfer task environment."""

from __future__ import annotations

import numpy as np

from our_method.envs.sapien.cabinet_open_wrapper import OpenCabinetWrapper
from our_method.envs.sapien.env import EnvSapien
from our_method.skills.open_and_grab import OpenandGrabSkill, OpenOrCloseStep


class PickCupInTheCabinetWrapper(OpenCabinetWrapper):
    def __init__(self, *, target_child_name, place_position=None,
                 solve_steps=None, **kwargs):
        super().__init__(solve_steps=[], **kwargs)
        if target_child_name not in self.actors:
            raise KeyError(f"Target child {target_child_name!r} is not in the saved SAPIEN scene")
        self.target_child_name = target_child_name
        self.place_position = (None if place_position is None else
                               np.asarray(place_position, dtype=float).tolist())
        self.skill = OpenandGrabSkill(
            self.robot, self.target_obj, self.actors[target_child_name],
            self.target_link_name, place_position=place_position)
        self.solve_steps = list(solve_steps) if solve_steps is not None else list(OpenOrCloseStep)

    def reset(self):
        observation = super().reset()
        self.skill.reset()
        return observation

    def get_skill_and_kwargs_at_step(self, solve_step):
        return self.skill, OpenOrCloseStep(solve_step), dict(self.skill_kwargs), True

    def is_success(self):
        return (EnvSapien.is_success(self) if self.goal else
                super().is_success())

    def serialize(self):
        result = super().serialize()
        result["env_kwargs"].update({
            "target_child_name": self.target_child_name,
            "place_position": self.place_position,
            "solve_steps": [int(step) for step in self.solve_steps]})
        return result

    @property
    def name(self):
        return "sapien_pick_cup_in_cabinet"
