"""Kinova URDF entry point for the SAPIEN object transfer task."""

from our_method.envs.sapien.pick_cup_in_the_cabinet import PickCupInTheCabinetWrapper


class PickCupInTheCabinetKinovaWrapper(PickCupInTheCabinetWrapper):
    """Use the same SAPIEN task interface with a Kinova URDF path."""
