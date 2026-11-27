"""SAPIEN environment adapters."""

from .robot import SapienRobot
from .wrapper import SapienEnvironmentWrapper

__all__ = ["SapienRobot", "SapienEnvironmentWrapper"]


def __getattr__(name):
    if name == "EnvSapien":
        from .env import EnvSapien
        return EnvSapien
    raise AttributeError(name)
