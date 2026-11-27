"""Environment adapters loaded on demand to keep SAPIEN scene imports independent."""

from importlib import import_module


_EXPORTS = {
    "OpenCabinetWrapper": "our_method.envs.sapien.cabinet_open_wrapper",
    "PickCupInTheCabinetWrapper": "our_method.envs.sapien.pick_cup_in_the_cabinet",
    "PickCupInTheCabinetKinovaWrapper": "our_method.envs.sapien.pick_cup_in_the_cabinet_kinova",
    "EnvSapien": "our_method.envs.sapien.env",
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_EXPORTS[name]), name)
