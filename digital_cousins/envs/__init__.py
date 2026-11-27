"""Environment adapters loaded on demand."""

from importlib import import_module


_EXPORTS = {
    "OpenCabinetWrapper": "our_method.envs.sapien.cabinet_open_wrapper",
    "EnvSapien": "our_method.envs.sapien.env",
}


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_EXPORTS[name]), name)
