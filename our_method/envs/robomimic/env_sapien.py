"""Register the SAPIEN environment with robomimic."""

import robomimic.envs.env_base as EB
import robomimic.utils.env_utils as EU

from our_method.envs.sapien.env import EnvSapien


_original_get_env_class = EU.get_env_class


def get_env_class(env_meta=None, env_type=None, env=None):
    resolved = EU.get_env_type(env_meta=env_meta, env_type=env_type, env=env)
    if resolved == EB.EnvType.SAPIEN_TYPE:
        return EnvSapien
    return _original_get_env_class(env_meta=env_meta, env_type=env_type, env=env)


EU.get_env_class = get_env_class
