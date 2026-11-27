import os
from importlib.util import find_spec

# Register the custom observation encoders when the policy stack is installed.
# Scene generation does not require robomimic or OmniGibson at import time.
if find_spec("robomimic") is not None and find_spec("fpsample") is not None:
    import digital_cousins.utils.robomimic_utils

# Set hardcoded-macros
ROOT_DIR = os.path.dirname(__file__)
REPO_DIR = '/'.join(ROOT_DIR.split('/')[:-1])
CHECKPOINT_DIR = f"{REPO_DIR}/checkpoints"
ASSET_DIR = f"{REPO_DIR}/assets"

