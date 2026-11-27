"""Copy selected ML dependencies into airlab_sapien without modifying acdc."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig


PACKAGES = (
    "gymnasium", "farama_notifications", "termcolor", "psutil",
    "supervision", "defusedxml", "yapf", "yapf_third_party",
    "pycocotools", "timm", "skimage", "lazy_loader", "yacs",
    "equilib", "omegaconf", "antlr4", "shapely", "shapely.libs",
    "clip", "ftfy", "progressbar", "bddl", "future", "hydra", "GPUtil",
    "iopath", "portalocker",
)
MODEL_REPOS = (
    "GroundingDINO", "segment-anything-2", "Depth-Anything-V2",
    "PerspectiveFields", "dinov2", "UniDepth", "robomimic",
)


def main():
    acdc_site = os.environ.get("ACDC_SITE")
    acdc_python = os.environ.get("ACDC_PYTHON")
    if not acdc_site and acdc_python:
        acdc_site = subprocess.check_output(
            [acdc_python, "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
            text=True,
        ).strip()
    if not acdc_site:
        acdc_site = "/home/yeocy/Downloads/myanaconda/envs/acdc/lib/python3.10/site-packages"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acdc-site", type=Path,
                        default=Path(acdc_site))
    parser.add_argument("--sapien-site", type=Path,
                        default=Path(sysconfig.get_paths()["purelib"]))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    args.sapien_site.mkdir(parents=True, exist_ok=True)
    for name in PACKAGES:
        source = args.acdc_site / name
        if not source.exists():
            raise FileNotFoundError(f"Required local package is missing: {source}")
        destination = args.sapien_site / name
        if destination.is_symlink():
            destination.unlink()
        if not destination.exists():
            if source.is_dir():
                shutil.copytree(source, destination)
            else:
                shutil.copy2(source, destination)
            print(f"Copied {name}")
    paths = [root / "deps" / repo for repo in MODEL_REPOS]
    missing = [str(path) for path in paths if not path.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing model repositories: {missing}")
    (args.sapien_site / "airlab_repo_models.pth").write_text(
        "\n".join(str(path) for path in paths) + "\n")


if __name__ == "__main__":
    main()
