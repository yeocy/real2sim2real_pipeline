"""Create a labeled contact sheet from SAPIEN asset preview images."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def concat_images(snapshot_path, snapshot_list_files, visualize_resolution=(640, 480),
                  images_per_row=10, fontscale=2, save_path=None):
    frames = []
    for name in snapshot_list_files:
        path = Path(snapshot_path) / name
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        frame = cv2.resize(frame, visualize_resolution)
        cv2.putText(frame, path.stem, (5, int(30 * fontscale)),
                    cv2.FONT_HERSHEY_SIMPLEX, fontscale, (255, 255, 255), 2, cv2.LINE_AA)
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if not frames:
        raise ValueError(f"No readable preview images in {snapshot_path}")
    height, width = frames[0].shape[:2]
    rows = []
    for start in range(0, len(frames), images_per_row):
        row = frames[start:start + images_per_row]
        row += [np.zeros((height, width, 3), dtype=np.uint8)] * (images_per_row - len(row))
        rows.append(np.concatenate(row, axis=1))
    result = np.concatenate(rows, axis=0)
    if save_path:
        Image.fromarray(result).save(save_path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=25)
    args = parser.parse_args()
    names = sorted(path.name for path in args.snapshot_path.glob("*.png"))
    concat_images(args.snapshot_path, names[::max(args.stride, 1)], save_path=args.output)
    print(args.output)
