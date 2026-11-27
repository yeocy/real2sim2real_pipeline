"""Replay SAPIEN robot actions and save robomimic-compatible HDF5 demos."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from our_method.envs.sapien.env import EnvSapien
from our_method.envs.robomimic.data_collection_wrapper import DataCollectionWrapper


def load_actions(path: Path) -> np.ndarray:
    path = Path(path).expanduser().resolve()
    data = np.load(path) if path.suffix == ".npy" else json.loads(path.read_text())
    actions = np.asarray(data, dtype=np.float64)
    if actions.ndim != 2 or len(actions) == 0:
        raise ValueError("Actions must be a nonempty (steps, action_dimension) array")
    return actions


def collect(scene_info_path, robot_urdf_path, eef_link_name, actions_path,
            output_path, *, action_mode="joint_positions", action_steps=30,
            episodes=1, goal=None, record_all=False, use_image_obs=True,
            use_depth_obs=False):
    actions = load_actions(Path(actions_path))
    env = EnvSapien(scene_info_path=scene_info_path,
                    robot_urdf_path=robot_urdf_path,
                    eef_link_name=eef_link_name,
                    action_mode=action_mode, action_steps=action_steps,
                    max_steps=max(len(actions) + 1, 300),
                    use_image_obs=use_image_obs,
                    use_depth_obs=use_depth_obs,
                    postprocess_visual_obs=False, goal=goal)
    if actions.shape[1] != env.action_dimension:
        raise ValueError(f"Actions have dimension {actions.shape[1]}, expected {env.action_dimension}")
    writer = DataCollectionWrapper(env, str(output_path),
                                   only_successes=goal is not None and not record_all)
    outcomes = []
    for _ in range(episodes):
        writer.reset()
        for action in actions:
            _obs, _reward, terminated, truncated, _info = writer.step(action)
            if terminated or truncated:
                break
        outcomes.append(bool(env.is_success()["task"]))
    writer.save_data()
    return {"output": str(Path(output_path).resolve()),
            "episodes": episodes, "saved": writer.traj_count,
            "successful": sum(outcomes), "steps": writer.step_count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-info", type=Path, required=True)
    parser.add_argument("--robot-urdf", type=Path, required=True)
    parser.add_argument("--eef-link", required=True)
    parser.add_argument("--actions", type=Path, required=True,
                        help="NumPy .npy or JSON matrix with one robot action per row")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--action-mode", choices=("joint_positions", "eef_quat",
                                                  "eef_axisangle", "eef_axisangle_gripper"),
                        default="joint_positions")
    parser.add_argument("--action-steps", type=int, default=30)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--goal-object")
    parser.add_argument("--goal-target")
    parser.add_argument("--goal-relation", choices=("inside", "above", "on"),
                        default="inside")
    parser.add_argument("--record-all", action="store_true")
    parser.add_argument("--no-image-obs", action="store_true")
    parser.add_argument("--depth-obs", action="store_true")
    args = parser.parse_args()
    if bool(args.goal_object) != bool(args.goal_target):
        parser.error("--goal-object and --goal-target must be given together")
    goal = ({"object": args.goal_object, "target": args.goal_target,
             "relation": args.goal_relation} if args.goal_object else None)
    report = collect(args.scene_info, args.robot_urdf, args.eef_link,
                     args.actions, args.output, action_mode=args.action_mode,
                     action_steps=args.action_steps, episodes=args.episodes,
                     goal=goal, record_all=args.record_all,
                     use_image_obs=not args.no_image_obs,
                     use_depth_obs=args.depth_obs)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
