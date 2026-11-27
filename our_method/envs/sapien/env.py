"""Robomimic-compatible SAPIEN scene and URDF robot environment."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import sapien

from robomimic.envs.env_base import EnvBase, EnvType

from our_method.envs.sapien.robot import SapienRobot
from our_method_test.load_sapien_scene import load_scene
from our_method.pipeline.task_scene_generation import _world_bounds


EnvType.SAPIEN_TYPE = 4


class EnvSapien(EnvBase):
    def __init__(self, env_name="sapien_scene", render=False,
                 render_offscreen=True, use_image_obs=True,
                 use_depth_obs=False, postprocess_visual_obs=False,
                 *, scene_info_path, robot_urdf_path, eef_link_name,
                 robot_base_pose=None, arm_joint_names=None,
                 gripper_joint_names=None, action_mode="joint_positions",
                 action_steps=30, max_steps=300, goal=None,
                 obs_modalities=None, **kwargs):
        self._name = env_name
        self.scene_info_path = str(Path(scene_info_path).expanduser().resolve())
        self.robot_urdf_path = str(Path(robot_urdf_path).expanduser().resolve())
        self.eef_link_name = eef_link_name
        self.scene, self.camera, self.actors = load_scene(self.scene_info_path)
        self.scene_info = json.loads(Path(self.scene_info_path).read_text())
        base_pose = None
        if robot_base_pose is not None:
            p, q = robot_base_pose
            base_pose = sapien.Pose(p=p, q=[q[3], *q[:3]])
        self.robot = SapienRobot(self.scene, self.robot_urdf_path,
                                 eef_link_name=eef_link_name,
                                 arm_joint_names=arm_joint_names,
                                 gripper_joint_names=gripper_joint_names,
                                 base_pose=base_pose, camera=self.camera)
        self.action_mode = action_mode
        self.action_steps = int(action_steps)
        self.max_steps = int(max_steps)
        self.goal = goal
        self.use_image_obs = bool(use_image_obs)
        self.use_depth_obs = bool(use_depth_obs)
        self.postprocess_visual_obs = bool(postprocess_visual_obs)
        self.obs_modalities = obs_modalities
        self._initial_actor_poses = {
            name: (actor.pose.p.copy(), actor.pose.q.copy())
            for name, actor in self.actors.items()}
        self._elapsed = 0

    def step(self, action):
        values = np.asarray(action, dtype=float).reshape(-1)
        if self.action_mode == "joint_positions":
            self.robot.drive_to(values, steps=self.action_steps)
        elif self.action_mode in {"eef_quat", "eef_axisangle", "eef_axisangle_gripper"}:
            expected = 7 if self.action_mode in {"eef_quat", "eef_axisangle_gripper"} else 6
            if len(values) != expected:
                raise ValueError(f"Wrong action length for {self.action_mode}")
            quat = (values[3:] if self.action_mode == "eef_quat" else
                    Rotation.from_rotvec(values[3:6]).as_quat())
            gripper = values[6] if self.action_mode == "eef_axisangle_gripper" else None
            self.robot.drive_eef_to(values[:3], quat, steps=self.action_steps,
                                    gripper_command=gripper)
        else:
            raise ValueError(f"Unsupported SAPIEN action mode: {self.action_mode}")
        self._elapsed += 1
        obs = self.get_observation()
        success = self.is_success()["task"]
        truncated = self._elapsed >= self.max_steps and not success
        return obs, float(success), success, truncated, {"success": success}

    def reset(self):
        for name, actor in self.actors.items():
            p, q = self._initial_actor_poses[name]
            actor.set_pose(sapien.Pose(p=p, q=q))
        self.robot.reset()
        for _ in range(5):
            self.scene.step()
        self._elapsed = 0
        return self.get_observation()

    def reset_to(self, state):
        self.robot.set_joint_positions(state["qpos"])
        for name, pose in state.get("objects", {}).items():
            if name in self.actors:
                self.actors[name].set_pose(sapien.Pose(p=pose["p"], q=pose["q_wxyz"]))
        self._elapsed = int(state.get("elapsed", 0))
        self.scene.step()
        return self.get_observation()

    def render(self, mode="rgb_array", height=None, width=None, camera_name=None):
        if camera_name not in (None, "agentview", "external_cam0"):
            raise KeyError(f"Unknown SAPIEN camera {camera_name!r}")
        self.scene.update_render()
        self.camera.take_picture()
        rgb = (np.clip(self.camera.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
        if height is not None or width is not None:
            from PIL import Image
            width = int(width or rgb.shape[1])
            height = int(height or rgb.shape[0])
            rgb = np.asarray(Image.fromarray(rgb).resize((width, height)))
        return rgb

    def get_observation(self):
        qpos = np.asarray(self.robot.get_joint_positions(), dtype=np.float32)
        eef_pos, eef_quat = self.robot.get_relative_eef_pose()
        proprio = np.concatenate([qpos, np.asarray(eef_pos), np.asarray(eef_quat)]).astype(np.float32)
        obs = {"robot0::proprio": proprio}
        if self.use_image_obs or self.use_depth_obs:
            self.scene.update_render()
            self.camera.take_picture()
            if self.use_image_obs:
                rgb = (np.clip(self.camera.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)
                obs["external::external_cam0::rgb"] = rgb
                obs["agentview_image"] = rgb
            if self.use_depth_obs:
                depth = np.maximum(-self.camera.get_picture("Position")[..., 2], 0).astype(np.float32)[..., None]
                obs["external::external_cam0::depth_linear"] = depth
                obs["agentview_depth"] = depth
        if self.obs_modalities is not None:
            missing = set(self.obs_modalities) - set(obs)
            if missing:
                raise KeyError(f"Unavailable SAPIEN observation modalities: {sorted(missing)}")
            return {name: obs[name] for name in self.obs_modalities}
        return obs

    def get_state(self):
        return {"qpos": np.asarray(self.robot.get_joint_positions()).tolist(),
                "objects": {name: {"p": actor.pose.p.tolist(),
                                   "q_wxyz": actor.pose.q.tolist()}
                            for name, actor in self.actors.items()},
                "elapsed": self._elapsed}

    def observation_spec(self):
        return {name: {"shape": value.shape, "dtype": str(value.dtype)}
                for name, value in self.get_observation().items()}

    def get_reward(self):
        return float(self.is_success()["task"])

    def get_goal(self):
        return self.goal

    def set_goal(self, **kwargs):
        self.goal = kwargs

    def is_done(self):
        return self._elapsed >= self.max_steps or self.is_success()["task"]

    def is_success(self):
        if not self.goal:
            return {"task": False}
        name, target = self.goal.get("object"), self.goal.get("target")
        if name not in self.actors or target not in self.actors:
            raise KeyError("Goal object and target must exist in the SAPIEN scene")
        relation = self.goal.get("relation", "inside")
        source_info = dict(self.scene_info["objects"][name])
        target_info = dict(self.scene_info["objects"][target])
        for key, actor in ((name, self.actors[name]), (target, self.actors[target])):
            data = source_info if key == name else target_info
            data["position"] = actor.pose.p.tolist()
            data["orientation_xyzw"] = actor.pose.q[[1, 2, 3, 0]].tolist()
        a = _world_bounds(source_info)
        b = _world_bounds(target_info)
        center = (a[0] + a[1]) / 2
        if relation == "inside":
            success = bool(np.all(center[:2] >= b[0, :2]) and
                           np.all(center[:2] <= b[1, :2]) and
                           center[2] <= b[1, 2] and center[2] >= b[0, 2])
        elif relation in {"above", "on"}:
            success = bool(np.all(a[1, :2] >= b[0, :2]) and
                           np.all(a[0, :2] <= b[1, :2]) and
                           abs(a[0, 2] - b[1, 2]) < 0.04)
        else:
            raise ValueError(f"Unsupported goal relation {relation!r}")
        return {"task": success}

    @classmethod
    def create_for_data_processing(cls, camera_names=None, camera_height=None,
                                   camera_width=None, reward_shaping=False,
                                   render=None, render_offscreen=None,
                                   use_image_obs=None, use_depth_obs=None,
                                   **kwargs):
        return cls(render=bool(render),
                   render_offscreen=True if render_offscreen is None else render_offscreen,
                   use_image_obs=bool(camera_names) if use_image_obs is None else use_image_obs,
                   use_depth_obs=bool(use_depth_obs), **kwargs)

    @property
    def action_dimension(self):
        if self.action_mode == "joint_positions":
            return len(self.robot.joints)
        return 7 if self.action_mode in {"eef_quat", "eef_axisangle_gripper"} else 6

    @property
    def name(self):
        return self._name

    @property
    def type(self):
        return EnvType.SAPIEN_TYPE

    def serialize(self):
        return {"env_name": self._name, "type": self.type,
                "env_kwargs": {"scene_info_path": self.scene_info_path,
                               "robot_urdf_path": self.robot_urdf_path,
                               "eef_link_name": self.eef_link_name,
                               "action_mode": self.action_mode,
                               "action_steps": self.action_steps,
                               "max_steps": self.max_steps,
                               "goal": self.goal,
                               "use_image_obs": self.use_image_obs,
                               "use_depth_obs": self.use_depth_obs}}

    @classmethod
    def deserialize(cls, info, postprocess_visual_obs=True):
        return cls(env_name=info["env_name"],
                   postprocess_visual_obs=postprocess_visual_obs,
                   **info["env_kwargs"])

    @property
    def rollout_exceptions(self):
        return ()

    @property
    def base_env(self):
        return self
