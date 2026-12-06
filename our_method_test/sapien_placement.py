"""기존 Step 3 (airlab_twin 의 RealSceneGenerator._refine_scene_and_resolve_physics) 를 SAPIEN 으로 옮긴 것.

기존 순서 그대로다:
  1. _infer_scene_graph_and_adjust_height   장면 그래프와 높이 조정
  2. _resolve_horizontal_collisions         x 가 큰 물체부터 두 개씩 닿는지 보고 1cm 씩 옮겨 겹침 해소
  3. physics_settle 이 켜져 있으면 physics_settle.settle_scene (관통 해소 + 중력 안착 + 되돌리기),
     꺼져 있으면 _resolve_vertical_placement (0.5cm 씩 내려놓기)
  4. overlay_refine 이 켜져 있으면 overlay_refine.refine_scene 뒤 다시 안착
3, 4 는 physics_settle.py / overlay_refine.py 에 있고 호출은 sapien_scene.build 가 한다.

기존 코드의 OmniGibson 객체 대신 World 가 물체 포즈와 형상을 들고 있다. "닿는지"(Touching) 는 기존처럼
물리 한 스텝을 밟고 접촉이 생겼는지로 판정하고, 밟은 뒤 포즈는 되돌린다 (dump_state / load_state 에 해당).
충돌 형상은 물체 메시를 볼록 조각으로 나눈 것이다 (기존 에셋의 충돌 메시에 해당).
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint

NON_COLLIDABLE_CATEGORIES = {"towel", "rug", "mirror", "picture", "painting", "window", "art"}
CATEGORIES_MUST_ON_FLOOR = {"rug", "carpet"}


class World:
    """물체 이름 -> 포즈와 형상. 기존 코드의 scene.object_registry 가 하던 일을 한다."""

    def __init__(self, objects: dict):
        """objects: name -> {position, orientation_xyzw, vertices (로컬 N x 3), collision_files, category, mount, articulated}"""
        self.objects = objects
        self.names = list(objects)
        self.pos = {n: np.asarray(o["position"], float).copy() for n, o in objects.items()}
        self.quat = {n: np.asarray(o["orientation_xyzw"], float).copy() for n, o in objects.items()}
        self._sim = None

    # --- 형상 ---
    def world_vertices(self, name):
        return self.objects[name]["vertices"] @ Rotation.from_quat(self.quat[name]).as_matrix().T + self.pos[name]

    def aabb(self, name):
        """기존 obj.aabb: 월드 축 정렬 범위 (lower, upper)."""
        vertices = self.world_vertices(name)
        return vertices.min(0), vertices.max(0)

    def bbox_info(self, name):
        """기존 compute_obj_bbox_info."""
        low, high = self.aabb(name)
        local = self.objects[name]["vertices"]
        lo, hi = local.min(0), local.max(0)
        bottom = np.array([[lo[0], lo[1], lo[2]], [hi[0], lo[1], lo[2]], [hi[0], hi[1], lo[2]], [lo[0], hi[1], lo[2]]])
        top = bottom.copy()
        top[:, 2] = hi[2]
        return {"lower": low, "center": (low + high) / 2, "upper": high,
                "bbox_bottom_in_desired_frame": bottom, "bbox_top_in_desired_frame": top,
                "rotation": Rotation.from_quat(self.quat[name]).as_matrix(), "translation": self.pos[name].copy(),
                "articulated": bool(self.objects[name].get("articulated", False)),
                "mount": self.objects[name].get("mount") or {"floor": True, "wall": None}}

    # --- 접촉 판정 ---
    def touching(self, a: str, b: str) -> bool:
        """기존의 keep_still -> visual_only=False -> og.sim.step_physics() -> Touching -> load_state."""
        import sapien

        if self._sim is None:
            scene = sapien.Scene()
            scene.set_timestep(1 / 120)
            bodies = {}
            for name, obj in self.objects.items():
                builder = scene.create_actor_builder()
                for part in obj["collision_files"]:
                    builder.add_convex_collision_from_file(str(part))
                actor = builder.build(name=name)
                body = actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                body.set_disable_gravity(True)
                body.set_kinematic(True)
                bodies[name] = (actor, body)
            self._sim = (scene, bodies)
        scene, bodies = self._sim
        for name, (actor, _) in bodies.items():
            q = self.quat[name]
            actor.set_pose(sapien.Pose(p=self.pos[name], q=[q[3], q[0], q[1], q[2]]))
        for name in (a, b):
            body = bodies[name][1]
            body.set_kinematic(False)
            body.set_linear_velocity([0, 0, 0])
            body.set_angular_velocity([0, 0, 0])
        scene.step()
        hit = False
        for contact in scene.get_contacts():
            if {contact.bodies[0].entity.name, contact.bodies[1].entity.name} == {a, b} and \
                    any(point.separation < 0 for point in contact.points):
                hit = True
                break
        for name in (a, b):
            body = bodies[name][1]
            body.set_linear_velocity([0, 0, 0])
            body.set_angular_velocity([0, 0, 0])
            body.set_kinematic(True)
        return hit

    def poses(self) -> dict:
        return {n: {"position": self.pos[n].tolist(), "orientation_xyzw": self.quat[n].tolist()} for n in self.names}


def _footprint(info):
    vertices = np.concatenate([info["bbox_top_in_desired_frame"], info["bbox_bottom_in_desired_frame"]])
    world = vertices @ info["rotation"].T + info["translation"]
    return MultiPoint(world[:, :2]).convex_hull


def compute_object_z_offset(target_obj_name, sorted_obj_bbox_info):
    """기존 scene_utils.compute_object_z_offset: 방향이 있는 바닥 사각형끼리의 겹침으로 아래 물체를 정한다."""
    names = list(sorted_obj_bbox_info)
    target = sorted_obj_bbox_info[target_obj_name]
    polygon_tar = _footprint(target)
    low_z = target["lower"][2]
    for check in reversed(names[:names.index(target_obj_name)]):   # z 가 높은 것부터
        cand = sorted_obj_bbox_info[check]
        threshold = 0.3 if cand["articulated"] and not target["articulated"] else 0.5
        polygon_cand = _footprint(cand)
        if polygon_tar.intersects(polygon_cand):
            area = polygon_tar.intersection(polygon_cand).area
            if area / polygon_tar.area >= threshold or area / polygon_cand.area >= threshold:
                return check, float(cand["upper"][2] - low_z)
    return "floor", float(-low_z)


def infer_scene_graph_and_adjust_height(world: World, verbose: bool = False):
    """기존 _infer_scene_graph_and_adjust_height."""
    all_obj_bbox_info = {name: world.bbox_info(name) for name in world.names}
    sorted_z = dict(sorted(all_obj_bbox_info.items(), key=lambda item: item[1]["lower"][2]))
    graph = {"floor": {"objOnTop": [], "objBeneath": None, "mount": {"floor": True, "wall": False}}}
    for name in sorted_z:
        beneath, z_offset = compute_object_z_offset(name, sorted_z)
        if world.objects[name].get("category") in CATEGORIES_MUST_ON_FLOOR:
            beneath, z_offset = "floor", float(-sorted_z[name]["lower"][2])
        graph.setdefault(name, {"objOnTop": [], "objBeneath": beneath, "mount": None})
        graph.setdefault(beneath, {"objOnTop": [], "objBeneath": None, "mount": None})
        graph[name]["objBeneath"] = beneath
        graph[beneath]["objOnTop"].append(name)
        mount = sorted_z[name]["mount"]
        graph[name]["mount"] = mount
        if z_offset != 0:
            if not mount.get("floor") and z_offset <= 0:
                continue
            world.pos[name][2] += z_offset
            sorted_z[name].update(world.bbox_info(name))
            if verbose and beneath in sorted_z:
                gap = sorted_z[name]["lower"][2] - sorted_z[beneath]["upper"][2]
                print(f"  height adjust [{name} on {beneath}]: z_offset {z_offset * 1000:+.1f}mm -> gap {gap * 1000:+.1f}mm")
    return graph, all_obj_bbox_info, sorted_z


def resolve_horizontal_collisions(world: World, obj_names: list, graph: dict, verbose: bool = False) -> dict:
    """기존 _resolve_horizontal_collisions."""
    moved = {}
    for index, first in enumerate(obj_names):
        if any(cat in first for cat in NON_COLLIDABLE_CATEGORIES):
            continue
        for second in obj_names[index + 1:]:
            if any(cat in second for cat in NON_COLLIDABLE_CATEGORIES):
                continue
            if second in graph[first]["objOnTop"] or graph[first]["objBeneath"] == second:
                continue
            if not world.touching(first, second):
                continue
            if verbose:
                print(f"Detected collision between {first} and {second}")
            rotation = Rotation.from_quat(world.quat[second]).as_matrix()
            x_dir, y_dir = rotation[:, 0], rotation[:, 1]
            to_first = world.pos[first] - world.pos[second]
            axis = x_dir if abs(x_dir @ to_first) > abs(y_dir @ to_first) else y_dir
            step_dir = -axis if axis @ to_first > 0 else axis
            steps = 0
            while world.touching(first, second):
                world.pos[second] = world.pos[second] + step_dir * 0.01
                steps += 1
            moved.setdefault(second, []).append({"against": first, "moved_m": steps * 0.01})
    return moved


def resolve_vertical_placement(world: World, obj_names: list, graph: dict, all_obj_bbox_info: dict) -> dict:
    """기존 _resolve_vertical_placement (physics_settle 이 꺼져 있을 때만 쓴다)."""
    lowered = {}
    for first in obj_names:
        if any(cat in first for cat in NON_COLLIDABLE_CATEGORIES):
            continue
        beneath = graph[first]["objBeneath"]
        if beneath == "floor" or not all_obj_bbox_info[first]["mount"].get("floor"):
            continue
        if "no_top" in str(world.objects[beneath].get("category", "")) or \
                any(cat in beneath for cat in NON_COLLIDABLE_CATEGORIES):
            continue
        low_z = world.aabb(first)[0][2]
        beneath_low_z = world.aabb(beneath)[0][2]
        if world.touching(first, beneath):
            continue
        steps = 0
        while low_z >= max(0, beneath_low_z) and not world.touching(first, beneath):
            world.pos[first][2] -= 0.005
            low_z -= 0.005
            steps += 1
        world.pos[first][2] += 0.005
        lowered[first] = {"beneath": beneath, "lowered_m": (steps - 1) * 0.005}
    return lowered


def graph_copy(graph: dict) -> dict:
    return deepcopy(graph)
