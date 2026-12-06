"""기존 our_method/utils/physics_settle.py (airlab_twin) 를 SAPIEN 으로 옮긴 것. 순서와 설정값은 기존과 같다.

settle_scene(world, graph, cfg):
1. 관통 해소: 받침 물체 위에 놓인 물체를 아래에서 위 순서로 돌며, 범위 상자 아랫면이 받침 윗면 + lift_margin_m 에
   오도록 올리거나 내린다. 위에 얹힌 물체도 같은 만큼 함께 움직인다. 시뮬레이션을 돌리지 않고 범위 상자만 쓴다.
2. 중력 안착: fixed_categories 와 벽 부착 물체만 고정하고 나머지는 동적 물체로 두고 steps 만큼 시뮬레이션한다.
3. 안정성 검사: check_steps 만큼 더 돌려 이동량이 stable_* 이하인지 본다.
4. 원래 위치 유지: 안착 전 대비 xy, yaw 변화가 xy_tol_m / yaw_tol_deg 를 넘으면 경고하고, revert_xy_yaw 가 켜져 있으면
   그 물체는 안착 전 xy·자세로 되돌리고 높이만 안착 결과를 쓴다.
5. 결과 기록: world 의 포즈를 최종 포즈로 갱신한다.

기존 코드는 og.sim.step() 한 번이 1/30 초(물리 1/120 초 네 번)다. 여기서도 한 스텝을 1/120 초 네 번으로 밟는다.
그릇 안 내용물(placement == "inside")과 parent_object 는 SAPIEN 포팅본의 씬 정보에 없어 해당 분기는 쓰이지 않는다.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

PHYSICS_SETTLE_DEFAULTS = {
    "enabled": False,
    "steps": 300,
    "check_steps": 150,
    "fixed_categories": ["white_table"],
    "lift_margin_m": 0.001,
    "xy_tol_m": 0.02,
    "yaw_tol_deg": 5.0,
    "revert_xy_yaw": True,
    "revert_tipped_pose": False,
    "stable_xy_m": 0.01,
    "stable_z_m": 0.005,
    "stable_yaw_deg": 3.0,
    "tilt_warn_deg": 30.0,
}
SUBSTEPS = 4          # og.sim.step() 한 번 = 물리 1/120 초 네 번


def resolve_cfg(cfg):
    if cfg is None or cfg is False:
        return None
    if cfg is True:
        cfg = {"enabled": True}
    cfg = {**PHYSICS_SETTLE_DEFAULTS, **dict(cfg)}
    return cfg if cfg["enabled"] else None


def yaw_tilt(quat):
    m = Rotation.from_quat(np.asarray(quat)).as_matrix()
    return float(np.arctan2(m[1, 0], m[0, 0])), float(np.arccos(np.clip(m[2, 2], -1.0, 1.0)))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def supports_of(world, graph):
    return {name: g.get("objBeneath") for name, g in graph.items() if name in world.objects}


def is_fixed(obj, fixed_categories):
    mount = obj.get("mount") or {}
    return obj.get("category") in fixed_categories or bool(mount.get("wall"))


def _support_order(names, sup):
    children = {n: [] for n in names}
    roots = []
    for n in names:
        s = sup.get(n)
        if s in children and s != n:
            children[s].append(n)
        else:
            roots.append(n)
    order, q = [], deque(roots)
    while q:
        n = q.popleft()
        order.append(n)
        q.extend(children[n])
    order += [n for n in names if n not in order]
    return order, children


def _descendants(name, children):
    out, q = [], deque(children.get(name, []))
    while q:
        n = q.popleft()
        if n not in out and n != name:
            out.append(n)
            q.extend(children.get(n, []))
    return out


def resolve_penetration(world, sup, cfg):
    """1 단계. 범위 상자로 받침 물체 윗면에 맞춘다."""
    order, children = _support_order(world.names, sup)
    margin = cfg["lift_margin_m"]
    res = {}
    for name in order:
        s = sup.get(name)
        lo = world.aabb(name)[0][2]
        if s in world.objects and s != name:
            top = world.aabb(s)[1][2]
        else:
            s, top = "floor", 0.0
        target_gap = 0.0 if (s == "floor" or is_fixed(world.objects[name], cfg["fixed_categories"])) else margin
        gap = float(lo - top)
        dz = target_gap - gap
        res[name] = {"support": s, "gap_before": gap, "dz": dz}
        if abs(dz) < 1e-5:
            continue
        for n in [name] + _descendants(name, children):
            world.pos[n][2] += dz
        if abs(gap) > 0.002:
            print(f"[physics_settle] {name} on {s}: gap {gap * 1000:+.1f}mm -> {target_gap * 1000:+.1f}mm "
                  f"(dz {dz * 1000:+.1f}mm, {len(_descendants(name, children))} on top move together)")
    return res


def _delta(p0, p1):
    (a, qa), (b, qb) = p0, p1
    ya, ta = yaw_tilt(qa)
    yb, tb = yaw_tilt(qb)
    return {"dxy": float(np.linalg.norm(b[:2] - a[:2])), "dz": float(b[2] - a[2]),
            "dyaw_deg": float(np.rad2deg(abs(wrap(yb - ya)))), "dtilt_deg": float(np.rad2deg(abs(tb - ta)))}


def _dynamic_scene(world, fixed_categories):
    """기존 load_scene(mode="dynamic"): 충돌을 켜고 fixed_categories / 벽 부착 물체만 고정한다."""
    import sapien

    scene = sapien.Scene()
    scene.set_timestep(1 / 120)
    ground = scene.create_actor_builder()
    ground.add_box_collision(pose=sapien.Pose(p=[0, 0, -0.01]), half_size=[20, 20, 0.01])
    ground.build_static(name="collision_ground")
    actors = {}
    for name, obj in world.objects.items():
        builder = scene.create_actor_builder()
        for part in obj["collision_files"]:
            builder.add_convex_collision_from_file(str(part))
        actor = builder.build_kinematic(name=name) if is_fixed(obj, fixed_categories) else builder.build(name=name)
        q = world.quat[name]
        actor.set_pose(sapien.Pose(p=world.pos[name], q=[q[3], q[0], q[1], q[2]]))
        actors[name] = actor
    return scene, actors


def _poses(actors):
    return {n: (np.asarray(a.pose.p, float).copy(), np.asarray(a.pose.q, float)[[1, 2, 3, 0]].copy()) for n, a in actors.items()}


def settle_scene(world, graph, cfg):
    """world 의 포즈를 관통 해소 + 중력 안착 결과로 갱신한다. 반환: report"""
    names = world.names
    sup = supports_of(world, graph)
    report = {"cfg": cfg, "objects": {n: {} for n in names}, "warnings": []}

    # 1. 관통 해소 (범위 상자)
    lift = resolve_penetration(world, sup, cfg)
    for n in names:
        report["objects"][n]["lift"] = lift.get(n)

    # 2. 중력 안착
    scene, actors = _dynamic_scene(world, cfg["fixed_categories"])
    pre = {n: (world.pos[n].copy(), world.quat[n].copy()) for n in names}
    for _ in range(cfg["steps"] * SUBSTEPS):
        scene.step()
    mid = _poses(actors)

    # 3. 안정성 검사
    for _ in range(cfg["check_steps"] * SUBSTEPS):
        scene.step()
    post = _poses(actors)

    for n in names:
        r = report["objects"][n]
        r["settle"] = _delta(pre[n], mid[n])
        r["check"] = _delta(mid[n], post[n])
        r["stable"] = (r["check"]["dxy"] <= cfg["stable_xy_m"] and abs(r["check"]["dz"]) <= cfg["stable_z_m"]
                       and r["check"]["dyaw_deg"] <= cfg["stable_yaw_deg"])
        total = _delta(pre[n], post[n])
        r["total"] = total
        final_pos, final_quat = post[n]
        r["reverted_xy_yaw"] = False
        r["reverted_full_pose"] = False
        if total["dxy"] > cfg["xy_tol_m"] or total["dyaw_deg"] > cfg["yaw_tol_deg"]:
            msg = (f"{n}: moved xy {total['dxy'] * 100:.1f}cm, yaw {total['dyaw_deg']:.1f} deg while settling "
                   f"(z {total['dz'] * 1000:+.1f}mm, tilt {total['dtilt_deg']:.1f} deg)")
            if cfg["revert_xy_yaw"]:
                final_pos = np.array([pre[n][0][0], pre[n][0][1], final_pos[2]])
                final_quat = pre[n][1]
                r["reverted_xy_yaw"] = True
                msg += " -> xy and orientation reverted, height kept"
            report["warnings"].append(msg)
            print(f"[physics_settle] {msg}")
        if total["dtilt_deg"] > cfg["tilt_warn_deg"]:
            msg = f"{n}: tilted {total['dtilt_deg']:.0f} deg while settling (may have fallen over)"
            if cfg.get("revert_tipped_pose", False):
                final_pos, final_quat = pre[n]
                r["reverted_full_pose"] = True
                msg += " -> image-aligned pose and height kept (physical stability not validated)"
            report["warnings"].append(msg)
            print(f"[physics_settle] {msg}")
        r["final_pose_physics_validated"] = not r["reverted_full_pose"]
        if not r["stable"]:
            msg = (f"{n}: during the {cfg['check_steps']}-step stability check moved xy {r['check']['dxy'] * 100:.1f}cm, "
                   f"z {r['check']['dz'] * 1000:+.1f}mm, yaw {r['check']['dyaw_deg']:.1f} deg")
            report["warnings"].append(msg)
            print(f"[physics_settle] {msg}")
        world.pos[n], world.quat[n] = np.asarray(final_pos, float), np.asarray(final_quat, float)

    for n in names:
        r = report["objects"][n]
        lf = r["lift"]
        print(f"[physics_settle] {n:24s} lift {(lf['dz'] if lf else 0) * 1000:+6.1f}mm  "
              f"settle dxy {r['total']['dxy'] * 1000:5.1f}mm dz {r['total']['dz'] * 1000:+6.1f}mm "
              f"dyaw {r['total']['dyaw_deg']:4.1f} deg  stable={r['stable']}"
              + ("  (xy, yaw reverted)" if r["reverted_xy_yaw"] else ""))
    return to_builtin(report)


def to_builtin(x):
    if isinstance(x, dict):
        return {k: to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x
