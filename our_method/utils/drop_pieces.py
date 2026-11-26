"""
drop_pieces.py — Step 3: 같은 조각 여러 개(그릇 안의 파 9개, 만두 3개)를 대표 에셋 하나로 개수만큼 그릇에 떨어뜨린다.

Step 1.5 는 조각 그룹마다 대표 하나만 SAM3D 로 만들고 <pool>/drop_groups.json 에 개수를 적는다
(내용물이 하나인 그룹 - 라면 블록, 스프 - 도 count 1 로 적어 그릇 안에 떨어뜨린다)
(sam3d_asset_generation.py). 대표가 아닌 조각 검출은 Step 2/3 에서 빠진다 (gaia.py).
여기서는 물리 안착(physics_settle) 직전에:
  - 대표 조각(이미 정렬 pose 로 놓임)과 복제본을 그릇 윗면 위에 겹치지 않게 층층이 띄워 놓고 (yaw 는 무작위)
  - placement "inside", parent_object <그릇> 으로 표시한다
그러면 settle_scene 이 관통 해소에서 이 물체들을 건너뛰고 중력으로 그릇 안에 떨어뜨린 뒤, 그릇 안에 남았는지 검사한다.
"""
import json
import os

import numpy as np
import torch as th
from loguru import logger as log

import omnigibson as og
from omnigibson.objects import DatasetObject
import our_method.utils.transform_utils as T
from our_method.utils.physics_settle import tf_from_cam


SINGLE_START_FRAC = 0.4     # 하나짜리 내용물을 그릇 높이의 이 비율 지점(바닥 기준)에서 떨어뜨린다


def load_groups(pool_root):
    p = os.path.join(pool_root, "drop_groups.json") if pool_root else None
    return json.load(open(p)) if p and os.path.exists(p) else []


def _np(v):
    return v.cpu().detach().numpy() if hasattr(v, "cpu") else np.asarray(v)


def spawn_drop_copies(scene, scene_info, groups, seed=0, gap_m=0.004):
    """
    Args:
        scene: load_cousin_scene 으로 올린 씬 (visual_only). 복제본을 여기에 추가한다
        scene_info (dict): final_scene_info. 복제본 항목을 추가하고 대표 항목을 고친다
        groups (list of dict): [{"rep": 대표 검출, "container": 그릇 검출, "count": 개수, "members": [...]}]

    Returns:
        list of str: 떨어뜨릴 물체 이름 (대표 + 복제본)
    """
    rng = np.random.default_rng(seed)
    cam_pose = scene_info["cam_pose"]
    dropped = []
    for g in groups:
        rep, cont, count = g["rep"], g["container"], int(g["count"])
        objs = scene_info["objects"]
        if rep not in objs or cont not in objs:
            log.warning(f"[drop] {rep} 또는 그릇 {cont} 가 씬에 없다 -> 건너뜀")
            continue
        c = scene.object_registry("name", cont)
        r = scene.object_registry("name", rep)
        clo, chi = _np(c.aabb[0]), _np(c.aabb[1])
        ext = _np(r.aabb_extent)
        center = (clo[:2] + chi[:2]) / 2
        # 그릇 안쪽 반폭의 60% 안에 격자로 놓는다. 한 층에 들어가는 만큼 놓고 다음 층은 위로
        inner = 0.6 * (chi[:2] - clo[:2]) / 2
        step = max(ext[0], ext[1]) * 1.1 + gap_m
        nx = max(1, int(2 * inner[0] // step) + 1)
        ny = max(1, int(2 * inner[1] // step) + 1)
        per_layer = nx * ny
        xs = (np.arange(nx) - (nx - 1) / 2) * step
        ys = (np.arange(ny) - (ny - 1) / 2) * step
        cells = [(x, y) for x in xs for y in ys]
        names = [rep] + [f"{rep}_drop{k}" for k in range(1, count)]
        rinfo = objs[rep]
        if count == 1:
            # 하나짜리 내용물(라면 블록, 스프): 정렬 방향(세운 라면 등)은 그대로 두고 그릇 가운데, 그릇 높이의
            # SINGLE_START_FRAC 지점에서 떨어뜨린다 (안쪽 바닥은 바깥 바닥보다 높고, 너무 낮으면 벽과 겹친다)
            q = _np(r.get_position_orientation()[1])
            pos = np.array([center[0], center[1], clo[2] + SINGLE_START_FRAC * (chi[2] - clo[2]) + ext[2] / 2])
            with og.sim.stopped():
                r.set_position_orientation(th.tensor(pos, dtype=th.float), th.tensor(q, dtype=th.float))
            objs[rep]["tf_from_cam"] = tf_from_cam(pos, q, cam_pose)
            objs[rep].update(placement="inside", parent_object=cont, drop_group=rep)
            og.sim.step()
            dropped.append(rep)
            log.info(f"[drop] {rep} -> {cont} 안에 (정렬 방향 유지, 그릇 높이 {SINGLE_START_FRAC:.0%} 에서 떨어뜨림)")
            continue
        with og.sim.stopped():
            for k, n in enumerate(names):
                layer, cell = divmod(k, per_layer)
                x, y = cells[cell]
                pos = np.array([center[0] + x, center[1] + y,
                                chi[2] + gap_m + ext[2] / 2 + layer * (ext[2] + gap_m)])
                quat = T.euler2quat(np.array([0.0, 0.0, rng.uniform(-np.pi, np.pi)]))
                if n != rep:
                    o = DatasetObject(name=n, category=rinfo["category"], model=rinfo["model"], visual_only=True,
                                      scale=rinfo["scale"])
                    scene.add_object(o)
                    objs[n] = {k2: v for k2, v in rinfo.items() if k2 not in ("sam3d_aligned",)}
                else:
                    o = r
                o.set_position_orientation(th.tensor(pos, dtype=th.float), th.tensor(quat, dtype=th.float))
                objs[n]["tf_from_cam"] = tf_from_cam(pos, quat, cam_pose)
                objs[n]["placement"] = "inside"
                objs[n]["parent_object"] = cont
                objs[n]["drop_group"] = rep
        og.sim.step()
        dropped += names
        log.info(f"[drop] {rep} x{count} -> {cont} 위에서 떨어뜨린다 (한 층 {per_layer}개, {len(names)}개)")
    return dropped
