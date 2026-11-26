"""Fit world-vertical yaw to calibrated predicted depth; reconstructed assets only."""
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.optimize import minimize


def fit_depth_yaw(vertices, faces, uvs, texture, depth, K, cam_pose, rgb, mask, initial_pose,
                  yaw_steps=72, xy_slack=.02):
    """Search yaw about the existing object origin; scale, height and initial tilt stay fixed."""
    from our_method.utils.sam3d_pose_alignment import CropRenderer, _modes, _wrap
    initial_pose = np.asarray(initial_pose, float)
    # Mesh vertices are already centered at the USD origin and scaled in meters.
    oriented = np.asarray(vertices) @ initial_pose[:3, :3].T
    info = {'intrinsics': {'matrix': np.asarray(K).tolist()},
            'camera': {'position': cam_pose[0], 'orientation': cam_pose[1]}}
    rd = CropRenderer(oriented, np.asarray(faces), uvs, texture, depth, info, rgb, mask)
    valid = rd.obs_mask & rd.obs_valid
    if valid.sum() < 25:
        raise ValueError('Insufficient segmented calibrated depth for yaw registration')
    observed = rd.cam_pos + rd.dw[valid] * (rd.obs_depth[valid]/rd.fwd_len[valid])[:, None]
    center = np.median(observed, axis=0)
    distances = np.linalg.norm(observed-center, axis=1)
    observed = observed[distances <= np.percentile(distances, 98)]
    tree = cKDTree(observed)
    origin = initial_pose[:3, 3].copy()
    clip = max(.015, .12 * float(np.linalg.norm(np.ptp(vertices, axis=0))))

    def evaluate(yaw, t, center_iterations=0):
        t = np.asarray(t).copy()
        for _ in range(center_iterations):
            render = rd.render(yaw, t, color=False)
            overlap = render['hit'] & rd.obs_mask & rd.obs_valid
            if overlap.sum() < 15:
                break
            p = rd.cam_pos + rd.dw[overlap]*(rd.obs_depth[overlap]/rd.fwd_len[overlap])[:, None]
            delta = np.median(p-render['points'][overlap], axis=0)
            t[:2] = np.clip(t[:2]+delta[:2], origin[:2]-xy_slack, origin[:2]+xy_slack)
        render = rd.render(yaw, t)
        _, terms = rd.score(render)
        visible = render['hit'] & (rd.obs_mask | ~rd.obs_valid | (render['depth'] <= rd.obs_depth+.01))
        points = render['points'][visible]
        if len(points) < 15:
            pc = 1.
        else:
            # Bidirectional distances prevent an unrelated visible face from matching a small subset.
            points = points[::max(1,len(points)//1500)]
            pc = float((np.minimum(tree.query(points)[0],clip).mean()
                      + np.minimum(cKDTree(points).query(observed)[0],clip).mean())/(2*clip))
        cost = (1-terms['iou']) + .5*terms['depth'] + .35*pc + .15*terms['color']
        return float(cost), t, dict(terms, pointcloud=pc)

    yaws = np.linspace(-np.pi, np.pi, yaw_steps, endpoint=False)
    scores = [evaluate(yaw, origin, 2) for yaw in yaws]
    costs = np.array([s[0] for s in scores])
    candidates = []
    for i in _modes(yaws, costs, k=4):
        t = scores[i][1]
        x0 = np.array([yaws[i],t[0],t[1]])
        def objective(x):
            if np.any(np.abs(x[1:]-origin[:2])>xy_slack):
                return 100+float(np.linalg.norm(x[1:]-origin[:2]))
            return evaluate(x[0], [x[1],x[2],origin[2]])[0]
        result = minimize(objective,x0,method='Nelder-Mead',options={
            'initial_simplex':x0+np.array([[0,0,0],[np.radians(3),0,0],[0,.002,0],[0,0,.002]]),
            'maxiter':100,'xatol':1e-4,'fatol':1e-5})
        x = result.x if result.fun<scores[i][0] else x0
        cost,t,terms = evaluate(x[0],[x[1],x[2],origin[2]])
        candidates.append({'yaw_delta_deg':float(np.degrees(_wrap(x[0]))),
                           'position':t.tolist(),'cost':cost,'terms':terms})
    candidates.sort(key=lambda c:c['cost'])
    best = candidates[0]
    pose = initial_pose.copy()
    pose[:3,:3] = Rotation.from_euler('z',best['yaw_delta_deg'],degrees=True).as_matrix() @ initial_pose[:3,:3]
    pose[:3,3] = best['position']
    report = dict(best,method='calibrated_predicted_depth_yaw_registration',axis='world_z / support normal',
                  scale_changed=False,height_changed=False,vlm_yaw_used=False,
                  ambiguous=bool(len(candidates)>1 and candidates[1]['cost']-best['cost']<.02),
                  candidates=candidates,curve={'yaw_delta_deg':np.degrees(yaws).tolist(),'cost':costs.tolist()},
                  depth_pixels=int(valid.sum()))
    return pose, report


def register_reference_yaws(scene, selected, source_pool, reference, calibrated, K, initial_poses, out, cfg):
    """Use the image-derived reconstructed mesh, never native task/object assets or GT poses."""
    import json
    root = Path(out)
    rgb = cv2.imread(reference['image'])[:,:,::-1]
    # The failed image is 256x256; avoid interpolating it into fictitious high-resolution evidence.
    h,w = rgb.shape[:2]
    camera_K = np.asarray(K).copy()
    camera_K[0] *= w/calibrated.shape[1]
    camera_K[1] *= h/calibrated.shape[0]
    depth = cv2.resize(calibrated,(w,h),interpolation=cv2.INTER_LINEAR)
    poses,reports = {},{}
    for name in selected:
        obj = scene['objects'][name]
        mesh_path = Path(source_pool)/'_build'/f"{obj['model']}.npz"
        with np.load(mesh_path) as mesh:
            vertices = mesh['verts'].copy()
            # build_og_usd places the mesh AABB center at the object's USD origin.
            vertices -= (vertices.min(0)+vertices.max(0))/2
            vertices *= np.asarray(obj['scale'])
            faces,uvs = mesh['faces'].copy(),mesh['uvs'].copy()
        tex_path = Path(source_pool)/'og_dataset/objects'/obj['category']/obj['model']/'usd/textures'/f"{obj['model']}_albedo.png"
        texture = cv2.imread(str(tex_path))
        texture = texture[:,:,::-1] if texture is not None else None
        mask = cv2.imread(reference['masks'][name],cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)>127
        pose,report = fit_depth_yaw(vertices,faces,uvs,texture,depth,camera_K,scene['cam_pose'],rgb,mask,
                                  initial_poses[name],yaw_steps=cfg.get('yaw_steps',72),xy_slack=cfg.get('xy_slack_m',.02))
        poses[name],reports[name] = pose.tolist(),report
        print(f"[F3 depth yaw] {name}: {report['yaw_delta_deg']:+.1f} deg, IoU={report['terms']['iou']:.3f}, ambiguous={report['ambiguous']}",flush=True)
    (root/'depth_yaw_registration.json').write_text(json.dumps(reports,indent=2))
    return poses,reports
