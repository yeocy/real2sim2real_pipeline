
# --- Standard library imports ---
import os
import re
import json
import multiprocessing
from pathlib import Path
from copy import deepcopy

# --- Third-party imports ---
import torch
import numpy as np
from PIL import Image
import cv2
import open3d as o3d
import matplotlib.pyplot as plt
from skimage import morphology
from loguru import logger as log

# --- Project imports ---
from torchvision.ops.boxes import box_convert
from groundingdino.util.inference import load_image
import our_method.utils.transform_utils as T
from our_method.models.gpt import GPT
from our_method.models.perspective_fields import PerspectiveFields
from our_method.models.depth_anything_v2 import DepthAnythingV2
from our_method.models.unidepth_v2 import UniDepthV2Wrapper
from our_method.utils.processing_utils import (
    prepare_output_dir,
    create_polygon_from_vertices,
    NumpyTorchEncoder,
    filter_large_masks,
    unprocess_depth_linear,
    process_depth_linear,
    compute_point_cloud_from_depth,
    annotate,
    mask_intersection_area,
    mask_area,
    shrink_mask,
    denoise_obj_point_cloud,
    distance_to_plane,
    get_aabb_vertices,
    project_vertices_to_plane,
    get_possible_obj_on_wall,
)



class RealWorldExtractor:
    """
    Step 1 of the pipeline: From a single RGB image, segment objects and estimate depth.
    One call = one run. Intermediate results are stored on self.*.
    """


    FLOOR_CATEGORY = "floor"
    POLYGON_RELATIVE_INTERSECTION_THRESHOLD = 0.97
    POLYGON_RELATIVE_AREA_THRESHOLD = 0.9
    OBJ_MASK_INTERSECT_AREA_THRESHOLD = 0.8
    # SAM multimask 후보 중 무엇을 물체 마스크로 쓸지.
    #   "best_score"          SAM 예측 IoU 1등 (겹쳐 놓인 물체를 분리한다)
    #   "union_two_smallest"  면적 작은 두 개를 OR (2026-10 이전 동작)
    SAM_MASK_SELECTION = "best_score"
    # 재캡션용 크롭의 배경색. 검정이면 어두운 물체(검은 인덕션)가 배경에 묻힌다.
    RECAPTION_BG_COLOR = (130, 130, 130)
    # 빠진 물체 복구 (_recover_missed_objects)
    RECOVER_ROUNDS = 2                 # GPT 에게 "박스 없는 물체" 를 묻는 횟수 (새로 찾은 게 없으면 멈춘다)
    RECOVER_CROP_PAD = 3.0             # GPT 박스 주변을 박스 크기의 이 배수만큼 넓혀 자른다 (GPT 박스는 수십 px 어긋난다)
    RECOVER_CROP_MIN_PX = 320          # 자른 영역의 최소 크기
    RECOVER_BOX_THRESHOLD = 0.2        # 크롭 재검출의 GroundingDINO 박스/텍스트 기준 (전체 검출 0.3/0.25 보다 낮춘다)
    RECOVER_MAX_BOX_RATIO = 4.0        # 재검출 박스가 GPT 박스 면적의 이 배수보다 크면 다른 영역(테이블 등)으로 본다
    RECOVER_MAX_AREA = 0.2             # 복구 마스크가 이미지의 이 비율보다 크면 버린다 (물체가 아님)
    RECOVER_DUP_OVERLAP = 0.5          # 기존 마스크와 이 비율 이상 겹치면 이미 검출된 물체로 본다
    RECOVER_DUP_SIZE_RATIO = 4.0       # 단, 새 마스크보다 이 배수 이하로 큰 기존 마스크만 비교한다 (큰 영역은 중복 아님)


    def __init__(self, feature_matcher, gpt=None, verbose: bool = False):
        self.fm = feature_matcher
        self.fm.eval()
        self.verbose = verbose
        self.device = self.fm.device
        self.gpt = gpt


    def __call__(
        self,
        input_path,
        input_depth_path,
        captions=None,
        camera_intrinsics_matrix=None,
        camera_info=None,
        depth_image=None,
        depth_model="UniDepthV2",
        depth_max_limit=20.0,
        filter_backsplash=True,
        infer_mounting_type=True,
        infer_aligned_wall=True,
        recover_missed_objects=True,
        refine_contents=False,
        save_dir=None,
        visualize=False,
    ):
        self.input_path = input_path
        self.input_depth_path = input_depth_path
        self.depth_model = depth_model
        self.depth_max_limit = depth_max_limit
        self.filter_backsplash = filter_backsplash
        self.infer_mounting_type = infer_mounting_type
        self.infer_aligned_wall = infer_aligned_wall
        self.recover_missed_objects = recover_missed_objects
        self.refine_contents = refine_contents
        self.camera_intrinsics_matrix = camera_intrinsics_matrix
        self.camera_info = camera_info
        self.captions = captions
        self.visualize = visualize
        self.save_dir = prepare_output_dir(self.input_path, save_dir, "step_1_output")
        self._load_and_resize_image()

        if self.verbose:
            log.info(f"Extracting real-world info from image {self.input_path}...")
        self._infer_captions_if_needed()
        if self.captions is None:
            return False, None

        self._segment_floor_wall()
        if self.segmentation_dir is None:
            return False, None

        self._estimate_depth()
        self._estimate_intrinsics()
        self._compute_floor_plane_and_pc()
        self._estimate_wall_planes()

        self._parse_detected_objects()
        if self.verbose:
            log.info(f"Detected parsed unique object categories: {self.detected_objs}")

        self._predict_boxes_with_gsam()
        self._postprocess_boxes_and_masks()
        if self.recover_missed_objects and self.gpt is not None:
            self._recover_missed_objects()
        self.content_groups = None
        if self.refine_contents and self.gpt is not None:
            self._refine_container_contents()

        self._assign_object_names()
        if self.content_groups is not None:
            self._save_content_groups()
        if self.verbose:
            log.info(f"Remaining phrases after pruning: {self.phrases}")
            log.info(f"Object names: {self.names}")
            log.debug("Sub-Step 6. Re-prompt GPT to align original caption with GSAMv2's caption")

        self._compute_z_direction_and_tilt()

        self._refine_objects_with_gpt()
        if self.phrases_recaptioned is None:
            return False, None

        if self.visualize:
            self._visualize_objects_and_walls()

        self._infer_mounting_and_alignment()
        if self.mount_info is None:
            return False, None

        if self.verbose:
            log.info(f"Initial phrases: {self.phrases}")
            log.info(f"Final phrases after recaption: {self.phrases_recaptioned}")
            log.info("\nUpdating articulated object door / drawer count...\n")

        self._update_articulation_counts()
        if self.articulation_counts is None:
            return False, None

        self._save_outputs()

        if self.verbose:
            log.info(f"Saved extracted information to {self.detected_categories_path}")
            log.success("Completed Real World Extraction!")

        return True, self.step_1_output_path


    def _run_o3d_vis(self, fn):
        p = multiprocessing.Process(target=fn)
        p.start()
        p.join()

    def _prepare_output_dir(self, input_path, save_dir):
        if save_dir is None:
            save_dir = os.path.dirname(input_path)
        save_dir = os.path.join(save_dir, "step_1_output")
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        return save_dir

    def _load_and_resize_image(self, target_long_edge=1600):
        raw_rgb = Image.open(self.input_path).convert("RGB")
        raw_width, raw_height = raw_rgb.size

        if raw_width > raw_height:
            new_width = target_long_edge
            new_height = int((target_long_edge / raw_width) * raw_height)
            scale_factor = target_long_edge / raw_width
        else:
            new_height = target_long_edge
            new_width = int((target_long_edge / raw_height) * raw_width)
            scale_factor = target_long_edge / raw_height

        resized_rgb = raw_rgb.resize((new_width, new_height), Image.BICUBIC)

        name_seg = self.input_path.split(".")
        name_seg[-2] += "_resize"
        self.input_path = ".".join(name_seg)
        resized_rgb.save(self.input_path)

        if self.verbose:
            log.info(
                f"Input image ({raw_width}, {raw_height}) resized to "
                f"({new_width}, {new_height})"
            )
            log.info(f"Saved resized image to {self.input_path}")

        self.rgb = np.array(resized_rgb)
        self.new_width = new_width
        self.new_height = new_height
        self.scale_factor = scale_factor

    def _infer_captions_if_needed(self):
        if self.captions is not None:
            return

        if self.verbose:
            log.debug("Sub-Step 0. Use GPT to infer objects")

        payload = self.gpt.payload_get_object_caption(img_path=self.input_path)
        resp = self.gpt(payload=payload, verbose=self.verbose)
        if resp is None:
            self.captions = None
            return

        self.captions = set(self.gpt.extract_captions(gpt_text=resp))
        if self.verbose:
            log.info(f"Detected raw object captions: {self.captions}")

    def _segment_floor_wall(self):
        if self.verbose:
            log.debug("Sub-Step 1. Compute segmentation masks for floor, backsplash, walls")

        segmentation_dir = f"{self.save_dir}/segmented_objects"
        Path(segmentation_dir).mkdir(parents=True, exist_ok=True)

        _, floor_mask_paths = self.fm.compute_segmentation_mask(
            input_category="floor",
            input_img_fpath=self.input_path,
            save_dir=f"{segmentation_dir}/floor",
        )
        _, backsplash_mask_paths = self.fm.compute_segmentation_mask(
            input_category="backsplash",
            input_img_fpath=self.input_path,
            save_dir=f"{segmentation_dir}/backsplash",
        )
        _, wall_mask_paths = self.fm.compute_segmentation_mask(
            input_category="wall",
            input_img_fpath=self.input_path,
            save_dir=f"{segmentation_dir}/wall",
            multi_results=True,
        )

        assert len(floor_mask_paths) == 1, "Got more than one floor segmentation!"
        floor_mask_path = floor_mask_paths[0]

        if self.filter_backsplash:
            filtered_wall_mask_paths = []
            for cand_mask_path in backsplash_mask_paths + wall_mask_paths:
                color_mask_path = cand_mask_path.replace("_mask.png", "_nonprojected.png")
                mask = np.array(Image.open(cand_mask_path))
                color_mask_img = self.rgb * np.expand_dims(mask, axis=-1)
                Image.fromarray(color_mask_img).save(color_mask_path)

                payload = self.gpt.payload_filter_wall(
                    img_path=self.input_path,
                    candidate_fpath=color_mask_path,
                )
                resp = self.gpt(payload=payload, verbose=self.verbose)
                if resp is None:
                    self.segmentation_dir = None
                    self.floor_mask_path = None
                    self.raw_wall_mask_paths = None
                    return

                if "y" in resp:
                    filtered_wall_mask_paths.append(cand_mask_path)
                elif "n" not in resp:
                    raise ValueError(
                        f"Got invalid response! Valid options are: [y, n], got: {resp}"
                    )
        else:
            filtered_wall_mask_paths = backsplash_mask_paths + wall_mask_paths

        raw_wall_mask_paths = filter_large_masks(filtered_wall_mask_paths)
        color_wall_mask_paths = [
            p.replace("_mask.png", "_nonprojected.png") for p in raw_wall_mask_paths
        ]

        if self.verbose:
            log.info(f"Filtered Wall/Backsplash Masks: {color_wall_mask_paths}")

        self.segmentation_dir = segmentation_dir
        self.floor_mask_path = floor_mask_path
        self.raw_wall_mask_paths = raw_wall_mask_paths

    def _estimate_intrinsics(self):
        if self.camera_intrinsics_matrix is None:
            if self.verbose:
                log.info("No K intrinsics matrix given, estimating...")
            intrinsics_estimator = PerspectiveFields(device=self.device)
            intrinsics = intrinsics_estimator.estimate_camera_intrinsics(
                input_path=self.input_path
            )
            intrinsics_estimator.to("cpu")
            del intrinsics_estimator
            self.camera_intrinsics_matrix = np.array(intrinsics)
        else:
            K = self.camera_intrinsics_matrix.copy()
            K[0, 0] *= self.scale_factor
            K[1, 1] *= self.scale_factor
            K[0, 2] *= self.scale_factor
            K[1, 2] *= self.scale_factor
            self.camera_intrinsics_matrix = K
        
        if self.verbose:
            log.info(
                f"Camera intrinsics scaled by factor {self.scale_factor:.4f}, "
                f"K matrix:\n{self.camera_intrinsics_matrix}"
            )


    def _estimate_depth(self):
        use_gt_depth = self.input_depth_path is not None and os.path.exists(self.input_depth_path)
        if self.verbose:
            if use_gt_depth:
                log.debug(f"Sub-Step 2. Load GT depth map from {self.input_depth_path}")
            else:
                log.debug(f"Sub-Step 2. Run {self.depth_model} to extract synthetic depth map")
                log.info("Estimating depth map...")

        depth_path = f"{self.save_dir}/step_1_depth.png"
        depth_limits = np.array([0, self.depth_max_limit])

        if use_gt_depth:
            depth = np.load(self.input_depth_path)
            output_shape = (self.new_height, self.new_width)
            depth_image = process_depth_linear(
                depth=depth,
                in_limits=depth_limits,
                out_shape=output_shape,
            )
            Image.fromarray(depth_image).save(depth_path)
            if self.verbose:
                log.info(
                    f"Loaded depth image from {self.input_depth_path}, "
                    f"shape: {depth_image.shape}, dtype: {depth_image.dtype}"
                )
        else:
            if self.depth_model == "DepthAnythingV2":
                depth_estimator = DepthAnythingV2(device=self.device)
                depth_image = depth_estimator.estimate_depth_linear(
                    input_path=self.input_path,
                    output_path=depth_path,
                    depth_limits=depth_limits,
                )
                depth_estimator.to("cpu")
                del depth_estimator
            elif self.depth_model == "UniDepthV2":
                depth_estimator = UniDepthV2Wrapper(device=self.device)
                self.camera_intrinsics_matrix, depth_image = depth_estimator.estimate_depth_and_intrinsic_linear(
                    input_path=self.input_path,
                    output_path=depth_path,
                    depth_limits=depth_limits,
                )
                self.scale_factor = 1.0
                depth_estimator.to("cpu")
                del depth_estimator
            else:
                log.warning(f"Unknown depth model {self.depth_model}, defaulting to UniDepthV2")
                depth_estimator = UniDepthV2Wrapper(device=self.device)
                depth_image = depth_estimator.estimate_depth_and_intrinsic_linear(
                    input_path=self.input_path,
                    output_path=depth_path,
                    depth_limits=depth_limits,
                )
                depth_estimator.to("cpu")
                del depth_estimator

        if self.verbose:
            log.info(f"Depth image shape: {depth_image.shape}, dtype: {depth_image.dtype}")

        self.depth_path = depth_path
        self.depth_limits = depth_limits

    def _compute_floor_plane_and_pc(self):
        if self.verbose:
            log.debug("Sub-Step 3. Compute z-direction given segmented floor plane")

        floor_mask = np.array(Image.open(self.floor_mask_path))
        depth = unprocess_depth_linear(
            np.array(Image.open(self.depth_path)),
            out_limits=self.depth_limits,
        )
        pc = compute_point_cloud_from_depth(depth=depth, K=self.camera_intrinsics_matrix)

        if self.visualize:
        # if True:
            def vis():
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pc.reshape(-1, 3))
                pcd.colors = o3d.utility.Vector3dVector(self.rgb.reshape(-1, 3) / 255.0)
                o3d.visualization.draw_geometries([pcd])

            self._run_o3d_vis(vis)
        
        floor_idx = floor_mask.flatten().nonzero()[0]

        if len(floor_idx) == 0:
            if self.verbose:
                log.error("Floor mask is empty! No floor points detected.")
            raise ValueError("Floor segmentation failed: no floor points found")

        pc_flat = pc.reshape(-1, 3)
        rgb_flat = self.rgb.reshape(-1, 3)

        floor_idx = floor_mask.flatten().nonzero()[0]

        # GAIA_ROBUST_FLOOR=1 이면 depth 가 없는 픽셀을 바닥 점군에서 뺀다.
        # 무효 depth 는 역투영하면 (0,0,0) 즉 카메라 원점이 되는데, 이 씬의 바닥
        # 마스크는 42~56% 가 무효다(광택 있는 흰 테이블에서 L515 가 반환 실패).
        # 그 원점 뭉치가 pc_floor_mean 을 카메라 쪽으로 끌어당겨,
        # 아래 _compute_z_direction_and_tilt 의 floor2obj 부호 판정을 뒤집는다
        # (측정값: view 3/4 의 dot 이 +0.062 -> -0.066 으로 뒤집혔다).
        # 변수를 주지 않으면 기존 동작 그대로다.
        if os.environ.get("GAIA_ROBUST_FLOOR"):
            valid = pc_flat[floor_idx][:, 2] > 0
            if valid.sum() >= 100:
                if self.verbose:
                    log.info(f"바닥 점군에서 무효 depth {(~valid).sum()}/{valid.size} 점 제외")
                floor_idx = floor_idx[valid]

        pc_floor = pc_flat[floor_idx]
        rgb_floor = rgb_flat[floor_idx]


        pcd = o3d.geometry.PointCloud()
        pc_floor_mean = np.mean(pc_floor, axis=0)
        pcd.points = o3d.utility.Vector3dVector(pc_floor - pc_floor_mean.reshape(-1, 3))
        pcd.colors = o3d.utility.Vector3dVector(rgb_floor / 255.0)

        # Visualize floor point cloud if visualize is enabled
        if self.visualize:
        # if True:
            def vis_floor():
                o3d.visualization.draw_geometries([pcd])

            self._run_o3d_vis(vis_floor)
        pcd.points = o3d.utility.Vector3dVector(pc_floor - pc_floor_mean.reshape(-1, 3))
        pcd.colors = o3d.utility.Vector3dVector(rgb_floor / 255.0)
        # GAIA_ROBUST_FLOOR=1 이면 바닥 평면 적합을 아래 벽 평면과 같은 수준으로 조인다.
        # 기본값(0.1m / 10회)은 허용폭이 테이블 두께보다 크고 반복도 10회뿐이라
        # 실행마다 법선이 흔들린다(같은 입력에서 z_dir[0] 이 0.03~0.19 로 요동쳤다).
        # 그 흔들림이 아래 abs(z_dir[0]) < 0.1 검사를 우연히 통과시키거나 막는다.
        # 변수를 주지 않으면 기존 동작 그대로다.
        if os.environ.get("GAIA_ROBUST_FLOOR"):
            floor_ransac = dict(distance_threshold=0.01, ransac_n=3, num_iterations=1000)
        else:
            floor_ransac = dict(distance_threshold=0.1, ransac_n=3, num_iterations=10)
        plane_model, inliers = pcd.segment_plane(**floor_ransac)
        a, b, c, d = plane_model
        z_dir_plane = np.array([a, b, c])

        if self.verbose:
            log.info(
                f"Estimated floor plane equation: "
                f"{a:.2f}x + {b:.2f}y + {c:.2f}z + {d:.2f} = 0"
            )

        inlier_cloud = pcd.select_by_index(inliers)
        pc_floor = np.asarray(inlier_cloud.points)
        origin_pos = pc_floor[int(len(pc_floor) // 2)] + pc_floor_mean

        if self.verbose:
            log.info(f"Selected origin_pos: {origin_pos}")

        self.pc = pc
        self.floor_mask = floor_mask
        self.z_dir_plane = z_dir_plane
        self.pc_floor = pc_floor
        self.pc_floor_mean = pc_floor_mean
        self.origin_pos = origin_pos
        self.inlier_cloud = inlier_cloud

    def _estimate_wall_planes(self):
        all_wall_mask_planes = {}
        for i, wall_mask_path in enumerate(self.raw_wall_mask_paths):
            wall_mask = Image.open(wall_mask_path)
            shrunk_wall_mask = shrink_mask(np.array(wall_mask), iterations=2)
            pc_wall = self.pc.reshape(-1, 3)[shrunk_wall_mask.flatten().nonzero()[0]]

            pcd_wall = o3d.geometry.PointCloud()
            pcd_wall.points = o3d.utility.Vector3dVector(pc_wall)
            pcd_wall.colors = o3d.utility.Vector3dVector(
                self.rgb.reshape(-1, 3)[shrunk_wall_mask.flatten().nonzero()[0]] / 255.0
            )
            pcd_wall = pcd_wall.uniform_down_sample(every_k_points=5)
            pcd_wall, _ = pcd_wall.remove_statistical_outlier(
                nb_neighbors=16,
                std_ratio=1.5,
            )
            pc_wall = np.asarray(pcd_wall.points)

            plane_model, _ = pcd_wall.segment_plane(
                distance_threshold=0.01,
                ransac_n=3,
                num_iterations=1000,
            )
            a, b, c, d = plane_model
            wall_normal_vec = np.array([a, b, c])
            wall_normal_vec = wall_normal_vec / np.linalg.norm(wall_normal_vec)
            start_point = np.median(pc_wall, axis=0)
            wall_normal_vec = -np.sign(np.dot(wall_normal_vec, start_point)) * wall_normal_vec
            all_wall_mask_planes[wall_mask_path] = {
                "normal": wall_normal_vec,
                "point": start_point,
            }

            if self.verbose:
                log.info(
                    f"Estimated wall {i}'s plane equation: "
                    f"{a:.2f}x + {b:.2f}y + {c:.2f}z + {d:.2f} = 0"
                )

        self.all_wall_mask_planes = all_wall_mask_planes

    def _parse_detected_objects(self):
        detected_objs = {}
        for raw_caption in self.captions:
            obj_category = raw_caption.split("(")[0].strip() # strip() 추가로 공백 제거 추천
            if obj_category in detected_objs:
                continue
            if "(" in raw_caption and ")" in raw_caption:
                # Door 개수 파싱
                door_part = raw_caption.split(" door")[0]
                n_doors = int(door_part[-1]) if "door" in raw_caption and door_part[-1].isdigit() else 0
                
                # Drawer 개수 파싱
                drawer_part = raw_caption.split(" drawer")[0]
                n_drawers = int(drawer_part[-1]) if "drawer" in raw_caption and drawer_part[-1].isdigit() else 0
                
                detected_objs[obj_category] = (n_doors, n_drawers)
            else:
                detected_objs[obj_category] = None
        self.detected_objs = detected_objs

    def _predict_boxes_with_gsam(self):
        image_source, image = load_image(self.input_path)

        if self.verbose:
            log.info("Predicting input image bounding boxes using GroundingDINO...")

        boxes, logits, phrases = self.fm.gsam.predict_boxes(
            image,
            ". ".join(self.detected_objs.keys()),
        )

        self.image_source = image_source
        self.boxes = boxes
        self.logits = logits
        self.phrases = list(phrases)

    def _postprocess_boxes_and_masks(self):
        if self.verbose:
            log.debug(
                "Sub-Step 5. Post-process masks to remove noise and "
                "differentiate instances within the same mask"
            )
            log.info("Pruning redundant bounding boxes...")

        boxes_xyxy = box_convert(
            boxes=self.boxes,
            in_fmt="cxcywh",
            out_fmt="xyxy",
        ).numpy()

        idxs_to_remove = set()
        susp_small_large_box_idxs = set()

        for i, (box_a, phrase_a) in enumerate(zip(boxes_xyxy, self.phrases)):
            lower_a_x, lower_a_y, upper_a_x, upper_a_y = box_a
            polygon_a = create_polygon_from_vertices(
                [
                    (lower_a_x, lower_a_y),
                    (upper_a_x, lower_a_y),
                    (upper_a_x, upper_a_y),
                    (lower_a_x, upper_a_y),
                ]
            )

            for j, (box_b, phrase_b) in enumerate(zip(boxes_xyxy, self.phrases)):
                if i == j:
                    continue

                if phrase_a == self.FLOOR_CATEGORY:
                    idxs_to_remove.add(i)
                    continue

                if phrase_a in phrase_b or phrase_b in phrase_a:
                    lower_b_x, lower_b_y, upper_b_x, upper_b_y = box_b
                    polygon_b = create_polygon_from_vertices(
                        [
                            (lower_b_x, lower_b_y),
                            (upper_b_x, lower_b_y),
                            (upper_b_x, upper_b_y),
                            (lower_b_x, upper_b_y),
                        ]
                    )

                    if polygon_a.intersects(polygon_b):
                        intersect_area = polygon_a.intersection(polygon_b).area
                        if (
                            intersect_area / polygon_a.area
                            >= self.POLYGON_RELATIVE_INTERSECTION_THRESHOLD
                            or intersect_area / polygon_b.area
                            >= self.POLYGON_RELATIVE_INTERSECTION_THRESHOLD
                        ):
                            if polygon_a.area < polygon_b.area:
                                if (
                                    polygon_a.area
                                    < self.POLYGON_RELATIVE_AREA_THRESHOLD * polygon_b.area
                                ):
                                    susp_small_large_box_idxs.add((i, j))
                                else:
                                    idxs_to_remove.add(i)
                            else:
                                if (
                                    polygon_b.area
                                    < self.POLYGON_RELATIVE_AREA_THRESHOLD * polygon_a.area
                                ):
                                    susp_small_large_box_idxs.add((j, i))
                                else:
                                    idxs_to_remove.add(j)

        for i, (smaller_idx, larger_idx) in enumerate(susp_small_large_box_idxs):
            for j, (smaller_idx_2, larger_idx_2) in enumerate(susp_small_large_box_idxs):
                if i == j:
                    continue
                if larger_idx == larger_idx_2:
                    idxs_to_remove.add(larger_idx)
                    break

        all_masks, all_scores = self.fm.gsam.predict_segmentation(
            self.image_source,
            self.boxes,
            multimask_output=True,
            return_scores=True,
        )
        assert len(all_masks.shape) == 4, (
            "Expected masks to have shape 4 (N, num_masks, W, H), "
            f"instead got masks shape: {all_masks.shape}"
        )
        _, _, W, H = all_masks.shape

        masks = []
        for obj_idx, obj_all_mask in enumerate(all_masks):
            if self.SAM_MASK_SELECTION == "best_score":
                # SAM 이 후보마다 매긴 예측 IoU 중 가장 높은 것 하나만 쓴다.
                #
                # 면적으로 고르던 기존 방식(아래 legacy)은 한 box 안에 물체가 겹쳐
                # 놓여 있을 때 깨진다. 인덕션 위에 냄비가 놓인 경우 SAM 은
                # (슬랩 / 슬랩+냄비 / 슬랩+냄비) 를 내놓는데, 작은 둘을 OR 하면
                # 슬랩+냄비가 되어 냄비 쪽 검출이 통째로 억제돼 사라졌다.
                # 슬랩만 잡은 후보가 점수 1등이었는데 그걸 버리고 있었다.
                masks.append(obj_all_mask[int(np.argmax(all_scores[obj_idx]))])
            else:
                # legacy: 면적이 작은 두 후보를 OR
                mask_area_idx = [(np.sum(obj_all_mask[i]), i) for i in range(3)]
                mask_area_idx.sort()
                masks.append(
                    obj_all_mask[mask_area_idx[0][1]] | obj_all_mask[mask_area_idx[1][1]]
                )

        for i, mask in enumerate(masks):
            masks[i] = morphology.remove_small_objects(
                mask,
                min_size=int(np.sqrt(W * H) / 10.0),
                connectivity=1,
            )

        for i, mask_a in enumerate(masks):
            if i in idxs_to_remove:
                continue
            for j, mask_b in enumerate(masks):
                if (i == j) or (j in idxs_to_remove):
                    continue
                inter_area = mask_intersection_area(mask_a, mask_b)
                min_area = min(mask_area(mask_a), mask_area(mask_b))
                if inter_area > self.OBJ_MASK_INTERSECT_AREA_THRESHOLD * min_area:
                    if mask_area(mask_a) > mask_area(mask_b):
                        idxs_to_remove.add(j)
                    else:
                        idxs_to_remove.add(i)
                        break

        for idx in sorted(idxs_to_remove, reverse=True):
            self.boxes = torch.cat((self.boxes[:idx], self.boxes[idx + 1:]))
            self.logits = torch.cat((self.logits[:idx], self.logits[idx + 1:]))
            del masks[idx]
            if self.verbose:
                log.info(f"remove {idx} {self.phrases[idx]}")
            del self.phrases[idx]

        self.masks = masks

    def _recover_missed_objects(self):
        """검출에서 빠진 물체를 GPT 로 찾아 다시 검출한다.

        GroundingDINO 는 캡션이 일반적이거나(예: 'cardboard box') 물체가 작으면 그 캡션을 큰 영역(테이블 등)에
        붙이고 정작 물체에는 박스를 내지 않는다 (LIBERO-10 07: 크림치즈 상자가 통째로 빠짐).
          1) 현재 박스를 그린 이미지를 GPT 에 보여 주고 박스가 없는 물체를 (캡션, 대략의 박스)로 받는다.
          2) 그 박스 주변을 잘라(작은 물체가 커지도록) 그 캡션으로 GroundingDINO 를 다시 돌린다.
             박스가 안 나오면 GPT 박스를 그대로 쓴다.
          3) 그 박스로 SAM 마스크를 만든다. 너무 크거나(물체 아님) 기존 마스크와 많이 겹치면(이미 검출) 버린다.
        결과: <segmentation_dir>/missed_objects.json, recover_round<k>_before.png
        """
        H, W = self.image_source.shape[:2]
        report = {"rounds": []}
        for rnd in range(self.RECOVER_ROUNDS):
            boxes_xyxy = box_convert(self.boxes, in_fmt="cxcywh", out_fmt="xyxy").numpy() if len(self.boxes) else \
                np.zeros((0, 4))
            ann_path = f"{self.segmentation_dir}/recover_round{rnd}_before.png"
            cv2.imwrite(ann_path, annotate(image_source=self.image_source, boxes=self.boxes,
                                           phrases=[f"{p}" for p in self.phrases]))
            resp = self.gpt(self.gpt.payload_find_missed_objects(ann_path, self.input_path), verbose=self.verbose)
            m = re.search(r"\{.*\}", resp or "", re.S)
            try:
                missed = json.loads(m.group(0)).get("missed", []) if m else []
            except json.JSONDecodeError:
                missed = []
            added = []
            rows = []
            for item in missed:
                caption = str(item.get("caption", "")).strip().lower()
                box = item.get("box")
                if not caption or not isinstance(box, (list, tuple)) or len(box) != 4:
                    continue
                gx0, gy0, gx1, gy1 = (np.clip(np.array(box, dtype=np.float64) / 1000.0, 0, 1) *
                                      np.array([W, H, W, H]))
                if gx1 - gx0 < 2 or gy1 - gy0 < 2:
                    continue
                row = {"caption": caption, "gpt_box_px": [gx0, gy0, gx1, gy1]}
                # 2) GPT 박스 주변 크롭에서 그 캡션으로 다시 검출
                bw, bh = gx1 - gx0, gy1 - gy0
                px = max(bw * self.RECOVER_CROP_PAD, (self.RECOVER_CROP_MIN_PX - bw) / 2, 0)
                py = max(bh * self.RECOVER_CROP_PAD, (self.RECOVER_CROP_MIN_PX - bh) / 2, 0)
                cx0, cy0 = int(max(gx0 - px, 0)), int(max(gy0 - py, 0))
                cx1, cy1 = int(min(gx1 + px, W)), int(min(gy1 + py, H))
                crop_path = f"{self.segmentation_dir}/recover_crop_{rnd}_{len(rows)}.png"
                Image.fromarray(self.image_source[cy0:cy1, cx0:cx1]).save(crop_path)
                _, crop_t = load_image(crop_path)
                th = (self.fm.gsam.box_threshold, self.fm.gsam.text_threshold)
                self.fm.gsam.box_threshold = self.fm.gsam.text_threshold = self.RECOVER_BOX_THRESHOLD
                try:
                    cb, cl, _ = self.fm.gsam.predict_boxes(crop_t, caption)
                finally:
                    self.fm.gsam.box_threshold, self.fm.gsam.text_threshold = th
                xyxy = None
                if len(cb):
                    cbx = box_convert(cb, in_fmt="cxcywh", out_fmt="xyxy").numpy() * \
                        np.array([cx1 - cx0, cy1 - cy0, cx1 - cx0, cy1 - cy0]) + np.array([cx0, cy0, cx0, cy0])
                    # GPT 박스는 위치가 수십 px 어긋날 수 있다: 크기가 비슷한 박스 중 GPT 박스 중심에 가장 가까운 것.
                    # 너무 큰 박스(테이블처럼 넓은 영역)는 뺀다
                    gcx, gcy = (gx0 + gx1) / 2, (gy0 + gy1) / 2
                    ok = [i for i, b in enumerate(cbx)
                          if (b[2] - b[0]) * (b[3] - b[1]) <= self.RECOVER_MAX_BOX_RATIO * bw * bh]
                    if ok:
                        i = min(ok, key=lambda k: np.hypot((cbx[k][0] + cbx[k][2]) / 2 - gcx,
                                                           (cbx[k][1] + cbx[k][3]) / 2 - gcy))
                        xyxy, row["source"], row["dino_logit"] = cbx[i], "dino_crop", float(cl[i])
                        row["dino_box_px"] = cbx[i].tolist()
                if xyxy is None:
                    xyxy, row["source"] = np.array([gx0, gy0, gx1, gy1]), "gpt_box"
                # 3) SAM 마스크
                cxcywh = torch.tensor([[(xyxy[0] + xyxy[2]) / 2 / W, (xyxy[1] + xyxy[3]) / 2 / H,
                                        (xyxy[2] - xyxy[0]) / W, (xyxy[3] - xyxy[1]) / H]], dtype=torch.float32)
                ms, sc = self.fm.gsam.predict_segmentation(self.image_source, cxcywh, multimask_output=True,
                                                           return_scores=True)
                mask = ms[0][int(np.argmax(sc[0]))].astype(bool)
                area = int(mask.sum())
                row["mask_area"] = area
                if area == 0 or area > self.RECOVER_MAX_AREA * H * W:
                    row["result"] = "rejected: mask area"
                    rows.append(row)
                    continue
                # 중복 = 크기가 비슷한 기존 마스크와 많이 겹칠 때만. 훨씬 큰 마스크(테이블처럼 잡힌 검출)가 덮고 있는
                # 것은 중복이 아니다 (LIBERO-10 07: 테이블 전체로 잡힌 'cardboard box' 마스크가 상자를 덮음)
                dup = max([mask_intersection_area(mask, mm) / area for mm in self.masks
                           if mask_area(mm) <= self.RECOVER_DUP_SIZE_RATIO * area] + [0.0])
                if dup >= self.RECOVER_DUP_OVERLAP:
                    row["result"] = f"rejected: overlaps existing detection ({dup:.2f})"
                    rows.append(row)
                    continue
                # 큰 마스크가 새 물체를 덮고 있으면 그 부분을 빼서 마스크끼리 겹치지 않게 한다
                for k, mm in enumerate(self.masks):
                    if mask_area(mm) > self.RECOVER_DUP_SIZE_RATIO * area and mask_intersection_area(mask, mm) > 0:
                        self.masks[k] = mm & ~mask
                self.boxes = torch.cat((self.boxes, cxcywh.to(self.boxes.dtype)))
                self.logits = torch.cat((self.logits, torch.tensor([row.get("dino_logit", 0.0)],
                                                                   dtype=self.logits.dtype)))
                self.masks.append(mask)
                self.phrases.append(caption)
                if caption not in self.detected_objs:
                    self.detected_objs[caption] = None
                row["result"] = "added"
                rows.append(row)
                added.append(caption)
            report["rounds"].append({"gpt_missed": missed, "objects": rows})
            if self.verbose:
                log.info(f"[recover] round {rnd}: GPT 가 찾은 빠진 물체 {[r['caption'] for r in rows]} -> 추가 {added}")
            if not added:
                break
        with open(f"{self.segmentation_dir}/missed_objects.json", "w") as f:
            json.dump(report, f, indent=2, cls=NumpyTorchEncoder)

    def _refine_container_contents(self):
        """내용물이 담긴 용기를 확대해서 SAM3 로 다시 나눈다 (content_refine.py). 용기는 빈 용기로, 조각은 각각 새 검출로."""
        from our_method.pipeline.content_refine import refine_contents
        out_dir = f"{self.segmentation_dir}/content_refine"
        masks, phrases, remap, report = refine_contents(
            self.image_source, [np.asarray(m, dtype=bool) for m in self.masks], list(self.phrases), self.gpt, out_dir,
            verbose=self.verbose)
        H, W = self.image_source.shape[:2]
        boxes, logits = [], []
        old_logits = {new: float(self.logits[old]) for old, new in enumerate(remap) if new is not None}
        for k, m in enumerate(masks):
            ys, xs = np.nonzero(m)
            boxes.append([(xs.min() + xs.max()) / 2 / W, (ys.min() + ys.max()) / 2 / H,
                          (xs.max() - xs.min() + 1) / W, (ys.max() - ys.min() + 1) / H])
            logits.append(old_logits.get(k, 0.0))
        self.boxes = torch.tensor(boxes, dtype=self.boxes.dtype)
        self.logits = torch.tensor(logits, dtype=self.logits.dtype)
        self.masks = masks
        self.phrases = phrases
        for p in phrases:
            if p not in self.detected_objs:
                self.detected_objs[p] = None
        self.content_groups = report

    def _save_content_groups(self):
        """refine.json 에 검출 이름을 채운다 (Step 1.5 gpt_image 가 빈 용기/조각을 구분하는 데 쓴다)"""
        rep = self.content_groups
        for g in rep["groups"]:
            g["container_name"] = self.names[g["container"]] if g["container"] is not None else None
            g["piece_names"] = [self.names[k] for k in g["pieces"] if k is not None]
        with open(f"{self.segmentation_dir}/content_refine/refine.json", "w") as f:
            json.dump(rep, f, indent=1)
        if self.verbose:
            for g in rep["groups"]:
                log.info(f"[content_refine] {g['container_name']}: 조각 {g['piece_names']}")

    @staticmethod
    def _word_match(t, w):
        """DINO 토큰 조각 t 와 캡션 단어 w 가 같은 단어인가 (하위 토큰 '##top' -> 'top' 은 'stovetop' 의 일부)."""
        return t == w or (min(len(t), len(w)) >= 3 and (t in w or w in t))

    def _normalize_phrases_to_captions(self):
        """GroundingDINO 가 낸 이름을 GPT 캡션 중 가장 가까운 것으로 되돌린다.

        DINO 는 박스 이름을 캡션 원문에서 다시 뽑지 않고, 점수가 기준을 넘은 토큰 조각을 이어 붙인다. 그래서
        하위 토큰('stovetop' -> 'stove' + '##top')이나 다른 캡션의 단어가 섞인 이름이 나온다
        (LIBERO-10 08: '##top espresso maker', 'electric stove stoveo', 'electric stove stovetop espresso maker').
        이름의 단어와 가장 많이 겹치는 캡션(같으면 캡션 단어 중 겹치는 비율이 큰 것)을 고른다. 겹치는 캡션이
        없으면 DINO 이름을 그대로 둔다 (아래 _assign_object_names 가 prim 규칙에 맞게 정리한다).
        """
        captions = list(self.detected_objs.keys())
        self.phrases_dino = list(self.phrases)
        out = []
        for phrase in self.phrases:
            toks = [t for t in re.sub(r"[^a-z0-9 ]+", " ", phrase.lower()).split() if t]
            best, best_key = phrase, (0, 0.0)
            for cap in captions:
                words = re.sub(r"[^a-z0-9 ]+", " ", cap.lower()).split()
                if not words:
                    continue
                hit = sum(any(self._word_match(t, w) for t in toks) for w in words)
                key = (hit, hit / len(words))
                if hit and key > best_key:
                    best, best_key = cap, key
            out.append(best)
        changed = [(a, b) for a, b in zip(self.phrases, out) if a != b]
        if changed and self.verbose:
            log.info(f"DINO 이름 -> GPT 캡션: {changed}")
        self.phrases = out

    def _assign_object_names(self):
        # 이름은 USD prim 이름으로도 쓰인다 (Step 3: /World/scene_0/<name>): 영소문자/숫자/'_' 만, 글자로 시작
        self._normalize_phrases_to_captions()
        category_counts = {}
        names = []
        for phrase in self.phrases:
            category = re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_") or "object"
            if not category[0].isalpha():
                category = f"obj_{category}"
            idx = category_counts.get(category, 0)
            category_counts[category] = idx + 1
            names.append(f"{category}_{idx}")
        self.names = names

    def _compute_z_direction_and_tilt(self):
        obj_points = []
        for i, mask in enumerate(self.masks):
            if i > 2:
                break
            mask_idx = np.array(mask).flatten().nonzero()[0]
            pc_obj = self.pc.reshape(-1, 3)[mask_idx]
            pc_obj_median = np.median(pc_obj, axis=0)
            obj_points.append(pc_obj_median)

        floor2obj_vec = np.mean(obj_points, axis=0) - self.pc_floor_mean
        if self.camera_info is not None:
            # 카메라 extrinsic 이 있으면 위쪽 방향은 추정하지 않고 그대로 쓴다: 월드 +z 를 카메라 프레임으로.
            # camera_info 는 opengl(x 오른쪽, y 위, -z 전방), 여기 점군은 opencv(x 오른쪽, y 아래, z 전방)
            R_wc = T.quat2mat(np.array(self.camera_info["camera"]["orientation"], dtype=np.float64))
            z_dir = (np.asarray(R_wc).T @ np.array([0.0, 0.0, 1.0])) * np.array([1.0, -1.0, -1.0])
            z_dir = z_dir / np.linalg.norm(z_dir)
            if self.verbose:
                log.info(f"z-direction 을 카메라 extrinsic 으로 정함 (받침면 법선과의 각도 "
                         f"{np.degrees(np.arccos(min(abs(np.dot(z_dir, self.z_dir_plane)), 1.0))):.1f} deg)")
        else:
            # extrinsic 이 없으면 받침면 법선을 쓰고, 부호(위/아래)는 카메라로 정한다: 카메라(점군 원점)는 받침면 위.
            # 예전에는 "검출 앞 3개 물체가 받침면 위" 로 정했는데, 배경 물체(테이블 뒤 방 바닥의 화분 등)가
            # 앞쪽에 검출되면 평균이 받침면 아래로 내려가 부호가 뒤집혔다 (카메라가 바닥 아래로 감, LIBERO-10 05).
            z_dir = np.sign(np.dot(-self.pc_floor_mean, self.z_dir_plane)) * self.z_dir_plane
        if self.verbose and np.dot(floor2obj_vec, z_dir) < 0:
            log.warning("검출 앞 물체들의 평균이 받침면 아래에 있다 (배경 물체 포함). z 방향은 카메라 기준을 따른다")
        if self.verbose:
            log.info(f"Estimated z-direction computed from floor point cloud: {z_dir}")

        assert abs(z_dir[0]) < 0.1, f"got tilted floor: {z_dir[0]}"

        if self.visualize:
            def vis():
                start_point = np.mean(self.pc_floor, axis=0)
                vector = z_dir / np.linalg.norm(z_dir)
                arrow_length = np.linalg.norm(vector)
                arrow_radius = 0.1
                arrow_cone_radius = 0.2
                arrow_cone_height = 0.5

                z_axis = np.array([0, 0, 1])
                rotation_axis = np.cross(z_axis, vector)
                rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
                rotation_angle = np.arccos(np.dot(z_axis, vector))
                rotation_matrix = o3d.geometry.get_rotation_matrix_from_axis_angle(
                    rotation_axis * rotation_angle
                )

                arrow = o3d.geometry.TriangleMesh.create_arrow(
                    cylinder_radius=arrow_radius,
                    cone_radius=arrow_cone_radius,
                    cylinder_height=arrow_length - arrow_cone_height,
                    cone_height=arrow_cone_height,
                )
                arrow.rotate(rotation_matrix, center=(0, 0, 0))
                arrow.translate(start_point)
                arrow_pcd = arrow.sample_points_poisson_disk(number_of_points=1000)
                o3d.visualization.draw_geometries(
                    [self.inlier_cloud, arrow_pcd],
                    point_show_normal=True,
                )

            self._run_o3d_vis(vis)

        tilt_angle = np.arctan2(z_dir[1], z_dir[2])
        tilt_mat = T.euler2mat([tilt_angle, 0, 0])
        self.pc = self.pc @ tilt_mat.T

        self.z_dir = z_dir
        self.tilt_mat = tilt_mat

    def _refine_objects_with_gpt(self):
        n_objects = len(self.names)
        phrases_recaptioned = deepcopy(self.phrases)
        clean_obj_pcd_boxes = []

        for i, (mask, box, phrase, name) in enumerate(
            zip(self.masks, self.boxes, self.phrases, self.names)
        ):
            if self.verbose:
                log.info("-----------------")
                log.info(f"Object {i + 1} / {n_objects}")

            original_obj_img = self.rgb * np.expand_dims(mask, axis=-1)
            nonprojected_img_path = f"{self.segmentation_dir}/{name}_nonprojected.png"
            mask_img_path = f"{self.segmentation_dir}/{name}_nonprojected_mask.png"
            annotated_bbox_img_path = f"{self.segmentation_dir}/{name}_annotated_bboxes.png"

            annotated_frame = annotate(
                image_source=self.image_source,
                boxes=box[None, :],
                phrases=["target"],
            )
            Image.fromarray(original_obj_img).save(nonprojected_img_path)
            Image.fromarray(mask.astype(np.uint8) * 255).save(mask_img_path)
            cv2.imwrite(annotated_bbox_img_path, annotated_frame)

            # 재캡션 전용 이미지. 위의 nonprojected 는 전체 해상도라 작은 물체가 화면의
            # 1% 도 안 되고(인덕션 0.89%), 배경이 검정이라 어두운 물체는 실루엣조차 안 보인다.
            # 그래서 GPT 가 bbox 이미지 쪽만 보고 답하게 되는데, 거기엔 가린 물체가 같이
            # 들어있다 (인덕션 bbox 안의 냄비 -> "cooking pot" 으로 재캡션되던 원인).
            # 물체 bbox 로 자르고 배경을 중간 회색으로 깔아 실루엣이 드러나게 한다.
            crop_img_path = f"{self.segmentation_dir}/{name}_nonprojected_crop.png"
            ys, xs = np.nonzero(mask)
            if len(xs) > 0:
                pad = max(8, int(0.08 * max(xs.max() - xs.min(), ys.max() - ys.min())))
                y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + 1 + pad)
                x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + 1 + pad)
                crop = self.rgb[y0:y1, x0:x1].copy()
                crop[~mask[y0:y1, x0:x1]] = self.RECAPTION_BG_COLOR
            else:
                crop = original_obj_img
            Image.fromarray(crop).save(crop_img_path)

            payload = self.gpt.payload_select_object_from_list(
                img_path=self.input_path,
                obj_list=list(self.detected_objs.keys()),
                bbox_img_path=annotated_bbox_img_path,
                nonproject_obj_img_path=crop_img_path,
            )
            if self.verbose:
                log.info("Inferring caption...")
            resp = self.gpt(payload=payload, verbose=self.verbose)
            if resp is None:
                self.phrases_recaptioned = None
                self.clean_obj_pcd_boxes = None
                return

            clean_caption = (
                resp.strip().strip('"').strip().strip('"').lower()
            )
            phrases_recaptioned[i] = clean_caption

            os.remove(annotated_bbox_img_path)
            annotated_frame = annotate(
                image_source=self.image_source,
                boxes=box[None, :],
                phrases=[clean_caption],
            )
            cv2.imwrite(annotated_bbox_img_path, annotated_frame)

            if self.verbose:
                log.info("Pruning masks...")

            mask_idx = np.array(mask).flatten().nonzero()[0]
            mask_pruned = np.zeros_like(mask).flatten()
            pc_obj = self.pc.reshape(-1, 3)[mask_idx]
            colors_obj = self.rgb.reshape(-1, 3)[mask_idx]

            pcd_obj = o3d.geometry.PointCloud()
            pcd_obj.points = o3d.utility.Vector3dVector(pc_obj)
            pcd_obj.colors = o3d.utility.Vector3dVector(colors_obj / 255.0)

            clean_obj_pcd, valid_indices = denoise_obj_point_cloud(
                pcd_obj,
                visualize_result=self.visualize,
            )
            mask_pruned[mask_idx[valid_indices]] = 1.0
            mask_pruned = mask_pruned.reshape(mask.shape)
            obj_mask_pruned_fpath = (
                f"{self.segmentation_dir}/{name}_nonprojected_mask_pruned.png"
            )
            Image.fromarray(mask_pruned.astype(np.uint8) * 255).save(
                obj_mask_pruned_fpath
            )

            aabb = clean_obj_pcd.get_axis_aligned_bounding_box()
            clean_obj_pcd_boxes.append(aabb)

            if self.verbose:
                log.info(f"name: {self.names[i]}")
                log.info(f"phrase: {phrase}")
                log.info(f"clean_caption: {clean_caption}")
                log.info("-----------------\n")

        self.phrases_recaptioned = phrases_recaptioned
        self.clean_obj_pcd_boxes = clean_obj_pcd_boxes

    def _visualize_objects_and_walls(self):
        def vis():
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(self.pc.reshape(-1, 3))
            pcd.colors = o3d.utility.Vector3dVector(self.rgb.reshape(-1, 3) / 255.0)
            cmap = plt.get_cmap("tab20")

            for i, box in enumerate(self.clean_obj_pcd_boxes):
                color = cmap(i / len(self.names))[:3]
                box.color = color

            normal_arrows = []
            for wall_dict in self.all_wall_mask_planes.values():
                wall_normal_vec = self.tilt_mat @ np.array(wall_dict["normal"])
                wall_point = self.tilt_mat @ np.array(wall_dict["point"])
                arrow_radius = 0.05
                arrow_cone_radius = 0.1
                arrow_cone_height = 0.1
                cylinder_height = 0.2

                z_axis = np.array([0, 0, 1])
                rotation_axis = np.cross(z_axis, wall_normal_vec)
                rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
                rotation_angle = np.arccos(np.dot(z_axis, wall_normal_vec))
                rotation_matrix = o3d.geometry.get_rotation_matrix_from_axis_angle(
                    rotation_axis * rotation_angle
                )

                arrow = o3d.geometry.TriangleMesh.create_arrow(
                    cylinder_radius=arrow_radius,
                    cone_radius=arrow_cone_radius,
                    cylinder_height=cylinder_height,
                    cone_height=arrow_cone_height,
                )
                arrow.rotate(rotation_matrix, center=(0, 0, 0))
                arrow.translate(wall_point)
                arrow_pcd = arrow.sample_points_poisson_disk(number_of_points=1000)
                normal_arrows.append(arrow_pcd)

            o3d.visualization.draw_geometries(
                normal_arrows + self.clean_obj_pcd_boxes + [pcd]
            )

        self._run_o3d_vis(vis)

    def _infer_mounting_and_alignment(self):
        if self.verbose:
            log.info("\nPre-filtering possible mounting...\n")

        objs_possible_mounts = {name: [] for name in self.names}
        projected_cam_forward = np.array([0, 0, 1]) - np.dot(
            np.array([0, 0, 1]), self.z_dir
        ) * self.z_dir
        projected_cam_forward = projected_cam_forward / np.linalg.norm(
            projected_cam_forward
        )

        for wall_mask_path in self.raw_wall_mask_paths:
            wall_objs_info = []
            wall_normal_vec_original = self.all_wall_mask_planes[wall_mask_path]["normal"]
            projected_wall_normal = (
                np.array(wall_normal_vec_original)
                - np.dot(wall_normal_vec_original, self.z_dir) * self.z_dir
            )
            if np.linalg.norm(projected_wall_normal) < 1e-3:
                continue
            projected_wall_normal = projected_wall_normal / np.linalg.norm(
                projected_wall_normal
            )
            is_lateral_wall = (
                abs(np.dot(projected_cam_forward, projected_wall_normal)) < 0.707
            )

            for aabb, name in zip(self.clean_obj_pcd_boxes, self.names):
                wall_normal_vec = self.tilt_mat @ np.array(
                    self.all_wall_mask_planes[wall_mask_path]["normal"]
                )
                wall_point = self.tilt_mat @ np.array(
                    self.all_wall_mask_planes[wall_mask_path]["point"]
                )
                wall_d = -np.dot(wall_normal_vec, wall_point)

                vertices = get_aabb_vertices(aabb)
                dists_vert2wall = [
                    distance_to_plane(vert, [*wall_normal_vec, wall_d], keep_sign=True)
                    for vert in vertices
                ]
                dist_max = max(dists_vert2wall)
                dist_min = min(dists_vert2wall)
                projected_points_2d = project_vertices_to_plane(
                    np.array(vertices),
                    [*wall_normal_vec, wall_d],
                )
                try:
                    projected_polygon = create_polygon_from_vertices(projected_points_2d)
                except AssertionError:
                    # 점군이 거의 없는 작은 물체(내용물 조각 등)는 AABB 가 납작해 다각형이 안 된다 -> 이 벽의 후보에서 뺀다
                    continue
                wall_objs_info.append(
                    {
                        "name": name,
                        "vertices": vertices,
                        "wall_dist_min": dist_min,
                        "wall_dist_max": dist_max,
                        "polygon": projected_polygon,
                    }
                )

            possible_objs_on_wall = get_possible_obj_on_wall(
                wall_objs_info,
                is_lateral_wall=is_lateral_wall,
                verbose=False,
                visualize=False,
            )
            for possible_obj_name in possible_objs_on_wall:
                objs_possible_mounts[possible_obj_name].append(wall_mask_path)

        if self.verbose:
            log.info("\nInferring mounting types...\n")

        wall_mount_count = {}
        mount_info = []
        n_objects = len(self.names)

        for i, (mask, name, clean_caption) in enumerate(
            zip(self.masks, self.names, self.phrases_recaptioned)
        ):
            obj_mount_info = {"floor": True, "wall": None}

            if self.infer_mounting_type:
                if self.verbose:
                    log.info("-----------------")
                    log.info(f"Object {i + 1} / {n_objects}")
                    log.info(f"Name: {name}")
                    cand_wall_fnames = [
                        wall_fpath.split("/")[-1].split(".")[0]
                        for wall_fpath in objs_possible_mounts[name]
                    ]
                    log.info(f"Candidate walls: {cand_wall_fnames}")

                nonprojected_img_path = (
                    f"{self.segmentation_dir}/{name}_nonprojected.png"
                )
                annotated_bbox_img_path = (
                    f"{self.segmentation_dir}/{name}_annotated_bboxes.png"
                )
                nonprojected_obj_with_all_wall_img_path = (
                    f"{self.segmentation_dir}/{name}_walls_nonprojected.png"
                )

                all_cand_walls_mask = np.full(
                    (self.new_height, self.new_width),
                    False,
                    dtype=bool,
                )
                for wall_fpath in objs_possible_mounts[name]:
                    cand_wall_mask = np.array(Image.open(wall_fpath))
                    all_cand_walls_mask = all_cand_walls_mask | cand_wall_mask
                merged_obj_with_all_wall_mask = all_cand_walls_mask | mask
                nonprojected_obj_with_all_wall_img = self.rgb * np.expand_dims(
                    merged_obj_with_all_wall_mask,
                    axis=-1,
                )
                Image.fromarray(nonprojected_obj_with_all_wall_img).save(
                    nonprojected_obj_with_all_wall_img_path
                )

                obj_cand_color_walls = [
                    raw_mask_path.replace("_mask.png", "_nonprojected.png")
                    for raw_mask_path in objs_possible_mounts[name]
                ]

                if obj_cand_color_walls:
                    if self.verbose:
                        log.info("Inferring mounting type...")

                    mount_select_payload = self.gpt.payload_mount_type(
                        caption=clean_caption,
                        bbox_img_path=annotated_bbox_img_path,
                        obj_and_wall_mask_path=nonprojected_obj_with_all_wall_img_path,
                        candidates_fpaths=obj_cand_color_walls,
                    )
                    resp = self.gpt(payload=mount_select_payload, verbose=self.verbose)
                    if resp is None:
                        self.mount_info = None
                        self.wall_mount_count = None
                        return
                    resp = resp.lower()

                    if "wall" in resp:
                        is_on_floor = "floor" in resp
                        mount_walls = []
                        mount_bases = resp.split(",")
                        for base_obj in mount_bases:
                            if "wall" in base_obj:
                                wall_idx = int(base_obj[len("wall"):].strip())
                                selected_wall_path = obj_cand_color_walls[
                                    wall_idx
                                ].replace("_nonprojected.png", "_mask.png")
                                mount_walls.append(selected_wall_path)
                                wall_mount_count[selected_wall_path] = (
                                    wall_mount_count.get(selected_wall_path, 0) + 1
                                )
                        obj_mount_info["floor"] = is_on_floor
                        obj_mount_info["wall"] = mount_walls

                    elif self.infer_aligned_wall:
                        if self.verbose:
                            log.info("Inferring aligned wall...")

                        align_wall_select_payload = self.gpt.payload_align_wall(
                            caption=clean_caption,
                            bbox_img_path=annotated_bbox_img_path,
                            nonproject_obj_img_path=nonprojected_img_path,
                            obj_and_wall_mask_path=nonprojected_obj_with_all_wall_img_path,
                            candidates_fpaths=obj_cand_color_walls,
                        )
                        resp = self.gpt(payload=align_wall_select_payload, verbose=self.verbose)
                        if resp is None:
                            self.mount_info = None
                            self.wall_mount_count = None
                            return
                        resp = resp.lower()

                        if "wall" in resp:
                            mount_walls = []
                            mount_bases = resp.split(",")
                            for base_obj in mount_bases:
                                if "wall" in base_obj:
                                    wall_idx = int(base_obj[len("wall"):].strip())
                                    selected_wall_path = obj_cand_color_walls[
                                        wall_idx
                                    ].replace("_nonprojected.png", "_mask.png")
                                    mount_walls.append(selected_wall_path)
                                    wall_mount_count[selected_wall_path] = (
                                        wall_mount_count.get(selected_wall_path, 0)
                                        + 1
                                    )
                            obj_mount_info["floor"] = True
                            obj_mount_info["wall"] = mount_walls

            mount_info.append(obj_mount_info)

        for obj_mount_info in mount_info:
            if obj_mount_info["wall"] and len(obj_mount_info["wall"]) > 1:
                obj_wall_count = [
                    (wall_i, wall_mount_count.get(wall_name, 0))
                    for wall_i, wall_name in enumerate(obj_mount_info["wall"])
                ]
                obj_wall_count.sort(reverse=True, key=lambda x: x[1])
                frequent_wall_i = obj_wall_count[0][0]
                obj_mount_info["wall"].insert(
                    0,
                    obj_mount_info["wall"].pop(frequent_wall_i),
                )

        self.mount_info = mount_info
        self.wall_mount_count = wall_mount_count

    def _update_articulation_counts(self):
        articulation_counts = {}
        for i, caption in enumerate(self.phrases_recaptioned):
            if caption in self.detected_objs:
                articulated_info = self.detected_objs[caption]
            elif f"{caption}s" in self.detected_objs:
                articulated_info = self.detected_objs[f"{caption}s"]
            elif self.phrases[i] in self.detected_objs:
                # 재캡션(GPT)이 목록 밖 이름을 냈다 (예: 테이블로 잡힌 검출에 'table'). 원래 캡션의 관절 정보를 쓴다
                articulated_info = self.detected_objs[self.phrases[i]]
                log.warning(f"재캡션 '{caption}' 이 캡션 목록에 없어 원래 캡션 '{self.phrases[i]}' 의 관절 정보를 쓴다")
            else:
                # 멈추지 않는다: 관절 정보가 없는 물체로 본다 (관절 개수 0)
                articulated_info = None
                log.warning(f"캡션 '{caption}' 이 목록 {list(self.detected_objs.keys())} 에 없어 관절 없는 물체로 본다")

            if articulated_info is not None:
                log.info("-------------------")
                log.info(f"articulated caption: {caption}")
                link_count_payload = self.gpt.payload_count_drawer_door(
                    caption=caption,
                    bbox_img_path=(
                        f"{self.segmentation_dir}/{self.names[i]}_annotated_bboxes.png"
                    ),
                    nonproject_obj_img_path=(
                        f"{self.segmentation_dir}/{self.names[i]}_nonprojected.png"
                    ),
                )
                resp = self.gpt(payload=link_count_payload, verbose=self.verbose)
                if resp is None:
                    self.articulation_counts = None
                    return

                n_doors = int(resp.split(" door")[0][-1]) if "door" in resp else 0
                n_drawers = int(resp.split(" drawer")[0][-1]) if "drawer" in resp else 0

                articulation_counts[i] = (n_doors, n_drawers)
                log.info(f"new (door, drawer) count: {(n_doors, n_drawers)}")
                log.info("-------------------\n")

        self.articulation_counts = articulation_counts

    def _save_outputs(self):
        self.detected_categories_path = (
            f"{self.save_dir}/step_1_detected_categories.json"
        )
        step_1_output_info = {
            "K": self.camera_intrinsics_matrix,
            "detected_categories": self.detected_categories_path,
            "floor_mask": self.floor_mask_path,
            "wall_mask_planes": self.all_wall_mask_planes,
            "z_direction": self.z_dir,
            "origin_pos": self.origin_pos,
            "input_rgb": self.input_path,
            "input_depth": self.depth_path,
            "depth_limits": self.depth_limits,
        }
        self.step_1_output_path = f"{self.save_dir}/step_1_output_info.json"
        with open(self.step_1_output_path, "w+") as f:
            json.dump(step_1_output_info, f, indent=4, cls=NumpyTorchEncoder)

        info = {
            "names": self.names,
            "phrases": self.phrases,
            "phrases_recaptioned": self.phrases_recaptioned,
            "segmentation_dir": self.segmentation_dir,
            "articulation_counts": self.articulation_counts,
            "boxes": self.boxes.cpu().numpy(),
            "logits": self.logits.cpu().numpy(),
            "mount": self.mount_info,
        }
        with open(self.detected_categories_path, "w+") as f:
            json.dump(info, f, indent=4, cls=NumpyTorchEncoder)
