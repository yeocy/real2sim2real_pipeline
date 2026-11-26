"""
make_compare_grid.py — 태스크별 로봇 배치 비교 그림(robot_extrinsic/compare.png)을 한 장으로 모은다.

행 = 태스크 (번호 순), 각 행 = LIBERO 원본 | twin + 로봇 | 50% 겹침 | twin + GS 배경 합성. 행 위에 태스크 번호와 language instruction.
마지막 칸은 run_background_batch.sh 결과(robot_extrinsic_bg/composite/composite_input.png). 없으면 회색 칸.
실패한 태스크(compare.png 없음)도 넣는다: 원본(로봇 포함 입력 사진) | FAILED + 로그의 마지막 에러 줄.

  python make_compare_grid.py                       # libero_twin_scene/compare_all.png
  python make_compare_grid.py --root libero_twin_scene --width 1800
"""
import os
import glob
import json
import argparse

import cv2
import numpy as np


def clean_row(d):
    """글씨 없는 행: 원본 | twin + 로봇 | 50% 겹침 | twin + GS 배경. 원본 소스에서 다시 조립한다
    (compare.png 는 place_robot_from_extrinsic.py 가 칸 이름을 구워 넣어 글씨를 뺄 수 없다).
    셋 중 하나라도 없으면 None."""
    ref = cv2.imread(os.path.join(d, "inputs", "camera_rgb_with_robot.png"))
    twin = cv2.imread(os.path.join(d, "robot_extrinsic", "twin_with_robot.png"))
    comp = cv2.imread(os.path.join(d, "robot_extrinsic_bg", "composite", "composite_input.png"))
    if ref is None or twin is None:
        return None
    h, w = ref.shape[:2]
    twin = cv2.resize(twin, (w, h))
    panels = [ref, twin, cv2.addWeighted(ref, 0.5, twin, 0.5, 0)]
    if comp is not None:
        panels.append(cv2.resize(comp, (w, h)))
    return np.hstack(panels)


def composite_panel(d, h):
    """twin + GS 배경 합성 칸 (RoboSnap layered rendering). 없으면 회색 칸."""
    p = os.path.join(d, "robot_extrinsic_bg", "composite", "composite_input.png")
    im = cv2.imread(p)
    if im is None:
        im = np.full((h, h, 3), 70, np.uint8)
        cv2.putText(im, "no composite", (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (200, 200, 200), 4, cv2.LINE_AA)
        return im
    im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
    cv2.putText(im, "twin + robot + GS bg", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "libero_twin_scene"))
    ap.add_argument("--width", type=int, default=2400, help="한 행의 가로 픽셀")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-labels", action="store_true",
                    help="칸 이름/태스크 제목 글씨 없이 (그림용). 원본 소스에서 다시 조립한다")
    args = ap.parse_args()

    rows = []
    for d in sorted(glob.glob(os.path.join(args.root, "[0-9][0-9]_*"))):
        if not os.path.isdir(d) or os.path.basename(d).endswith(("_v1", "_prev")):
            continue
        nn = os.path.basename(d)[:2]
        if args.no_labels:
            row = clean_row(d)
            if row is None:
                print(f"[grid] SKIP   {os.path.basename(d)} (소스 없음)")
                continue
            rows.append(cv2.resize(row, (args.width, int(row.shape[0] * args.width / row.shape[1]))))
            print(f"[grid] CLEAN  {os.path.basename(d)}")
            continue
        comp = os.path.join(d, "robot_extrinsic", "compare.png")
        inputs = os.path.join(d, "inputs")
        task, status = "", "OK"
        ti = os.path.join(d, "step_3_output", "scene_0", "task_info.json")
        ci = os.path.join(inputs, "camera_info.json")
        if os.path.exists(ti):
            task = json.load(open(ti)).get("language_instruction") or ""
        elif os.path.exists(ci):
            task = json.load(open(ci)).get("task_description") or ""
        batch_log = os.path.join(args.root, "logs", "batch.log")
        finished = os.path.exists(batch_log) and any(
            l.startswith(f"[batch] task {nn} ") and ("FAILED" in l or "DONE" in l)
            for l in open(batch_log, errors="ignore"))
        if os.path.exists(comp):
            img = cv2.imread(comp)
        elif not finished and os.path.exists(batch_log):
            # 배치가 아직 이 태스크를 돌고 있다: 실패로 표시하지 않고 RUNNING 으로 넣는다
            status = "RUNNING"
            ref = cv2.imread(os.path.join(inputs, "camera_rgb_with_robot.png"))
            if ref is None:
                ref = np.zeros((1024, 1024, 3), np.uint8)
            h, w = ref.shape[:2]
            run = np.full((h, w * 2, 3), 70, np.uint8)
            cv2.putText(run, "RUNNING", (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (80, 220, 255), 6, cv2.LINE_AA)
            cv2.putText(ref, "LIBERO (original)", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
            img = np.hstack([ref, run])
        else:
            # 실패: 원본(로봇 포함) | 실패 사유 칸 2개
            status = "FAILED"
            ref = cv2.imread(os.path.join(inputs, "camera_rgb_with_robot.png"))
            if ref is None:
                ref = np.zeros((1024, 1024, 3), np.uint8)
            h, w = ref.shape[:2]
            reason = ""
            log = os.path.join(args.root, "logs", f"{nn}.log")
            if os.path.exists(log):
                errs = [l.strip() for l in open(log, errors="ignore")
                        if l.strip().split(":")[0].endswith(("Error", "Exception")) and "PIL" not in l]
                reason = errs[-1] if errs else ""
            fail = np.full((h, w * 2, 3), 70, np.uint8)
            cv2.putText(fail, "FAILED", (40, h // 2 - 40), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (80, 80, 255), 6, cv2.LINE_AA)
            for k, i in enumerate(range(0, len(reason), 70)):
                cv2.putText(fail, reason[i:i + 70], (40, h // 2 + 40 + 50 * k), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(ref, "LIBERO (original)", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
            img = np.hstack([ref, fail])
        img = np.hstack([img, composite_panel(d, img.shape[0])])
        img = cv2.resize(img, (args.width, int(img.shape[0] * args.width / img.shape[1])))
        head = np.full((50, args.width, 3), 30 if status == "OK" else 60, np.uint8)
        cv2.putText(head, f"[{nn}] {'' if status == 'OK' else '[' + status + '] '}{task}", (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255) if status == "OK" else (120, 120, 255), 2,
                    cv2.LINE_AA)
        rows.append(np.vstack([head, img, np.full((8, args.width, 3), 60, np.uint8)]))
        print(f"[grid] {status:6s} {os.path.basename(d)}")
    if not rows:
        raise SystemExit(f"compare.png 가 없다: {args.root}")
    out = args.out or os.path.join(args.root, "compare_all_clean.png" if args.no_labels else "compare_all.png")
    cv2.imwrite(out, np.vstack(rows))
    print(f"[grid] {len(rows)}개 태스크 -> {out}")


if __name__ == "__main__":
    main()
