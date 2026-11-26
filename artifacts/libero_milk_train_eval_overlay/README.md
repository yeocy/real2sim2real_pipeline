# Milk scene training vs evaluation camera overlay

Training source: `kdg@AIRLab_Lib_01:/mnt/d01/kdg/AnyTask/datasets/milk_iter1_top1/dataset_milk_scene07_D50_iter1_aug26_D76.hdf5`, SHA256 `7e88d9d3c02f07b885b5b79edf5e39be34e013e2c2e0cdc05184c705e43fe90d` (the recorded source hash in the training plan).

Training samples: first RGB frame of `demo_0` and `demo_60`, from `obs/agentview_image` and `obs/eye_in_hand_image` respectively. `demo_0` shows the base scene; `demo_60` shows one augmented appearance.

Evaluation sample: the first observation passed to the 10k scene07 iter1 policy on original LIBERO initial state 000, from `experiments/libero_object_milk_scene07_iter1_pi05_eval/results/by_checkpoint/pi05_scene07_iter1_261026_142651/checkpoint-10000/original_scene_force1000_seed76_dualview_nativefov_live50/original_000/first_policy_observation.npz`, keys `observation/image` and `observation/wrist_image`.

Each image is 256×256 RGB. The overlay averages corresponding pixel values (50% each), without registration, crop, flip, exposure adjustment, or color matching. Difference panels show per-pixel mean absolute RGB difference in orange. They show domain and viewpoint differences, not a calibrated causal measure of policy performance.

Run `python make_overlay.py` in this directory to regenerate the two comparison figures from the PNG source-frame copies.
