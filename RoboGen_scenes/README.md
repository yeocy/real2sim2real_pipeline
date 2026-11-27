# SAPIEN task scenes

The former RoboGen/PyBullet bridge has been retired. Task scenes are produced directly by `our_method.pipeline.task_scene_generation.TaskSceneGenerator` and stored in `OUTPUT_DIR/task_scene_generation/sapien/scene_info.json`.

Load or render a saved task scene with:

```bash
/home/yeocy/Downloads/myanaconda/envs/airlab_sapien/bin/python \
  our_method/scripts/load_scene.py --scene_info_path OUTPUT_DIR/task_scene_generation/sapien/scene_info.json
```
