"""Digital Cousins Step 3 scene generation using SAPIEN meshes."""

from our_method.pipeline.real_scene_generation import RealSceneGenerator


class SimulatedSceneGenerator(RealSceneGenerator):
    """Keep the original Digital Cousins entry point with SAPIEN behavior."""
