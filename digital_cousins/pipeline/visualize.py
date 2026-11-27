"""Digital Cousins scene visualization using the SAPIEN scene renderer."""

from our_method.pipeline.real_scene_generation import RealSceneGenerator


class SimulatedSceneVisualize(RealSceneGenerator):
    """Generate and render the SAPIEN Step 3 scene from Step 1 masks."""
