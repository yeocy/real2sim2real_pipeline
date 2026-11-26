"""Queue coordinators must not initialize OmniGibson or reserve CUDA memory."""
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from our_method.pipeline.pose_augmentation import infer_depth


class OfflineWorkerTests(unittest.TestCase):
    def test_offline_imports_work_without_a_visible_gpu(self):
        code = ("import sys;sys.path.insert(0,'our_method_test');import apply_topk_augmentations;"
                "import digital_cousins;assert 'omnigibson' not in sys.modules")
        result = subprocess.run([sys.executable,'-c',code],
                                cwd=Path(__file__).resolve().parents[1],
                                env=dict(os.environ,PRISM_OFFLINE_SCENE_WORKER='1',CUDA_VISIBLE_DEVICES=''),
                                capture_output=True,text=True,timeout=60)
        self.assertEqual(result.returncode,0,result.stderr)

    def test_depth_prediction_is_isolated_in_gpu_child(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory)/'image.png'
            image.write_bytes(os.urandom(32))
            expected = np.ones((16,16),np.float32)

            def execute(args,env,**kwargs):
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'0')
                np.save(args[4],expected)

            with patch.dict(os.environ,PRISM_OFFLINE_SCENE_WORKER='1',CUDA_VISIBLE_DEVICES='',PRISM_RENDER_CUDA_VISIBLE_DEVICES='0'):
                with patch('our_method.utils.gpu_slot.gpu_slot',return_value=nullcontext()):
                    with patch('subprocess.run',side_effect=execute) as run:
                        np.testing.assert_array_equal(infer_depth(image),expected)
                        run.assert_called_once()


if __name__ == '__main__':
    unittest.main()
