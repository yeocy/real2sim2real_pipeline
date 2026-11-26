"""SAM3 must honor its reservation rather than silently defaulting to cuda:0."""
import fcntl
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from our_method.pipeline import content_refine


class SAM3SchedulingTests(unittest.TestCase):
    def test_selected_device_is_forwarded_and_private_launcher_is_removed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            upstream = root/'upstream.sh'
            original = '#!/bin/bash\nssh host "bash \'$SAM3_REMOTE_DIR/run_infer.sh\' --images test"\n'
            upstream.write_text(original)
            locks = root/'locks'
            (locks/'remote').mkdir(parents=True)
            output = root/'output'
            launchers = []

            def execute(args, env, **kwargs):
                launcher = Path(args[1])
                launchers.append(launcher)
                self.assertEqual(env['PRISM_SAM3_GPU'], '3')
                self.assertIn('CUDA_VISIBLE_DEVICES=$PRISM_SAM3_GPU bash', launcher.read_text())
                with (locks/'remote/gpu_3.lock').open('a') as handle:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                output.mkdir()
                (output/'results.json').write_text(json.dumps([]))
                return SimpleNamespace(returncode=0, stdout='', stderr='')

            helper = SimpleNamespace(pick_remote_gpus=lambda **kwargs: '3')
            with patch.dict(os.environ, {'PRISM_GPU_LOCK_DIR': str(locks)}):
                with patch.dict('sys.modules', {'our_method_test.sam3d_asset_builder': helper}):
                    with patch.object(content_refine, 'SAM3_REMOTE', str(upstream)):
                        with patch.object(content_refine.subprocess, 'run', side_effect=execute):
                            self.assertEqual(content_refine._sam3(str(root), str(output), ['carton']), {})
            self.assertEqual(upstream.read_text(), original)
            self.assertFalse(launchers[0].exists())
            with (locks/'remote/gpu_3.lock').open('a') as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)


if __name__ == '__main__':
    unittest.main()
