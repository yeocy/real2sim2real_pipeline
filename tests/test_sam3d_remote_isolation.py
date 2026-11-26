"""Remote wrappers clear their workspace; every invocation needs its own directory."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('sam3d_builder_isolation',ROOT/'our_method_test/sam3d_asset_builder.py')
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


class RemoteIsolationTests(unittest.TestCase):
    def test_reserved_idle_card_does_not_block_other_available_memory(self):
        import fcntl
        import tempfile
        cards = '0, GPU-zero, 24576, 10, 0\n1, GPU-one, 24576, 5500, 25\n'
        responses = [SimpleNamespace(stdout=cards, returncode=0),
                     SimpleNamespace(stdout='GPU-one, 5500\n', returncode=0)]
        with tempfile.TemporaryDirectory() as directory:
            remote = Path(directory)/'remote'
            remote.mkdir()
            with (remote/'gpu_0.lock').open('a') as reservation:
                fcntl.flock(reservation, fcntl.LOCK_EX)
                with patch.dict(os.environ, {'PRISM_GPU_LOCK_DIR': directory}):
                    with patch.object(builder, '_remote_conf', return_value={
                            'SAM3_PASS': 'test', 'SAM3_PORT': '22', 'SAM3_USER': 'test', 'SAM3_IP': 'host'}):
                        with patch('subprocess.run', side_effect=responses):
                            self.assertEqual(builder.pick_remote_gpus(tries=1), '1')

    def test_available_memory_fallback_uses_shared_card_with_headroom(self):
        cards = '0, GPU-zero, 24576, 19000, 70\n1, GPU-one, 24576, 5500, 25\n'
        responses = [SimpleNamespace(stdout=cards, returncode=0),
                     SimpleNamespace(stdout='GPU-one, 5500\n', returncode=0)]
        with patch.object(builder, '_remote_conf', return_value={
                'SAM3_PASS': 'test', 'SAM3_PORT': '22', 'SAM3_USER': 'test', 'SAM3_IP': 'host'}):
            with patch('subprocess.run', side_effect=responses):
                self.assertEqual(builder.pick_remote_gpus(tries=1), '1')

    def test_two_calls_including_retries_cannot_share_remote_workspace(self):
        with patch.dict(os.environ,{'SAM3_WORK_DIR':'/remote/work'}):
            with patch('subprocess.run',return_value=SimpleNamespace(returncode=0)) as run:
                cmd = ['from_mask.sh','image.png','mask.npy','out','carton']
                builder._run_sam3d(cmd,{'gpus':'0'})
                builder._run_sam3d(cmd,{'gpus':'0'})
            paths = [call.kwargs['env']['SAM3_WORK_DIR'] for call in run.call_args_list]
            self.assertTrue(all(p.startswith('/remote/work/prism_jobs/') for p in paths))
            self.assertNotEqual(paths[0],paths[1])
            self.assertEqual(os.environ['SAM3_WORK_DIR'],'/remote/work')


if __name__ == '__main__':
    unittest.main()
