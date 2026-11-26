"""Optional process-shared GPU slots for concurrent offline scene jobs."""
from contextlib import contextmanager
import os,time,fcntl
from pathlib import Path

@contextmanager
def gpu_slot():
    directory=os.getenv('PRISM_GPU_LOCK_DIR')
    if not directory:
        yield
        return
    root=Path(directory);root.mkdir(parents=True,exist_ok=True)
    handle=None
    while handle is None:
        for i in range(int(os.getenv('PRISM_GPU_SLOTS','2'))):
            candidate=(root/f'slot_{i}.lock').open('a')
            try:fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:candidate.close();continue
            handle=candidate;break
        if handle is None:time.sleep(.05)
    try:yield
    finally:fcntl.flock(handle,fcntl.LOCK_UN);handle.close()
