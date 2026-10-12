"""Runs a worker script inside a model's conda env as a subprocess (one env per model)."""
import os
import shutil
import subprocess
import sys

from .config import env_python, resolve

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKERS = os.path.join(REPO, "workers")


def run_worker(cfg, model, script, args, cwd=None, extra_env=None, log=None, isolated=False):
    """python [-I] <workers/script> <args> in envs.<model>; raises on a non-zero exit. stdout/stderr go to `log` (a path)
    when given, else to this process."""
    env = dict(os.environ)
    if cfg.get("hf_home"):
        env["HF_HOME"] = resolve(cfg["hf_home"])
    env["PYTHONUNBUFFERED"] = "1"
    env.update(extra_env or {})
    cmd = [env_python(cfg, model)] + (["-I"] if isolated else []) + [os.path.join(REPO, script) if "/" in script else os.path.join(WORKERS, script)] + [str(a) for a in args]
    lim = (cfg.get("mem_limit_gb") or {}).get(model)
    if lim and shutil.which("systemd-run"):
        # cap this worker's RAM in its own cgroup: if it runs out, only the worker is killed (not the desktop session)
        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={lim}G", "-p", "MemorySwapMax=0"] + cmd
    if log:
        with open(log, "a") as f:
            f.write("$ " + " ".join(cmd) + "\n")
            f.flush()
            r = subprocess.run(cmd, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(cmd, cwd=cwd, env=env)
    if r.returncode != 0:
        msg = f"worker {script} (env {cfg['envs'].get(model)}) failed with exit code {r.returncode}"
        if r.returncode in (137, -9) and lim:
            msg += f" (killed: probably over mem_limit_gb.{model} = {lim} GB)"
        if log:
            msg += f"; see {log}"
        print(msg, file=sys.stderr)
        raise RuntimeError(msg)
