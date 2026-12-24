"""Shared helper for the reproduce_*.py scripts: runs training jobs in parallel, one process per CPU core."""

import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def run_queue(jobs, workers):
    """ Run (name, command, log file) jobs, at most `workers` at a time. Returns the names of the failed jobs. """
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    queue, running, failed = list(jobs), [], []
    while queue or running:
        while queue and len(running) < workers:
            name, cmd, log_path = queue.pop(0)
            log = open(log_path, 'w')
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((proc, name, log, time.time()))
            print(f'start   {name}', flush=True)
        for job in running[:]:
            proc, name, log, start = job
            if proc.poll() is None:
                continue
            running.remove(job)
            log.close()
            if proc.returncode != 0:
                failed.append(name)
            print(f'{"done   " if proc.returncode == 0 else "FAILED "} {name}  ({(time.time() - start) / 60:.0f} min)', flush=True)
        time.sleep(2)
    return failed
