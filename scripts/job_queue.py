"""Shared helper for the reproduce_*.py scripts: runs jobs in parallel, one process per CPU core."""

import os
import subprocess
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_queue(jobs, workers: int) -> list:
    """Run jobs, at most `workers` at a time, each with its output in its own log file.

    Args:
        jobs: List of (name, command, log file) tuples. The command is a list, run from the repository folder.
        workers: Number of jobs running at the same time.

    Returns:
        The names of the jobs that failed (non-zero exit code).
    """
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    queue, running, failed = list(jobs), [], []
    try:
        while queue or running:
            while queue and len(running) < workers:
                name, cmd, log_path = queue.pop(0)
                log = open(log_path, 'w')  # closed below, when the job ends (or in `finally`)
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
                status = 'done   ' if proc.returncode == 0 else 'FAILED '
                print(f'{status} {name}  ({(time.time() - start) / 60:.0f} min)', flush=True)
            time.sleep(2)
    finally:  # on Ctrl+C, stop the runs still going and close their logs
        for proc, _, log, _ in running:
            proc.terminate()
            log.close()
    return failed
