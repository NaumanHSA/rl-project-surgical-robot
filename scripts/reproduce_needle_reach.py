"""This module implements the reproduction of the NeedleReach in results/NeedleReach/ which is every NeedleReach run (3 seeds each), then the final exam.

The runs compare DDPG and TD3, each with and without Hindsight Experience Replay (HER), for 15,000 steps.

We can use the script from the repository folder:
    python scripts/reproduce_needle_reach.py --workers 4             # everything
    python scripts/reproduce_needle_reach.py --seeds 0               # one seed per method
    python scripts/reproduce_needle_reach.py --dry-run               # only print the commands

Each run is one process on one CPU core, and --workers runs several at the same time. Its output goes to logs/NeedleReach_<tag>_seed<k>.log and its results to results/NeedleReach/<tag>/seed<k>/. 

Time on one core, per seed: DDPG about 35 min, DDPG + HER 20 min, TD3 10 min, TD3 + HER 7 min. (Tested on Intel Ultra 7 265K, RTX 5080)
"""


import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK, ENV = 'NeedleReach', 'NeedleReach-v0'

# results folder name (tag) -> (module, arguments)
RUNS = {
    'DDPG': ('surgrl.train', ['--algo', 'ddpg', '--steps', '15000']),
    'DDPG+HER': ('surgrl.train', ['--algo', 'ddpg', '--her', '--steps', '15000']),
    'TD3': ('surgrl.train', ['--algo', 'td3', '--steps', '15000']),
    'TD3+HER': ('surgrl.train', ['--algo', 'td3', '--her', '--steps', '15000']),
}
EXAM = ('surgrl.evaluate', ['final', '--env', ENV])


def run_queue(jobs, workers):
    """Run (name, command, log file) jobs, at most `workers` at a time. Returns the names of the failed jobs."""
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


# here is the main function, which is called when the script is run directly
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workers', type=int, default=1, help='runs at the same time, one CPU core each')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--no-exam', action='store_true', help='train only, without the final exam')
    p.add_argument('--dry-run', action='store_true', help='print the commands, run nothing')
    a = p.parse_args(argv)

    jobs = []
    # we run the methods seed by seed, so that every method gets its first seed early
    for seed in a.seeds:
        for tag, (module, args) in RUNS.items():
            if os.path.exists(os.path.join(ROOT, 'results', TASK, tag, f'seed{seed}', 'model_final.pt')):
                print(f'skip    {tag} seed {seed} (already finished)')
                continue
            cmd = [sys.executable, '-m', module, '--env', ENV, *args, '--seed', str(seed), '--tag', tag]
            jobs.append((f'{tag} seed {seed}', cmd, os.path.join(ROOT, 'logs', f'{TASK}_{tag}_seed{seed}.log')))

    # the final exam is run after all training runs are finished, and it is run in the repository folder
    exam = [sys.executable, '-m', EXAM[0], *EXAM[1]]

    # here we either print the commands (dry run) or run them
    if a.dry_run:
        for _, cmd, _ in jobs + ([] if a.no_exam else [('exam', exam, None)]):
            print(' '.join(['python', *cmd[1:]]))
        return
    os.makedirs(os.path.join(ROOT, 'logs'), exist_ok=True)
    print(f'{len(jobs)} runs to train, {a.workers} at a time', flush=True)
    failed = run_queue(jobs, a.workers)
    if failed:
        sys.exit(f'{len(failed)} runs failed (see logs/): {", ".join(failed)}. The exam was not run.')
    if not a.no_exam:
        print('final exam ...', flush=True)
        subprocess.run(exam, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
