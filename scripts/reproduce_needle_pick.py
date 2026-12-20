"""This script reproduces the results in results/NeedlePick/: every NeedlePick run (3 seeds each), then the final exam.

To reproduce all the results, we need the following runs:
    the final method    copy the expert, then improve with a growing residual RL correction (surgrl.train)
    its baselines       pure RL (TD3 + HER) and copying only (behaviour cloning) (surgrl.train)
    the experiments     the methods we tried that did not make the final method  (surgrl.experiments.train)

We can use the script from the repository folder:
    python scripts/reproduce_needle_pick.py --workers 4                    # everything
    python scripts/reproduce_needle_pick.py --workers 4 --no-experiments   # the final method and its baselines only
    python scripts/reproduce_needle_pick.py --seeds 0                      # one seed per method
    python scripts/reproduce_needle_pick.py --dry-run                      # only print the commands

Each run is one process on one CPU core, and --workers runs several at the same time. Its output goes to
logs/NeedlePick_<tag>_seed<k>.log and its results to results/NeedlePick/<tag>/seed<k>/. 

Runs that are already finished (model_final.pt exists) are skipped, so the script can be stopped and started again; delete a run's folder to train it again. 

Time on one core of an Intel Core Ultra 7 265K, per seed: final method about 17 min, pure RL 7 min, copying 3 min; experiments about 45 min. All 27 runs (9 methods x 3 seeds) take about 3.5 hours on one core, or about 1 hour with --workers 4.
"""

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASK, ENV = 'NeedlePick', 'NeedlePick-v0'

FINAL = [
    '--algo', 'td3', 
    '--her', 
    '--demos', '100',   # TD3 + HER, with 100 expert demonstrations
    '--pretrain', '10000', # copy the expert first (warm-up)
    '--residual', '0.2', 
    '--residual-start', '0.01',  # then learn a correction that grows from 0.01 to 0.2
    '--noise', '0.1', 
    '--random-eps', '0', # practise with only a little randomness
    '--steps', '30000', 
    '--eval-every', '2500', 
    '--eval-episodes', '40'
]

# results folder name (tag) -> (module, arguments)
RUNS = {
    'TD3+HER+Demo100+WarmUp+Residual0.2+Ramp': ('surgrl.train', FINAL),
    'TD3+HER': ('surgrl.train', ['--algo', 'td3', '--her', '--steps', '20000', '--eval-every', '2000']),
    'BC-100demos': ('surgrl.train', ['--algo', 'bc', '--demos', '100', '--eval-episodes', '20']),
}
# define the experiments we tried that did not make the final method
EXPERIMENTS = {
    'TD3+HER+Demo100+QF-BC+WarmUp': ('surgrl.experiments.train', [
        '--algo', 'td3', '--her', '--demos', '100', '--qfilter', '--pretrain', '5000', '--steps', '20000', '--eval-every', '2000'
    ]),

    'DDPG+HER+Demo100+QF-BC': ('surgrl.experiments.train', [
        '--algo', 'ddpg', '--her', '--demos', '100', '--qfilter', '--steps', '20000', '--eval-every', '2000'
    ]),

    'BC-100demos+Clock': ('surgrl.experiments.train', ['--algo', 'bc', '--demos', '100', '--clock']),
    'BC-100demos+LRDecay': ('surgrl.experiments.train', ['--algo', 'bc', '--demos', '100', '--lr-decay']),
    'BC-100demos+Clock+LRDecay': ('surgrl.experiments.train', ['--algo', 'bc', '--demos', '100', '--clock', '--lr-decay']),
    'TD3+HER+Demo100+WarmUp+Residual0.2+Ramp+Clock': ('surgrl.experiments.train', FINAL + ['--clock']),
}
EXAM = ('surgrl.experiments.evaluate', ['final', '--env', ENV])


# method to run a queue of jobs, at most `workers` at a time. Returns the names of the failed jobs.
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
            print(f'{"done   " if proc.returncode == 0 else "FAILED "} {name}  ({(time.time() - start) / 60:.0f} min)',
                  flush=True)
        time.sleep(2)
    return failed


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workers', type=int, default=1, help='runs at the same time, one CPU core each')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--no-experiments', action='store_true', help='only the final method and its baselines')
    p.add_argument('--no-exam', action='store_true', help='train only, without the final exam')
    p.add_argument('--dry-run', action='store_true', help='print the commands, run nothing')
    a = p.parse_args(argv)

    # define the experiments we tried that did not make the final method
    runs = RUNS if a.no_experiments else {**RUNS, **EXPERIMENTS}
    jobs = []
    for seed in a.seeds:  # seed by seed, so that every method gets its first seed early
        for tag, (module, args) in runs.items():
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
