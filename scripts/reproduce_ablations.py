"""Reproduce results/ablations/NeedlePick/: the final NeedlePick method with one part changed at a time, then the exam.

Each ablation is the command of the final method (scripts/reproduce_needle_pick.py) with one change:

    NoRamp      beta is 0.2 from the first step (no --residual-start)
    Beta0.1     the correction grows to 0.1 instead of 0.2
    Beta0.4     the correction grows to 0.4 instead of 0.2
    NoHER       no Hindsight Experience Replay (no --her)
    DDPG        DDPG instead of TD3 (--algo ddpg)
    TrainNoise  the exploration of the NeedleReach runs: noise 0.2 and 30% random actions
    Demos25     25 demonstrations instead of 100
    Demos50     50 demonstrations instead of 100

Three seeds (0, 1, 2) each; the final method itself has five seeds in results/NeedlePick/. Use it from the
repository folder:
    python scripts/reproduce_ablations.py --workers 8              # train what is missing, then the exam
    python scripts/reproduce_ablations.py --only NoHER DDPG        # some ablations only
    python scripts/reproduce_ablations.py --dry-run                # only print the commands

The exam is the same 100-episode final test as for the other methods (seeds 20,000+), one process per ablation, and
writes results/ablations/NeedlePick/final_eval.csv. Each run takes about 20 min on one core (CPU only), like the final
method; all 24 take about 1 hour with --workers 8, and the exam about 5 min more.
"""

import argparse
import glob
import os
import sys

import pandas as pd
from job_queue import run_queue
from reproduce_needle_pick import ENV, FINAL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join('results', 'ablations', 'NeedlePick')


def changed(drop=(), replace=None, add=()):
    """The arguments of the final method with some removed, some values replaced and some added.

    Args:
        drop: Options to remove, with their value if they have one (e.g. '--residual-start').
        replace: Dict of option -> new value.
        add: Extra arguments.

    Returns:
        The list of arguments.
    """
    replace = replace or {}
    args, i = [], 0
    while i < len(FINAL):
        opt = FINAL[i]
        has_value = i + 1 < len(FINAL) and not FINAL[i + 1].startswith('--')
        value = FINAL[i + 1] if has_value else None
        i += 2 if has_value else 1
        if opt in drop:
            continue
        args += [opt] + ([replace.get(opt, value)] if has_value else [])
    return args + list(add)


# results folder name (tag) -> arguments for surgrl.train
ABLATIONS = {
    'NoRamp': changed(drop=('--residual-start',)),
    'Beta0.1': changed(replace={'--residual': '0.1'}),
    'Beta0.4': changed(replace={'--residual': '0.4'}),
    'NoHER': changed(drop=('--her',)),
    'DDPG': changed(replace={'--algo': 'ddpg'}),
    'TrainNoise': changed(replace={'--noise': '0.2', '--random-eps': '0.3'}),
    'Demos25': changed(replace={'--demos': '25'}),
    'Demos50': changed(replace={'--demos': '50'}),
}


def main(argv=None):
    """Train the missing ablation runs, then run the exam on all of them.

    Args:
        argv: List of arguments, or None to read sys.argv.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--workers', type=int, default=1, help='runs at the same time, one CPU core each')
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--only', nargs='+', choices=list(ABLATIONS), default=list(ABLATIONS))
    p.add_argument('--no-exam', action='store_true', help='train only, without the exam')
    p.add_argument('--dry-run', action='store_true', help='print the commands, run nothing')
    a = p.parse_args(argv)

    jobs = []
    for seed in a.seeds:
        for tag in a.only:
            out = os.path.join(OUT, tag, f'seed{seed}')
            if os.path.exists(os.path.join(ROOT, out, 'model_final.pt')):
                print(f'skip    {tag} seed {seed} (already finished)')
                continue
            cmd = [sys.executable, '-m', 'surgrl.train', '--env', ENV, *ABLATIONS[tag], '--seed', str(seed),
                   '--tag', tag, '--out', out]
            jobs.append((f'{tag} seed {seed}', cmd, os.path.join(ROOT, 'logs', f'ablation_{tag}_seed{seed}.log')))
    exams = [
        (f'exam {tag}',
         [sys.executable, '-m', 'surgrl.evaluate', 'final', '--env', ENV, '--results', os.path.dirname(OUT),
          '--tags', tag, '--no-baselines', '--out', os.path.join(OUT, f'exam_{tag}.csv')],
         os.path.join(ROOT, 'logs', f'ablation_exam_{tag}.log'))
        for tag in a.only
    ]

    if a.dry_run:
        for _, cmd, _ in jobs + ([] if a.no_exam else exams):
            print(' '.join(['python', *cmd[1:]]))
        return
    os.makedirs(os.path.join(ROOT, 'logs'), exist_ok=True)
    print(f'{len(jobs)} runs to train, {a.workers} at a time', flush=True)
    failed = run_queue(jobs, a.workers)
    if failed:
        sys.exit(f'{len(failed)} runs failed (see logs/): {", ".join(failed)}. The exam was not run.')
    if a.no_exam:
        return
    failed = run_queue(exams, a.workers)
    if failed:
        sys.exit(f'exam failed for: {", ".join(failed)} (see logs/)')
    parts = sorted(glob.glob(os.path.join(ROOT, OUT, 'exam_*.csv')))
    pd.concat([pd.read_csv(f) for f in parts]).to_csv(os.path.join(ROOT, OUT, 'final_eval.csv'), index=False)
    for f in parts:
        os.remove(f)
    print('wrote', os.path.join(OUT, 'final_eval.csv'))


if __name__ == '__main__':
    main()
