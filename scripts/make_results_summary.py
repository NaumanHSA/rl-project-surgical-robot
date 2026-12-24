"""Rebuild results/summary/: the data of every result, and results_summary.md with the tables and the statistics.

    python scripts/make_results_summary.py

It only reads files: the exams in results/<task>/final_eval.csv and results/ablations/NeedlePick/final_eval.csv,
the learning curves in results/**/progress.csv, and the simulator tests that scripts/make_report_figures.py keeps in
assets/report/ (run that script first if they are missing). It takes a few seconds.

Every number is over the training seeds (5 per method, 3 per ablation). Success is the share of the 100 final-test
episodes that end with the goal within 5 mm; steps away is how many of the 50 steps the goal was not met. The 95%
intervals are bootstrap intervals of the mean over seeds (surgrl/stats.py), and p is the exact two-sided
Mann-Whitney test on the seed scores, so with 5 against 5 seeds it cannot go below 0.008.
"""

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from surgrl.stats import bootstrap_ci, mann_whitney_p, prob_improvement  # noqa: E402

RESULTS = os.path.join(ROOT, 'results')
REPORT = os.path.join(ROOT, 'assets', 'report')
OUT = os.path.join(RESULTS, 'summary')
FINAL = 'TD3+HER+Demo100+WarmUp+Residual0.2+Ramp'
BEST_COPY = 'BC-100demos+Clock+LRDecay'

# results folder (tag) -> name used in the tables, in table order
METHODS = {
    'NeedleReach': {
        'TD3+HER': 'TD3 + HER', 'DDPG+HER': 'DDPG + HER', 'TD3': 'TD3', 'DDPG': 'DDPG',
        'Scripted expert': 'Scripted expert', 'Random': 'Random actions',
    },
    'NeedlePick': {
        FINAL: 'Final method', BEST_COPY: 'Copying + clock + decay', 'BC-100demos+Clock': 'Copying + clock',
        'BC-100demos+LRDecay': 'Copying + decay', 'BC-100demos': 'Copying only',
        FINAL + '+Clock': 'Final method + clock', 'TD3+HER+Demo100+QF-BC+WarmUp': 'TD3 + HER + Q-filter',
        'DDPG+HER+Demo100+QF-BC': 'DDPG + HER + Q-filter', 'TD3+HER': 'RL only (TD3 + HER)',
        'Scripted expert': 'Scripted expert', 'Random': 'Random actions',
    },
}
ABLATIONS = {
    'NoRamp': 'No ramp (beta 0.2 from the start)', 'Beta0.1': 'beta grows to 0.1', 'Beta0.4': 'beta grows to 0.4',
    'NoHER': 'No HER', 'DDPG': 'DDPG instead of TD3', 'TrainNoise': 'Training noise 0.2 + 30% random actions',
    'Demos25': '25 demonstrations', 'Demos50': '50 demonstrations',
}
# robot labels used by scripts/make_report_figures.py -> names in the tables
ROBOTS = {'copy': 'Copying only', 'best_copy': 'Copying + clock + decay', 'before_rl': 'Final method, before RL',
          'after_rl': 'Final method', 'expert': 'Scripted expert'}


def per_seed(exam: pd.DataFrame, names: dict, task: str) -> pd.DataFrame:
    """Success (%) and steps away of every run in an exam table.

    Args:
        exam: A final_eval.csv table (one row per episode).
        names: Results folder -> method name, in table order.
        task: Task name, for the task column.

    Returns:
        One row per (method, seed), in table order.
    """
    exam = exam.assign(away=-exam.ret)
    rows = exam.groupby(['tag', 'seed']).agg(success=('success', 'mean'), away=('away', 'mean')).reset_index()
    rows = rows[rows.tag.isin(names)]
    rows = rows.assign(task=task, method=rows.tag.map(names), success_percent=rows.success * 100,
                       steps_away=rows.away.round(2), order=rows.tag.map(list(names).index))
    rows['results_folder'] = rows.tag.where(~rows.tag.isin(['Random', 'Scripted expert']), '')
    return rows.sort_values(['order', 'seed'])[
        ['task', 'method', 'results_folder', 'seed', 'success_percent', 'steps_away']]


def fmt_ci(values) -> str:
    """'mean [low, high]' of the per-seed values, with a 95% bootstrap interval of the mean."""
    if len(values) < 2:
        return f'{np.mean(values):.1f}'
    mean, lo, hi = bootstrap_ci(values, stat=np.mean)
    return f'{mean:.1f} [{lo:.1f}, {hi:.1f}]'


def fmt_p(p: float) -> str:
    """A p-value with three decimals, or '-' when there is nothing to test."""
    return '-' if p is None or np.isnan(p) else f'{p:.3f}'


def method_table(rows: pd.DataFrame, reference: str) -> str:
    """Markdown table of the methods of one task, each compared with the reference method.

    Args:
        rows: Output of :func:`per_seed`.
        reference: Method name the p-values compare with.

    Returns:
        The table.
    """
    ref = rows[rows.method == reference]
    lines = ['| Method | Success per seed (%) | Success (%) [95% CI] | Steps away [95% CI] | p (success) | '
             'p (steps away) | P(better than ' + reference + ') |', '|---|---|---|---|---|---|---|']
    for method, d in rows.groupby('method', sort=False):
        trained = len(d) > 1
        same = method == reference or not trained
        lines.append(
            f'| {method} | {", ".join(f"{v:.0f}" for v in d.success_percent) if trained else "-"} | '
            f'{fmt_ci(d.success_percent.values)} | {fmt_ci(d.steps_away.values)} | '
            f'{"-" if same else fmt_p(mann_whitney_p(d.success_percent, ref.success_percent))} | '
            f'{"-" if same else fmt_p(mann_whitney_p(d.steps_away, ref.steps_away))} | '
            f'{"-" if same else f"{prob_improvement(d.success_percent, ref.success_percent):.2f}"} |')
    return '\n'.join(lines)


def training_time() -> pd.DataFrame:
    """Wall-clock minutes of the training loop of every run, from the last row of its progress.csv.

    Returns:
        One row per method: the median minutes per run, every seed, and the total.
    """
    rows = []
    for task, names in METHODS.items():
        for tag, name in names.items():
            files = sorted(glob.glob(os.path.join(RESULTS, task, tag, 'seed*', 'progress.csv')))
            if not files:
                continue
            with open(os.path.join(os.path.dirname(files[0]), 'config.json')) as f:
                cfg = json.load(f)
            minutes = [pd.read_csv(f).wall_time.iloc[-1] / 60 for f in files]
            row = dict(task=task, results_folder=tag, method=name, demos=cfg.get('demos', 0),
                       env_steps=0 if cfg['algo'] == 'bc' else cfg['steps'], warmup_updates=cfg.get('pretrain', 0),
                       run_min=round(float(np.median(minutes)), 2))
            row.update({f'seed{k}_min': round(m, 2) for k, m in enumerate(minutes)})
            rows.append(row | dict(total_min=round(sum(minutes), 2)))
    return pd.DataFrame(rows)


def saved(kind: str, pattern: str) -> pd.DataFrame:
    """Concatenate the simulator tests that scripts/make_report_figures.py keeps in assets/report/<kind>/."""
    files = sorted(glob.glob(os.path.join(REPORT, kind, pattern)))
    if not files:
        raise SystemExit(f'no files in assets/report/{kind}/: run python scripts/make_report_figures.py first')
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def main() -> None:
    """Write results/summary/data/*.csv and results/summary/results_summary.md."""
    os.makedirs(os.path.join(OUT, 'data'), exist_ok=True)
    data = os.path.join(OUT, 'data')

    # results of every run
    seeds = pd.concat([per_seed(pd.read_csv(os.path.join(RESULTS, t, 'final_eval.csv')), n, t)
                       for t, n in METHODS.items()])
    seeds.to_csv(os.path.join(data, 'results_per_seed.csv'), index=False)
    ablation_exam = os.path.join(RESULTS, 'ablations', 'NeedlePick', 'final_eval.csv')
    ablations = per_seed(pd.read_csv(ablation_exam), ABLATIONS, 'NeedlePick') if os.path.exists(ablation_exam) else None
    if ablations is not None:
        ablations.to_csv(os.path.join(data, 'ablations_per_seed.csv'), index=False)
    times = training_time()
    times.to_csv(os.path.join(data, 'training_time.csv'), index=False)

    # the simulator tests behind the report figures, in one file each
    outcomes = saved('outcomes', 'NeedlePick_*.csv')
    outcomes['label'] = outcomes.label.map(ROBOTS)
    outcomes.to_csv(os.path.join(data, 'needlepick_outcomes.csv'), index=False)
    noise = saved('noise', 'NeedlePick_*.csv')
    noise['label'] = noise.label.map(ROBOTS)
    noise[['label', 'seed', 'noise', 'level', 'episode', 'success', 'ret']].to_csv(
        os.path.join(data, 'needlepick_noise_test.csv'), index=False)
    saved('distance', 'NeedleReach_*.csv').to_csv(os.path.join(data, 'needlereach_distance.csv'), index=False)
    her = pd.read_csv(os.path.join(REPORT, 'her', 'NeedleReach.csv'))
    her.to_csv(os.path.join(data, 'needlereach_her_samples.csv'), index=False)

    # how far the NeedlePick robots get, and when they close the jaw
    ok = outcomes.success == 1
    parts = pd.DataFrame({
        'success': ok, 'lifted, missed': outcomes.lifted & ~ok,
        'closed, no lift': ~outcomes.lifted & ~ok & outcomes.closed,
        'never closed': ~outcomes.lifted & ~ok & ~outcomes.closed, 'label': outcomes.label})
    counts = parts.groupby('label', sort=False).sum().astype(int)
    jaw = outcomes.groupby('label', sort=False).jaw_close_step.median()

    # the noise test: success (%) at each level, mean over seeds
    noise_tab = (noise.groupby(['noise', 'label', 'level', 'seed']).success.mean() * 100).groupby(
        ['noise', 'label', 'level']).mean()

    pick, reach = seeds[seeds.task == 'NeedlePick'], seeds[seeds.task == 'NeedleReach']
    md = [
        '# Results summary: NeedleReach and NeedlePick',
        '',
        'Written by `python scripts/make_results_summary.py` from the files in `results/` and `assets/report/`.',
        '',
        'Every method was trained with 5 seeds (0 to 4), each ablation with 3 (0 to 2). Each trained robot then took '
        'the same final test: 100 episodes with environment seeds 20,000 to 20,099, never used in training, without '
        'exploration noise. Success is the share of episodes that end with the goal within 5 mm. Steps away is how '
        'many of the 50 steps the goal was not met (lower is faster). Brackets are 95% bootstrap intervals of the '
        'mean over seeds. p is the exact two-sided Mann-Whitney test on the seed scores against the first method of '
        'the table (with 5 against 5 seeds it cannot go below 0.008), and P(better) is the probability that a random '
        'seed of the method beats a random seed of the first method (ties count half).',
        '',
        '## NeedleReach',
        '',
        method_table(reach, 'TD3 + HER'),
        '',
        f'HER on 100 episodes of random actions: {her.own_goal.mean() * 100:.2f}% of sampled transitions are rewarded '
        f'with their own goal, {her.her_batch.mean() * 100:.1f}% with HER (k = 4).',
        '',
        '## NeedlePick: every method',
        '',
        method_table(pick, 'Final method'),
        '',
        '## NeedlePick: how far the robot gets (all test episodes of all seeds)',
        '',
        '| Robot | Episodes | Success | Lifted, missed | Closed, no lift | Never closed | Jaw closes (median step) |',
        '|---|---|---|---|---|---|---|',
        *[f'| {lab} | {counts.loc[lab].sum()} | {" | ".join(str(v) for v in counts.loc[lab])} | {jaw[lab]:.0f} |'
          for lab in counts.index],
        '',
        '## NeedlePick: noise test (success %, mean over seeds)',
        '',
        'Action noise is a standard deviation on actions in [-1, 1]; sensor noise is in millimetres, on what the robot '
        'sees. Without noise, these robots score as in the final test above.',
        '',
    ]
    for kind, d in noise_tab.groupby(level='noise'):
        d = d.droplevel('noise').unstack('level')
        md += [f'**{kind.capitalize()} noise**', '', '| Robot | ' + ' | '.join(f'{c:g}' for c in d.columns) + ' |',
               '|---|' + '---|' * len(d.columns), *[f'| {lab} | ' + ' | '.join(f'{v:.1f}' for v in row) + ' |'
                                                     for lab, row in d.iterrows()], '']
    if ablations is not None:
        ref = pick[pick.method == 'Final method']
        md += ['## NeedlePick: ablations of the final method', '',
               'One change at a time to the final method (`scripts/reproduce_ablations.py`), 3 seeds each, against '
               'the 5 seeds of the final method. With 3 against 5 seeds p cannot go below 0.036.', '',
               method_table(pd.concat([ref, ablations]), 'Final method'), '']
    md += ['## Training time', '',
           'Wall-clock minutes of the training loop on one CPU core (Intel Core Ultra 7 265K), from the last row of '
           '`progress.csv`; collecting the demonstrations and the warm-up come on top (a few minutes for '
           'the methods with a warm-up). Several runs shared the machine, so single runs can be slower than the '
           'median.', '',
           '| Task | Method | Median per run (min) | All seeds (min) |', '|---|---|---|---|',
           *[f'| {r.task} | {r.method} | {r.run_min:.1f} | {r.total_min:.0f} |' for r in times.itertuples()], '']
    with open(os.path.join(OUT, 'results_summary.md'), 'w') as f:
        f.write('\n'.join(md))
    print('wrote', os.path.relpath(os.path.join(OUT, 'results_summary.md'), ROOT), 'and', os.path.relpath(data, ROOT))


if __name__ == '__main__':
    main()
