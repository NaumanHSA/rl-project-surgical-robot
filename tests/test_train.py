"""Tests of the command line of surgrl.train, and one very short training run on NeedleReach (needs PyBullet)."""

import json

import pandas as pd
import pytest

from surgrl.envs import env_dims, make_env
from surgrl.train import default_tag, main, parse_args

FINAL = ['--env', 'NeedlePick-v0', '--algo', 'td3', '--her', '--demos', '100', '--pretrain', '10000',
         '--residual', '0.2', '--residual-start', '0.01']


def test_final_method_tag():
    assert default_tag(parse_args(FINAL)) == 'TD3+HER+Demo100+WarmUp+Residual0.2+Ramp'
    assert default_tag(parse_args(['--algo', 'bc', '--demos', '100'])) == 'BC-100demos'


@pytest.mark.parametrize('argv', [
    ['--algo', 'bc'],                                     # copying with nothing to copy
    ['--pretrain', '100'],                                # warm-up without demos
    ['--residual', '0.2'],                                # residual without demos
    ['--demos', '10', '--residual', '0.2'],               # residual without warm-up
    ['--residual-start', '0.01'],                         # a ramp to nowhere
    ['--algo', 'bc', '--demos', '5', '--bc-steps', '0'],  # no training at all
])
def test_inconsistent_options_are_usage_errors(argv):
    with pytest.raises(SystemExit) as e:
        parse_args(argv)
    assert e.value.code == 2  # argparse's usage error, not a traceback


def test_needle_reach_sizes():
    env = make_env('NeedleReach-v0')
    try:
        assert env_dims(env) == dict(obs=7, goal=3, act=5)
        assert env.spec.max_episode_steps == 50
    finally:
        env.close()


def test_short_training_run_writes_its_files(tmp_path):
    out = tmp_path / 'run'
    main(['--env', 'NeedleReach-v0', '--her', '--steps', '100', '--eval-every', '50', '--eval-episodes', '1',
          '--updates-per-episode', '2', '--out', str(out)])
    assert {'config.json', 'progress.csv', 'model_step0.pt', 'model_final.pt'} <= {p.name for p in out.iterdir()}
    assert json.loads((out / 'config.json').read_text())['tag'] == 'TD3+HER'
    assert list(pd.read_csv(out / 'progress.csv').env_steps) == [0, 50, 100]


def test_short_copying_run_with_few_steps(tmp_path):
    # --bc-steps below 10 used to divide by zero when choosing when to log
    main(['--env', 'NeedlePick-v0', '--algo', 'bc', '--demos', '2', '--bc-steps', '5', '--eval-episodes', '1',
          '--out', str(tmp_path / 'bc')])
    assert len(pd.read_csv(tmp_path / 'bc' / 'progress.csv')) == 5
