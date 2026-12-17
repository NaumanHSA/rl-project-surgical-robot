import json
import os

from surgrl import evaluate as core
from surgrl.envs import env_dims
from surgrl.experiments.clock import ClockObs


def load_run(d, env, model='model_final.pt'):
    """surgrl.evaluate.load_run for every run, with or without the clock. Returns (env, agent, config).
    A run trained with --clock gets the same simulator with the time added to the observation, so runs with and without the clock can be compared in one process.
    """
    # Load the config and the agent, and wrap the environment with ClockObs if the run was trained with --clock
    with open(os.path.join(d, 'config.json')) as f:
        cfg = json.load(f)
    env = env.env if isinstance(env, ClockObs) else env  # start from the plain simulator
    env = ClockObs(env) if cfg.get('clock') else env
    return env, core.load_agent(os.path.join(d, model), env_dims(env)), cfg


def main(argv=None):
    core.main(argv, load_run=load_run)


if __name__ == '__main__':
    main()
