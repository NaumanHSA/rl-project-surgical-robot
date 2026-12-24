r"""Train the methods we tried: surgrl.train, with the same arguments, plus four options of its own.

    --qfilter [--lambda-bc 8]   Q-filtered copying (Nair et al., 2018)
    --td3bc [--alpha-bc 2.5]    always-on copying with the Q term rescaled by alpha/mean|Q| (Fujimoto and Gu, 2021)
    --clock                     the elapsed time t/T added to the observation (Pardo et al., 2018)
    --lr-decay                  --algo bc only: the learning rate shrinks from --lr to 0 along a cosine

Examples (run from the repository folder):
    python -m surgrl.experiments.train --env NeedlePick-v0 --algo td3 --her --demos 100 --qfilter \
        --pretrain 5000 --steps 20000                                                   # the earlier main method
    python -m surgrl.experiments.train --env NeedlePick-v0 --algo ddpg --her --demos 100 --qfilter
    python -m surgrl.experiments.train --env NeedlePick-v0 --algo bc --demos 100 --clock --lr-decay

Training itself is surgrl.train.run: only the environment, the agent and the copying learning rate differ.
"""

import numpy as np

from surgrl import train as core
from surgrl.agent import GoalActorCritic
from surgrl.envs import env_dims, make_env
from surgrl.experiments.agents import QFilterAgent, TD3BCAgent
from surgrl.experiments.clock import ClockObs


def build_parser():
    """Build the parser of surgrl.train with the four options of this module added.

    Returns:
        The parser.
    """
    p = core.build_parser()
    p.description = __doc__
    g = p.add_argument_group('experiments')
    g.add_argument('--qfilter', action='store_true', help='add the Q-filtered behaviour-cloning actor loss')
    g.add_argument('--lambda-bc', type=float, default=8.0)
    g.add_argument(
        '--td3bc',
        action='store_true',
        help='always-on BC on demo samples with the Q term scaled by alpha/mean|Q| (Fujimoto and Gu, 2021)',
    )
    g.add_argument('--alpha-bc', type=float, default=2.5, help='alpha, for --td3bc and the residual actor loss')
    g.add_argument(
        '--clock',
        action='store_true',
        help='add the elapsed time t/T to the observation, so the policy can follow an expert that waits and then '
        'acts (Pardo et al., 2018)',
    )
    g.add_argument(
        '--lr-decay',
        action='store_true',
        help='--algo bc only: shrink the learning rate from --lr to 0 along a cosine, so that training settles '
        'instead of jumping around until the last update',
    )
    return p


def parse_args(argv=None):
    """Parse and check the command line.

    Args:
        argv: List of arguments, or None to read sys.argv.

    Returns:
        The parsed arguments.
    """
    p = build_parser()
    a = p.parse_args(argv)
    core.check_args(p, a)
    if a.lr_decay and a.algo != 'bc':
        p.error('--lr-decay only works with --algo bc')
    if a.qfilter and a.td3bc:
        p.error('choose one of --qfilter and --td3bc')
    return a


def default_tag(a):
    """Name of the results folder for a run, built from its options (e.g. 'BC-100demos+Clock+LRDecay').

    Args:
        a: The parsed arguments.

    Returns:
        The tag.
    """
    if a.algo == 'bc':
        return f'BC-{a.demos}demos' + ('+Clock' if a.clock else '') + ('+LRDecay' if a.lr_decay else '')
    tag = a.algo.upper() + ('+HER' if a.her else '')
    if a.demos:
        tag += (
            f'+Demo{a.demos}'
            + ('+QF-BC' if a.qfilter else '')
            + ('+TD3BC' if a.td3bc else '')
            + ('+WarmUp' if a.pretrain else '')
            + (f'+Residual{a.residual:g}' if a.residual else '')
            + ('+Ramp' if a.residual_start is not None else '')
        )
    return tag + ('+Clock' if a.clock else '')


def build(a):
    """Build the environment and the agent, based on the arguments.

    Args:
        a: The parsed arguments.

    Returns:
        A tuple (env, agent). The env has the clock added with --clock, and the agent is a QFilterAgent with
        --qfilter, a TD3BCAgent with --td3bc, or the plain GoalActorCritic otherwise.
    """
    env = make_env(a.env)  # Create the environment
    if a.clock:
        env = ClockObs(env)
    cls = QFilterAgent if a.qfilter else TD3BCAgent if a.td3bc else GoalActorCritic
    extra = dict(lambda_bc=a.lambda_bc) if a.qfilter else {}
    agent = cls(
        env_dims(env),
        algo='td3' if a.algo == 'bc' else a.algo,
        gamma=a.gamma,
        lr_actor=a.lr,
        lr_critic=a.lr,
        tau=a.tau,
        q_scale=a.alpha_bc,
        **extra,
    )
    return env, agent


def main(argv=None):
    """Train the agent, with the same arguments as surgrl.train plus --qfilter, --td3bc, --clock and --lr-decay.

    Args:
        argv: List of arguments, or None to read sys.argv.
    """
    a = parse_args(argv)
    a.tag = a.tag or default_tag(a)
    schedule = None
    if a.lr_decay:

        def schedule(it):
            """Cosine learning rate: --lr at the start, 0 at the last update."""
            return a.lr * 0.5 * (1 + np.cos(np.pi * it / a.bc_steps))
    # Here we add methods to the core training loop
    core.run(a, build=build, bc_lr_schedule=schedule)


if __name__ == '__main__':
    main()
