r"""Train one agent on one surgical task with one seed, logging learning curves to CSV.

Some examples of training commands (run from the repository folder):
    python -m surgrl.train --env NeedleReach-v0 --algo td3 --her --steps 20000 --seed 0   # NeedleReach
    python -m surgrl.train --env NeedlePick-v0 --algo bc --demos 100                      # copying only
    python -m surgrl.train --env NeedlePick-v0 --algo td3 --her --demos 100 --pretrain 10000 \
        --residual 0.2 --residual-start 0.01 --noise 0.1 --random-eps 0 --steps 30000   # final method:
                                                                                         # copy, then improve with RL

Some of the methods we tried that did not make the final method run through surgrl/experiments/train.py, which adds
its own options to this script.

The outputs of the training process are saved in the directory given by --out (default results/<env>/<tag>/seed<k>/):
    progress.csv    one row per evaluation: env_steps, episodes, eval_success, eval_return, train_success, losses, time
    config.json     every argument, for exact replication
    model_step0.pt  untrained agent (for the "before learning" video)
    model_warmup.pt after copying (--pretrain)
    model_final.pt  trained agent
"""

import argparse
import csv
import json
import os
import time

import numpy as np
import torch

from surgrl.agent import GoalActorCritic
from surgrl.envs import env_dims, make_env
from surgrl.replay import HERBuffer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for training.

    Returns:
        The parser. surgrl/experiments/train.py adds its own options to it.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--env', default='NeedleReach-v0')
    p.add_argument('--algo', default='td3', choices=['ddpg', 'td3', 'bc'])
    p.add_argument('--her', action='store_true', help='use Hindsight Experience Replay (future, k=4)')
    p.add_argument('--her-k', type=int, default=4)
    p.add_argument('--demos', type=int, default=0, help='number of scripted-expert demonstration episodes')
    p.add_argument(
        '--pretrain',
        type=int,
        default=0,
        help='offline warm-up gradient steps on the demonstrations before interaction '
        '(critic TD + actor copying the expert)',
    )
    p.add_argument(
        '--residual',
        type=float,
        default=0.0,
        help='residual RL: freeze the warm-up policy as base and learn beta * r(s,g) on top (beta)',
    )
    p.add_argument(
        '--residual-start',
        type=float,
        default=None,
        help='start beta at this value and let it grow linearly to --residual, so that RL cannot disturb the '
        'base policy before the critic has seen real practice',
    )
    p.add_argument('--residual-ramp', type=int, default=15000, help='environment steps over which beta grows')
    p.add_argument('--steps', type=int, default=20000, help='environment steps (agent interaction budget)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--demo-batch', type=int, default=64)
    p.add_argument('--updates-per-episode', type=int, default=40)
    p.add_argument('--gamma', type=float, default=0.98)
    p.add_argument('--tau', type=float, default=0.005)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--noise', type=float, default=0.2, help='Gaussian exploration noise std')
    p.add_argument('--random-eps', type=float, default=0.3, help='probability of a uniformly random action')
    p.add_argument('--eval-every', type=int, default=1000, help='env steps between evaluations')
    p.add_argument('--eval-episodes', type=int, default=10)
    p.add_argument('--bc-steps', type=int, default=20000, help='gradient steps for --algo bc')
    p.add_argument('--tag', default=None, help='results sub-folder name (default built from the flags)')
    p.add_argument('--out', default=None)
    p.add_argument('--threads', type=int, default=1)
    return p


def check_args(p: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    """Stop with a usage error when the options do not make sense together.

    Without this, --pretrain and --residual were silently ignored when there were no demos, and the run trained
    plain TD3 under a misleading name.

    Args:
        p: The parser, used to report the error.
        a: The parsed arguments.
    """
    if a.residual_start is not None and a.residual <= 0:
        p.error('--residual-start needs --residual, the value that beta grows to')
    if a.algo == 'bc' and a.demos <= 0:
        p.error('--algo bc needs --demos (the episodes to copy)')
    if (a.pretrain > 0 or a.residual > 0) and a.demos <= 0:
        p.error('--pretrain and --residual need --demos (the warm-up copies the demonstrations)')
    if a.residual > 0 and a.pretrain <= 0:
        p.error('--residual needs --pretrain (the frozen base policy is the warmed-up actor)')
    if a.bc_steps < 1 or a.steps < 1 or a.eval_every < 1:
        p.error('--steps, --bc-steps and --eval-every must be positive')


def parse_args(argv=None) -> argparse.Namespace:
    """Parse and check the command line.

    Args:
        argv: List of arguments, or None to read sys.argv.

    Returns:
        The parsed arguments.
    """
    p = build_parser()
    a = p.parse_args(argv)
    check_args(p, a)
    return a


def default_tag(a: argparse.Namespace) -> str:
    """Name of the results folder for a run, built from its options (e.g. 'TD3+HER+Demo100+WarmUp').

    Args:
        a: The parsed arguments.

    Returns:
        The tag.
    """
    if a.algo == 'bc':
        return f'BC-{a.demos}demos'
    tag = a.algo.upper() + ('+HER' if a.her else '')
    if a.demos:
        tag += (
            f'+Demo{a.demos}'
            + ('+WarmUp' if a.pretrain else '')
            + (f'+Residual{a.residual:g}' if a.residual else '')
            + ('+Ramp' if a.residual_start is not None else '')
        )
    return tag


def build(a: argparse.Namespace):
    """Create the environment and the agent for the arguments a. surgrl/experiments/train.py has its own version.

    Args:
        a: The parsed arguments.

    Returns:
        A tuple (env, agent).
    """
    env = make_env(a.env)
    agent = GoalActorCritic(
        env_dims(env),
        algo='td3' if a.algo == 'bc' else a.algo,
        gamma=a.gamma,
        lr_actor=a.lr,
        lr_critic=a.lr,
        tau=a.tau,
    )
    return env, agent


def rollout(env, policy, seed=None):
    """Run one 50-step episode.

    Args:
        env: The environment.
        policy: Function from the observation dict to an action.
        seed: Seed for ``env.reset``, which places the needle and the goal; None continues the current sequence.

    Returns:
        A tuple (episode dict with obs, ag, g and actions as float32 arrays, final success 0.0 or 1.0, total return).
    """
    obs, _ = env.reset(seed=seed)
    T = env.spec.max_episode_steps
    ep = dict(obs=[obs['observation']], ag=[obs['achieved_goal']], g=[], actions=[])
    ret, info = 0.0, {'is_success': 0.0}
    for _ in range(T):
        a = policy(obs)
        ep['g'].append(obs['desired_goal'])
        ep['actions'].append(a)
        obs, r, term, trunc, info = env.step(a)
        ret += r
        ep['obs'].append(obs['observation'])
        ep['ag'].append(obs['achieved_goal'])
        if term:  # never happens in SurRoL; kept for safety
            break
    ep = {k: np.asarray(v, np.float32) for k, v in ep.items()}
    return ep, float(info['is_success']), ret


def evaluate(env, agent, n: int, seed0: int = 10_000):
    """Run the greedy policy for n episodes (the small test during training).

    The global NumPy RNG is saved and restored, so evaluation does not alter the training goal sequence.

    Args:
        env: The environment.
        agent: The agent; its ``act`` is called without noise.
        n: Number of episodes.
        seed0: Episode i uses seed seed0 + i (10,000+, never used in training or in the final test).

    Returns:
        A tuple (mean success, mean return).
    """
    state = np.random.get_state()
    succ, rets = [], []
    for i in range(n):
        _, s, r = rollout(env, lambda o: agent.act(o['observation'], o['desired_goal']), seed=seed0 + i)
        succ.append(s)
        rets.append(r)
    np.random.set_state(state)
    return float(np.mean(succ)), float(np.mean(rets))


def collect_demos(env, n: int, seed0: int = 50_000):
    """Record scripted-expert ('oracle') episodes from SurRoL's waypoint controllers.

    Args:
        env: The environment.
        n: Number of episodes.
        seed0: Episode i uses seed seed0 + i.

    Returns:
        A tuple (list of episode dicts, expert success rate). Actions are clipped to [-1, 1].
    """
    state = np.random.get_state()
    eps, succ = [], []
    for i in range(n):
        ep, s, _ = rollout(
            env, lambda o: np.clip(env.unwrapped.get_oracle_action(o), -1, 1).astype(np.float32), seed=seed0 + i
        )
        eps.append(ep)
        succ.append(s)
    np.random.set_state(state)
    return eps, float(np.mean(succ))


def main(argv=None) -> None:
    """Parse the command-line arguments and train one run.

    Args:
        argv: List of arguments, or None to read sys.argv. The notebooks pass a list.
    """
    run(parse_args(argv))


def run(a: argparse.Namespace, build=build, bc_lr_schedule=None) -> None:
    """Train one agent on one task with one seed, writing the files listed at the top of this module.

    Args:
        a: The parsed arguments.
        build: ``build(a) -> (env, agent)``. It is called after seeding, so that the agent's initial weights depend
            only on the seed.
        bc_lr_schedule: Optional ``bc_lr_schedule(step) -> learning rate`` for --algo bc.

    Raises:
        ValueError: If --algo bc is given without demonstrations (``parse_args`` reports this earlier).
    """
    if a.algo == 'bc' and a.demos <= 0:
        raise ValueError('--algo bc needs --demos > 0')
    torch.set_num_threads(a.threads)  # limit PyTorch to the specified number of threads
    tag = a.tag or default_tag(a)
    out = a.out or os.path.join(ROOT, 'results', a.env.replace('-v0', ''), tag, f'seed{a.seed}')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'config.json'), 'w') as f:
        json.dump(vars(a) | {'tag': tag}, f, indent=2)

    np.random.seed(a.seed)  # set the global NumPy RNG seed for reproducibility
    torch.manual_seed(a.seed)  # set the global PyTorch RNG seed for reproducibility
    rng = np.random.default_rng(a.seed)
    env, agent = build(a)  # create the environment and agent based on the arguments
    dims = agent.dims
    T = env.spec.max_episode_steps

    # HER recomputes rewards for relabelled goals with the task's own (vectorised) reward function, so task-specific
    # success tests are respected.
    def reward_fn(ag, g):
        return np.asarray(env.unwrapped.compute_reward(ag, g, None), np.float32)

    buf = HERBuffer(dims, T, a.steps // T + 1, reward_fn, a.her_k, use_her=a.her, rng=rng)

    # If demonstrations are requested, collect them and store them in a separate HERBuffer.
    demo_buf, demo_success = None, None
    if a.demos > 0:
        demo_eps, demo_success = collect_demos(env, a.demos)
        demo_buf = HERBuffer(dims, T, a.demos, reward_fn, a.her_k, use_her=a.her, rng=rng)
        for ep in demo_eps:
            demo_buf.store_episode(ep)
            agent.update_normalizers(ep['obs'], np.concatenate([ep['g'], ep['ag']]))
        print(f'[{tag} s{a.seed}] {a.demos} demos collected, expert success {demo_success:.2f}', flush=True)

    # "before learning" checkpoint = the randomly initialised agent (saved before any warm-up)
    torch.save(agent.state_dict(), os.path.join(out, 'model_step0.pt'))

    # If warm-up is requested, perform the specified number of gradient steps on the demonstrations before any
    # interaction with the environment.
    if a.pretrain > 0 and demo_buf is not None and a.algo != 'bc':
        t_pre = time.time()
        for _ in range(a.pretrain):
            pre = agent.pretrain_update(demo_buf.sample(a.batch))
        print(
            f'[{tag} s{a.seed}] warm-up {a.pretrain} steps: BC {pre["bc_loss"]:.4f}  Q {pre["q_mean"]:.2f}  '
            f'({time.time() - t_pre:.0f}s)',
            flush=True,
        )
        torch.save(agent.state_dict(), os.path.join(out, 'model_warmup.pt'))
        # If residual RL is requested, enable it after warm-up so that the base policy is frozen and only the
        # residual is learned.
        if a.residual > 0:
            agent.enable_residual(beta=a.residual, lr=a.lr)

    # Here we freeze the input normalisers once they are fitted to the demonstrations. Otherwise the running
    # statistics drift towards the agent's own (very different) early states, which silently changes the
    # warm-started policy's inputs and destroys its behaviour before any gradient step (measured: 60% -> 0%).
    freeze_norm = a.pretrain > 0 and demo_buf is not None

    fields = [
        'env_steps', 'episodes', 'eval_success', 'eval_return', 'train_success', 'critic_loss', 'actor_loss',
        'q_mean', *agent.log_fields, 'wall_time',
    ]
    # the CSV file for logging the training progress; `with` closes it even if training crashes
    with open(os.path.join(out, 'progress.csv'), 'w', newline='') as fcsv:
        log = csv.DictWriter(fcsv, fieldnames=fields)
        log.writeheader()

        def write(row):
            """Write one row of the progress log, leaving the fields this run does not have empty."""
            log.writerow({k: row.get(k, '') for k in fields})
            fcsv.flush()

        if a.algo == 'bc':
            _train_bc(a, env, agent, demo_buf, write, tag, bc_lr_schedule)
        else:
            _train_rl(a, env, agent, buf, demo_buf, freeze_norm, write, tag, rng)

    # save the final trained model after all training steps are completed
    torch.save(agent.state_dict(), os.path.join(out, 'model_final.pt'))
    env.close()


def _train_bc(a, env, agent, demo_buf, write, tag, bc_lr_schedule) -> None:
    """Behaviour cloning baseline: supervised learning on the demonstrations only.

    Args:
        a: The parsed arguments.
        env: The environment, used for the small tests.
        agent: The agent; only its actor is trained.
        demo_buf: Buffer holding the demonstrations.
        write: Function that writes one row of progress.csv.
        tag: Run name, for printing.
        bc_lr_schedule: Optional ``bc_lr_schedule(step) -> learning rate``.
    """
    t0 = time.time()
    opt = agent.actor_opt
    every = max(1, a.bc_steps // 10)  # log progress every 10% of the total BC steps
    for it in range(1, a.bc_steps + 1):
        if bc_lr_schedule is not None:
            for group in opt.param_groups:
                group['lr'] = bc_lr_schedule(it)
        b = demo_buf.sample(a.batch)  # HER off for BC: original goals only (p_her = 0 when --her absent)
        x = agent._input(torch.as_tensor(b['obs']), torch.as_tensor(b['g']))
        # compute the mean squared error loss between the actor's output and the demonstration actions
        loss = ((agent.actor(x) - torch.as_tensor(b['actions'])) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()  # compute gradients
        opt.step()  # update the actor's parameters using the computed gradients
        if it % every == 0:
            es, er = evaluate(env, agent, a.eval_episodes)
            write(dict(env_steps=0, episodes=it, eval_success=es, eval_return=er, actor_loss=loss.item(),
                       wall_time=time.time() - t0))
            print(f'[{tag} s{a.seed}] bc step {it} loss {loss.item():.4f} eval {es:.2f}', flush=True)


def _train_rl(a, env, agent, buf, demo_buf, freeze_norm, write, tag, rng) -> None:
    """Reinforcement learning loop: play, store, update, and test every --eval-every steps.

    Args:
        a: The parsed arguments.
        env: The environment.
        agent: The agent.
        buf: Replay buffer for the agent's own episodes.
        demo_buf: Buffer holding the demonstrations, or None.
        freeze_norm: If True, the input normalisers are not updated with the agent's own episodes.
        write: Function that writes one row of progress.csv.
        tag: Run name, for printing.
        rng: Random generator for the exploration noise.
    """
    t0 = time.time()
    T = env.spec.max_episode_steps
    steps, episodes, train_succ, diag = 0, 0, [], {}
    # Evaluate the agent before starting the training loop
    es, er = evaluate(env, agent, a.eval_episodes)
    write(dict(env_steps=0, episodes=0, eval_success=es, eval_return=er, wall_time=0.0))

    next_eval = a.eval_every
    while steps < a.steps:
        # If residual RL is requested, gradually increase the residual beta from residual_start to residual over
        # residual_ramp steps, so the residual starts with a small say and gets more as training goes on.
        if a.residual_start is not None:
            agent.residual_beta = a.residual_start + (a.residual - a.residual_start) * min(1.0, steps / a.residual_ramp)
        ep, s, _ = rollout(env, lambda o: agent.act(o['observation'], o['desired_goal'], a.noise, a.random_eps, rng))
        buf.store_episode(ep)
        if not freeze_norm:
            agent.update_normalizers(ep['obs'], np.concatenate([ep['g'], ep['ag']]))
        steps += T
        episodes += 1
        train_succ.append(s)
        logs = []

        # Perform the specified number of gradient updates per episode. If demonstrations are available, sample a
        # batch from the demonstration buffer as well.
        for _ in range(a.updates_per_episode):
            demo_b = demo_buf.sample(a.demo_batch) if demo_buf is not None else None
            logs.append(agent.update(buf.sample(a.batch), demo_b))
        diag = {k: float(np.mean([d[k] for d in logs if k in d])) for k in logs[-1].keys() | logs[0].keys()}

        # Evaluate the agent periodically based on the specified evaluation frequency (eval_every).
        if steps >= next_eval or steps >= a.steps:
            next_eval += a.eval_every
            es, er = evaluate(env, agent, a.eval_episodes)
            row = dict(
                env_steps=steps,
                episodes=episodes,
                eval_success=es,
                eval_return=er,
                train_success=float(np.mean(train_succ[-20:])),
                wall_time=time.time() - t0,
                **diag,
            )
            write(row)
            print(
                f'[{tag} s{a.seed}] {steps:>7d} steps  eval {es:.2f}  train {row["train_success"]:.2f}  '
                f'Q {diag.get("q_mean", 0):6.2f}  {time.time() - t0:6.0f}s',
                flush=True,
            )


if __name__ == '__main__':
    main()
