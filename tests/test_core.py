"""Tests of the parts of surgrl/ that the results depend on: HER, the normaliser, the agent and the statistics.

None of them needs the simulator, so they run in a few seconds:

    python -m pytest
"""

import numpy as np
import pytest
import torch

from surgrl.agent import GoalActorCritic
from surgrl.normalizer import Normalizer
from surgrl.replay import HERBuffer
from surgrl.stats import bootstrap_ci, iqm, mann_whitney_p, prob_improvement

DIMS = dict(obs=7, goal=3, act=5)  # the sizes of NeedleReach
T = 50
THRESHOLD = 0.025  # 5 mm in simulator units, as in SurRoL


def reward_fn(ag, g):
    """The sparse SurRoL reward: 0 within the threshold, -1 otherwise."""
    return -(np.linalg.norm(ag - g, axis=-1) > THRESHOLD).astype(np.float32)


def episode(rng):
    """A random episode whose goal is never reached, with the shapes the buffer expects."""
    ag = np.cumsum(rng.normal(0, 0.01, (T + 1, 3)), axis=0).astype(np.float32)
    return dict(obs=rng.normal(size=(T + 1, 7)).astype(np.float32), ag=ag,
                g=np.full((T, 3), 10.0, np.float32), actions=rng.uniform(-1, 1, (T, 5)).astype(np.float32))


def filled_buffer(use_her=True, n=20):
    rng = np.random.default_rng(0)
    buf = HERBuffer(DIMS, T, n, reward_fn, her_k=4, use_her=use_her, rng=rng)
    for _ in range(n):
        buf.store_episode(episode(rng))
    return buf


def test_her_relabels_four_in_five_goals():
    batch = filled_buffer().sample(20_000)
    assert batch['relabelled'].mean() == pytest.approx(0.8, abs=0.01)


def test_her_reward_matches_relabelled_goal():
    batch = filled_buffer().sample(5_000)
    assert np.array_equal(batch['rewards'], reward_fn(batch['ag_next'], batch['g']))
    # the goal is never reached, so only relabelled transitions can be rewarded
    assert (batch['rewards'][~batch['relabelled']] == -1).all()
    assert (batch['rewards'][batch['relabelled']] == 0).any()


def test_her_goal_comes_from_a_later_step_of_the_same_episode():
    buf = filled_buffer(n=1)
    batch = buf.sample(2_000)
    her = batch['relabelled']
    later = [np.flatnonzero((buf.ag[0] == g).all(axis=1)) for g in batch['g'][her]]
    current = [np.flatnonzero((buf.ag[0] == a).all(axis=1)) for a in batch['ag'][her]]
    assert all(lt.max() > c.min() for lt, c in zip(later, current, strict=True))


def test_no_her_keeps_every_goal():
    batch = filled_buffer(use_her=False).sample(1_000)
    assert not batch['relabelled'].any()
    assert (batch['g'] == 10.0).all()


def test_buffer_overwrites_the_oldest_episode():
    buf = filled_buffer(n=3)
    first = buf.obs[0].copy()
    buf.store_episode(episode(np.random.default_rng(1)))
    assert len(buf) == 3 and buf.ptr == 1 and not np.array_equal(buf.obs[0], first)


def test_normalizer_matches_numpy_and_torch():
    rng = np.random.default_rng(0)
    x = rng.normal(3.0, 2.0, (1000, 4))
    norm = Normalizer(4)
    norm.update(x)
    assert norm.mean == pytest.approx(x.mean(0), abs=1e-4)
    assert norm.std == pytest.approx(x.std(0), rel=1e-3)
    as_numpy = norm.normalize(x.astype(np.float32))
    as_torch = norm.normalize(torch.as_tensor(x, dtype=torch.float32)).numpy()
    assert np.allclose(as_numpy, as_torch, atol=1e-5)


def test_normalizer_state_dict_round_trip():
    norm, copy = Normalizer(3), Normalizer(3)
    norm.update(np.random.default_rng(0).normal(size=(50, 3)))
    copy.load_state_dict(norm.state_dict())
    x = np.ones((2, 3), np.float32)
    assert np.array_equal(norm.normalize(x), copy.normalize(x))


def test_residual_policy_starts_as_the_base_policy():
    torch.manual_seed(0)
    agent = GoalActorCritic(DIMS)
    rng = np.random.default_rng(0)
    obs, goal = rng.normal(size=(8, 7)).astype(np.float32), rng.normal(size=(8, 3)).astype(np.float32)
    before = np.stack([agent.act(o, g) for o, g in zip(obs, goal, strict=True)])
    agent.enable_residual(beta=0.2)
    after = np.stack([agent.act(o, g) for o, g in zip(obs, goal, strict=True)])
    assert np.allclose(before, after)
    assert all(not p.requires_grad for p in agent.base_actor.parameters())


def test_agent_round_trip_through_state_dict():
    torch.manual_seed(0)
    agent = GoalActorCritic(DIMS)
    agent.enable_residual(beta=0.2)
    loaded = GoalActorCritic(DIMS)
    loaded.load_state_dict(agent.state_dict())
    obs, goal = np.zeros(7, np.float32), np.ones(3, np.float32)
    assert np.array_equal(agent.act(obs, goal), loaded.act(obs, goal))
    assert loaded.residual_beta == 0.2


def test_update_runs_and_keeps_actions_in_range():
    torch.manual_seed(0)
    agent = GoalActorCritic(DIMS)
    buf = filled_buffer()
    logs = [agent.update(buf.sample(64)) for _ in range(4)]
    assert {'critic_loss', 'q_mean'} <= logs[-1].keys()
    a = agent.act(np.zeros(7, np.float32), np.zeros(3, np.float32), 0.5, 0.0, np.random.default_rng(0))
    assert a.shape == (5,) and (np.abs(a) <= 1).all()


def test_unknown_algorithm_is_refused():
    with pytest.raises(ValueError):
        GoalActorCritic(DIMS, algo='sac')


def test_statistics():
    assert iqm([0, 1, 2, 3, 4, 5, 6, 100]) == pytest.approx(3.5)
    assert prob_improvement([2, 3], [1, 1]) == 1.0
    assert prob_improvement([1], [1]) == 0.5
    assert mann_whitney_p([95, 95, 96, 93, 93], [94, 90, 90, 92, 100]) == pytest.approx(0.3095, abs=1e-3)
    assert mann_whitney_p([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) == pytest.approx(0.0079, abs=1e-4)
    assert mann_whitney_p([1, 1], [1, 1]) == 1.0
    mean, lo, hi = bootstrap_ci([90, 92, 94, 96, 98], stat=np.mean)
    assert lo <= mean <= hi and mean == 94
