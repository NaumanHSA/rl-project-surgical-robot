# Teaching a Surgical Robot with Reinforcement Learning

This project teaches a simulated surgical robot to do simple surgical training tasks by trial and error.
The robot is a model of the da Vinci Research Kit, simulated in [SurRoL](https://github.com/med-air/SurRoL),
an open-source simulator built on the PyBullet physics engine.

We look at four tasks from SurRoL. They get harder from left to right:

![The four SurRoL tasks](figures/tasks.png)

| Task | What the robot has to do | Status |
|---|---|---|
| **NeedleReach** | Move the tip of its tool to a target point above a needle | Done |
| **NeedlePick** | Pick up a needle and carry it to a target point (the red ball) | Done |
| **GauzeRetrieve** | Pick up a piece of gauze and carry it to a target point | First try only (future work) |
| **PegTransfer** | Lift a peg off one post and place it on another post | Planned |

This README covers the two finished tasks.

## Words used in this README

- **Reinforcement learning (RL).** The robot tries actions, gets a score, and slowly learns which actions
  lead to a good score. Nobody tells it the right action.
- **Episode.** One attempt at the task. Every episode is 50 steps long. At each step the robot moves its tool a
  little, turns it, and opens or closes its jaw.
- **Reward.** The score for one step: 0 if the task is done at that step, otherwise -1. The robot gets no hint
  about whether it is getting closer, which makes learning hard.
- **Actor and critic.** The two neural networks the robot learns with. The *actor* decides what to do.
  The *critic* estimates how good an action is, and the actor learns to pick actions that the critic rates highly.
- **DDPG and TD3.** Two standard RL methods that use an actor and a critic. TD3 is an improved version of
  DDPG that is less likely to overestimate how good an action is.
- **HER (Hindsight Experience Replay).** A trick for learning from failure. When the robot misses the target,
  we also store the attempt as if the place it actually reached had been the target. A failed attempt then
  still teaches the robot how to reach *some* point.
- **Expert demonstrations.** SurRoL includes a scripted expert: a fixed set of rules that solves each task
  (for NeedlePick: move above the needle, go down, close the jaw, lift, carry). We record 100 of its episodes.
- **Behaviour cloning (copying).** Ordinary supervised learning: show the actor what the expert saw, and train
  it to give the same action as the expert. No reward and no practice.

## How we measure success

An episode is a **success** if, at its last step, the goal is within 5 mm of the target:
the tool tip in NeedleReach, the needle in NeedlePick.

Every method is trained 3 times, with 3 different random seeds. After training, each robot sits a **final exam** of
100 new episodes. The exam episodes are never used during training. During the exam the robot does not
explore; it always takes the action it thinks is best. The tables show the average over the 3 seeds.

We also report **steps away**: how many of the 50 steps the goal was *not* at the target. Lower means the
robot finished the task sooner and stayed there.

## NeedleReach: practice alone is enough, but only with HER

The robot has to move its tool tip to a random point in space. We trained four methods for 15,000 steps each:
DDPG and TD3, each with and without HER.

![NeedleReach learning curves](figures/needle_reach_learning.png)

| Method | Exam success | Steps away (of 50) |
|---|---|---|
| DDPG without HER | 0% | 50 |
| TD3 without HER | 0% | 50 |
| DDPG + HER | **100%** | 5.4 |
| TD3 + HER | **100%** | 5.4 |
| Random actions (for comparison) | 1% | 50 |
| Scripted expert (for comparison) | 100% | 18.9 |

- **HER makes the difference.** Without it, the robot almost never reaches the target by chance, so every
  reward is -1 and there is nothing to learn from. With HER, both methods solve the task within 4,000 steps.
- **The trained robot is faster than the expert.** It reaches the target in about 5 steps; the scripted expert
  needs about 19.

## NeedlePick: copy the expert first, then improve with RL

Picking up a needle is much harder. The robot must line up with the needle and close its jaw at the right
moment, and the needle only moves once it is grasped. The NeedleReach method (TD3 + HER) gets **0%** here: random
practice never picks up the needle, so even HER has nothing useful to learn from.

### Our final method

1. **Record** 100 expert demonstrations.
2. **Copy.** Train the actor to copy the expert for 10,000 updates. At the same time the critic learns how good
   the expert's actions are.
3. **Freeze** the copying actor, so practice can no longer change it.
4. **Learn a correction on top.** A second actor learns a small correction that is added to the frozen
   actor's action. At the start the correction is exactly zero, so the robot behaves like the copy.
   This idea is called residual reinforcement learning.
5. **Let the correction grow.** At first the correction can change an action by at most 0.01 (a full
   movement is 1). Over the first 15,000 practice steps this limit grows to 0.2. Early on the critic is still
   inaccurate, so its mistakes can do little harm. Once it has seen real practice, it gets more freedom.
6. **Practise** for 30,000 steps with TD3 + HER. To explore, the robot adds a little random noise to its
   actions, but it never takes completely random actions. Each training batch also mixes in some expert data,
   so the robot keeps seeing successful grasps.

![NeedlePick learning curve of the final method](figures/needle_pick_final_method.png)

| Robot | Exam success (per seed) | Steps away (of 50) |
|---|---|---|
| Copying only (behaviour cloning) | 58% (50, 66, 59) | 43.6 |
| Final method, after copying, before any RL | 46% (51, 82, 5) | 45.2 |
| **Final method, after RL** | **95% (95, 95, 96)** | **27.2** |
| Scripted expert (for comparison) | 100% | 39.0 |

- **RL raised success from 46% to 95%**, and made the three seeds agree closely.
- **RL found a faster way than the expert.** The expert waits until everything is lined up almost perfectly
  and closes the jaw at about step 31. Our robot closes it at about step 18 (medians over the 300 exam episodes),
  so the needle spends 27 steps away from the target instead of 39.
- **The robot copes better with shaky movements.** We added random noise (standard deviation 0.05) to every
  action and ran the 100 exam episodes again. The best copying-only robot (clock + decay, see below) dropped
  from 91% to 39%, while the final method kept 86% (means over the 3 seeds; saved in `results/report/noise/`).
  The RL robot practised with noise, so it learned to recover; the copying robot only ever saw perfect
  demonstrations.

### What else we tried

![NeedlePick final exam for every method](figures/needle_pick_exam.png)

| Idea | Exam success | What happened |
|---|---|---|
| Give the robot a **clock** (how much of the episode has passed) | Copying: 58% to 84% | The expert waits above the needle, then closes the jaw. Without a clock, both moments look the same to the robot. |
| **Learning-rate decay** (smaller and smaller updates near the end of training) | Copying: 58% to 78% | The result no longer depends on where training happens to stop. |
| Clock and decay together | Copying: 91% | The best robot that only copies. |
| Keep copying while practising, but only where the critic rates the expert's action higher (**Q-filter**), with TD3 or DDPG | 0% to 11% | Practice used many completely random actions, which spoiled the precise grasp the robot had copied. |
| Final method **with the clock** | 44% instead of 95% | The robot sticks to the expert's slow timetable, and RL makes it worse. |

The clock and learning-rate decay help a robot that only copies, but they do not help RL, so the final method
does not use them. Their code lives in `surgrl/experiments/`.

## Repository layout

```
surgrl/                 our RL code, written from scratch in PyTorch
  agent.py              actor-critic agent (DDPG, TD3, residual correction)
  networks.py           actor and critic networks
  replay.py             replay buffer with HER
  normalizer.py         input normalisation
  envs.py               creates the SurRoL tasks as Gymnasium environments
  train.py              training (command line)
  evaluate.py           final exam, noise tests, trajectories and videos (command line)
  stats.py, viz.py      statistics and plotting helpers
  experiments/          methods we tried that did not make it into the final method
surrol/                 the SurRoL simulator, ported to Python 3.11 and Gymnasium (MIT licence)
needle_reach.ipynb      NeedleReach, step by step
needle_pick.ipynb       NeedlePick, step by step, from the first failure to the final method
results/                trained robots, learning curves and exam results, one folder per task
  report/               simulator tests the report figures need (noise test, exam outcomes, rendered scenes, ...)
  difficulty/           random actions and the scripted expert on all four tasks
scripts/                scripts that rebuild results/ and the figures
figures/                figures used in this README
assets/                 report figures (assets/figures/) and the agent demo video
```

The notebooks import all algorithms from `surgrl/`, so they run the same code as the scripts. Their own
training runs are saved in `notebook_runs/`, which is not part of the repository.

## How to run it

You need Python 3.11. Everything runs on the CPU; the physics simulation is the slow part.

```bash
pip install -r requirements.txt
```

**Rebuild all results.** Each script trains every method of its task with 3 seeds, then runs the final exam.
Runs that already exist in `results/` are skipped, so a stopped script can be started again.

```bash
python scripts/reproduce_needle_reach.py --workers 4                    # 4 methods x 3 seeds
python scripts/reproduce_needle_pick.py --workers 4                     # final method, baselines and experiments
python scripts/reproduce_needle_pick.py --workers 4 --no-experiments    # final method and baselines only
python scripts/reproduce_gauze_retrieve.py --workers 4                  # first try at GauzeRetrieve (future work)
python scripts/make_figures.py                                          # redraw the README figures
python scripts/make_report_figures.py                                   # redraw the report figures in assets/figures/
```

`--workers` is the number of runs trained at the same time. On one core of an Intel Core Ultra 7 265K, one
TD3 + HER run on NeedleReach took about 7 minutes and one run of the final NeedlePick method about 17 minutes.

**Train one robot with the final method:**

```bash
python -m surgrl.train --env NeedlePick-v0 --algo td3 --her --demos 100 --pretrain 10000 \
    --residual 0.2 --residual-start 0.01 --noise 0.1 --random-eps 0 --steps 30000 \
    --eval-every 2500 --eval-episodes 40 --seed 0 --out runs/final_seed0
```

It prints the success on 40 test episodes every 2,500 steps, and saves the robot and its learning curve in
`runs/final_seed0/`. Without `--out` it saves to `results/` and replaces the saved run with the same seed.

## Credits

The simulator in `surrol/` is SurRoL by Med-AIR@CUHK, released under the MIT licence
(see `surrol/LICENSE_SurRoL`). We ported it to Python 3.11 and Gymnasium. All RL code in `surgrl/` is our own.
