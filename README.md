# Teaching a Surgical Robot with Reinforcement Learning

This project teaches a simulated surgical robot to do simple surgical training tasks by trial and error.
The robot is a model of the da Vinci Research Kit, simulated in [SurRoL](https://github.com/med-air/SurRoL),
an open-source simulator built on the PyBullet physics engine.

We teach it two tasks from SurRoL. The second one is much harder than the first:

![The two tasks: NeedleReach and NeedlePick](figures/tasks.png)

| Task | What the robot has to do |
|---|---|
| **NeedleReach** | Move the tip of its tool to a target point above a needle (the red ball) |
| **NeedlePick** | Pick up a needle and carry it to a target point (the red ball) |

Two more SurRoL tasks are left for [future work](#future-work).

The videos [assets/NeedlePick_learning.mp4](assets/NeedlePick_learning.mp4) (29 seconds) and  [assets/NeedleaReach_learning.mp4](assets/NeedleReach_learning.mp4) (23 seconds) show the robots before and after learning, on test scenes
they never saw in training for the NeedlePick and NeedleReach tasks, in NeedlePick the agent's actions after performing Warm-up are also  displayed.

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

Every method is trained 5 times, with 5 different random seeds. After training, each robot sits a **final exam** of
100 new episodes. The exam episodes are never used during training. During the exam the robot does not
explore; it always takes the action it thinks is best. The tables show the average over the 5 seeds.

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
  reward is -1 and there is nothing to learn from. With HER, both methods solve the task within 6,000 steps.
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
| Copying only (behaviour cloning) | 61% (50, 66, 59, 85, 43) | 43.0 |
| Final method, after copying, before any RL | 58% (51, 82, 5, 87, 65) | 43.9 |
| **Final method, after RL** | **94% (95, 95, 96, 93, 93)** | **28.3** |
| Scripted expert (for comparison) | 100% | 39.0 |

- **RL raised success from 58% to 94%**, and made the five seeds agree closely (93% to 96%).
- **RL found a faster way than the expert.** The expert waits until everything is lined up almost perfectly
  and closes the jaw at about step 31. Our robot closes it at about step 18 (medians over the 500 exam episodes),
  so the needle spends 28 steps away from the target instead of 39.
- **The robot copes better with shaky movements.** We added random noise (standard deviation 0.05) to every
  action and ran the 100 exam episodes again. The best copying-only robot (clock + decay, see below) dropped
  from 93% to 41%, while the final method kept 85% (means over the 5 seeds; saved in
  `results/summary/data/needlepick_noise_test.csv`).
  The RL robot practised with noise, so it learned to recover; the copying robot only ever saw perfect
  demonstrations.

### What else we tried

![NeedlePick final exam for every method](figures/needle_pick_exam.png)

| Idea | Exam success | What happened |
|---|---|---|
| Give the robot a **clock** (how much of the episode has passed) | Copying: 61% to 87% | The expert waits above the needle, then closes the jaw. Without a clock, both moments look the same to the robot. |
| **Learning-rate decay** (smaller and smaller updates near the end of training) | Copying: 61% to 79% | The result no longer depends on where training happens to stop. |
| Clock and decay together | Copying: 93% | The best robot that only copies. It succeeds about as often as the final method (94%), but it is slower: 40 steps away instead of 28. |
| Keep copying while practising, but only where the critic rates the expert's action higher (**Q-filter**), with TD3 or DDPG | 4% (DDPG) and 11% (TD3) | Practice used many completely random actions, which spoiled the precise grasp the robot had copied. |
| Final method **with the clock** | 49% instead of 94% | The robot sticks to the expert's slow timetable, and RL makes it worse. |

The clock and learning-rate decay help a robot that only copies. The final method uses neither: the clock makes
RL worse, and we only tested decay with copying. Their code lives in `surgrl/experiments/`.

### Ablations: which parts of the final method matter

To check that each part of the final method earns its place, we trained it again with one part changed at a time
(3 seeds each, the same 100-episode exam). The runs are in `results/ablations/NeedlePick/`.

![Ablations of the final method](assets/report/figures/fig12_ablations.png)

| Change to the final method | Exam success | Steps away (of 50) |
|---|---|---|
| None (the final method, 5 seeds) | **94%** | 28.3 |
| No ramp: the correction can be 0.2 from the first step | 92% | 29.0 |
| The correction grows to 0.1 instead of 0.2 | 85% | 34.6 |
| The correction grows to 0.4 instead of 0.2 | 87% | 26.0 |
| 50 demonstrations instead of 100 | 92% | 29.4 |
| 25 demonstrations instead of 100 | 80% | 34.2 |
| No HER | 78% | 35.5 |
| DDPG instead of TD3 | 68% | 32.5 |
| The exploration of NeedleReach (noise 0.2 and 30% random actions) | 7% | 48.5 |

- **Gentle practice is the biggest single factor.** With the clumsy exploration that was harmless on NeedleReach,
  the robot falls to 7%, which is the same failure we saw with the Q-filter and test in `needle_pick.ipynb` (step 5.2).
- **TD3 and HER still matter** once there are demonstrations: DDPG loses 26 points and dropping HER loses 17.
- **0.2 is the right size for the correction.** At 0.1 it is too small to fix the copied grasp, while at 0.4 the
  robot is faster when it works (26 steps away) but less reliable. The ramp adds about 3 points on top.
- **Half the demonstrations are almost enough** (92% with 50), but with 25 the copy it starts from is too poor.

With 3 seeds per ablation the smallest possible p-value against the 5 seeds of the final method is 0.036, so these
show the size of each effect rather than prove small ones.

The full results, with confidence intervals, p-values, the noise tests, the ablations and training times, are in
[results/summary/results_summary.md](results/summary/results_summary.md). `scripts/make_results_summary.py` writes
it, and its data, from the files in `results/` and `assets/report/`.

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
  stats.py              statistics: confidence intervals, p-values, probability of improvement
  viz.py                helpers for the notebooks (learning curves, side-by-side animations)
  experiments/          methods we tried that did not make it into the final method
tests/                  unit tests (python -m pytest)
surrol/                 the SurRoL simulator, ported to Python 3.11 and Gymnasium (MIT licence)
needle_reach.ipynb      NeedleReach, step by step
needle_pick.ipynb       NeedlePick, step by step, from the first failure to the final method
results/                trained robots, learning curves and exam results, one folder per task
  ablations/            the final method with one part changed at a time (3 seeds each)
  summary/              summary of all results (results_summary.md), with its data
scripts/                scripts that rebuild the training results, the exams and the figures
figures/                figures used in this README
assets/                 the agent demo video and the material for the report
  report/               report figures (figures/) and the simulator tests they need (noise test, exam outcomes, ...)
```

The notebooks import all algorithms from `surgrl/`, so they run the same code as the scripts. Their own
training runs are saved in `notebook_runs/`, which is not part of the repository.

## How to run it

**Set up.** You need Python 3.11. Everything runs on the CPU; the physics simulation is the slow part. Run every
command below from the main folder of the repository, with the virtual environment active.

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Test the saved robots again.** The trained robots are in `results/`, so this needs no training. It runs the final
exam again and overwrites `final_eval.csv`.

```bash
python -m surgrl.evaluate final --env NeedleReach-v0
python -m surgrl.experiments.evaluate final --env NeedlePick-v0    # also loads the robots with a clock
```

On a different computer the numbers can change slightly. Every run is seeded (NumPy, PyTorch and the simulator), and
on the same computer the exam gives the same result every time: when we ran the exam of the ablations a second time,
all 24 scores came out identical. PyBullet's physics is not bit-for-bit the same across processors and library builds,
however. When we repeated the NeedleReach exam on a second computer every success rate stayed the same, but the
final distance changed in some failed episodes, and NeedlePick depends on contact between the jaw and the needle, so
its success rates may move by a point or two per seed.

**Rebuild all results.** Each script trains every method of its task with 5 seeds, then runs the final exam.
Runs that already exist in `results/` are skipped, so a stopped script can be started again. To train a run again,
delete its folder first. `--dry-run` prints the commands without running them.

```bash
python scripts/reproduce_needle_reach.py --workers 4                 # 4 methods x 5 seeds
python scripts/reproduce_needle_pick.py --workers 4                  # final method, baselines and experiments
python scripts/reproduce_needle_pick.py --workers 4 --no-experiments # final method and baselines only
python scripts/reproduce_ablations.py --workers 4                    # 8 ablations x 3 seeds, then their exam
python scripts/make_readme_figures.py                                # redraw the README figures
python scripts/make_report_figures.py                                # redraw the report figures in assets/report/figures/
python scripts/make_results_summary.py                               # rewrite results/summary/
python scripts/make_agent_video.py --task NeedlePick --workers 4     # record robot and rebuild assets/NeedlePick_learning.mp4
```

`--workers` is the number of runs trained at the same time. On one core of an Intel Core Ultra 7 265K, one
TD3 + HER run on NeedleReach took about 7 minutes and one run of the final NeedlePick method about 20 minutes.

**Train one robot with the final method:**

```bash
python -m surgrl.train --env NeedlePick-v0 --algo td3 --her --demos 100 --pretrain 10000 \
    --residual 0.2 --residual-start 0.01 --noise 0.1 --random-eps 0 --steps 30000 \
    --eval-every 2500 --eval-episodes 40 --seed 0 --out runs/final_seed0
```

It prints the success on 40 test episodes every 2,500 steps, and saves the robot and its learning curve in
`runs/final_seed0/`. Without `--out` it saves to `results/` and replaces the saved run with the same seed.

**Test a robot with noise, or record a video of it:**

```bash
python -m surgrl.evaluate robust --env NeedlePick-v0 --tags TD3+HER+Demo100+WarmUp+Residual0.2+Ramp
python -m surgrl.evaluate video --env NeedlePick-v0 --tag TD3+HER+Demo100+WarmUp+Residual0.2+Ramp
```

The first command adds noise to what the robot sees or to its actions, at several strengths, and writes
`results/NeedlePick/robustness.csv`. The second writes `videos/NeedlePick_before_after.mp4` and saves some of the
frames in `figures/frames/`.

**Run the tests.** They check HER, the input normalisation, the residual policy, the statistics and the command line,
and train two tiny runs (about 15 seconds in total):

```bash
python -m pytest
```

**Open the notebooks.** `needle_reach.ipynb` and `needle_pick.ipynb` go through each task step by step. Start Jupyter
from the main folder, so the notebooks can import `surgrl/`:

```bash
jupyter notebook
```

In VS Code, choose the Python of `.venv` as the kernel. `needle_pick.ipynb` includes a full 30,000-step run of the
final method, so running it from top to bottom takes a while.

## Future work

SurRoL has two more tasks that we would like to try next:

| Task | What the robot has to do |
|---|---|
| **GauzeRetrieve** | Pick up a piece of gauze and carry it to a target point |
| **PegTransfer** | Lift a block off one peg and place it on another peg |

Like NeedlePick, both need the robot to grasp an object and carry it. The next step is to test whether our final
NeedlePick method also works on them. This repository has no results for these two tasks.

## Third-party code

**SurRoL** (`surrol/`), copyright (c) 2021 Med-AIR@CUHK, MIT licence (see `surrol/LICENSE_SurRoL`), from
<https://github.com/med-air/SurRoL> at commit `a903fa6`.

> J. Xu, B. Li, B. Lu, Y.-H. Liu, Q. Dou, and P.-A. Heng, "SurRoL: An Open-source Reinforcement Learning Centered and
> dVRK Compatible Platform for Surgical Robot Learning", IROS 2021. [arXiv:2108.13035](https://arxiv.org/abs/2108.13035)

SurRoL provides the whole environment: the robot models, the task scenes and physics, the observations and the reward,
the 5 mm success check, and the scripted expert.

We changed 4 of its files so that it runs on Python 3.11 and Gymnasium instead of Python 3.7 and gym 0.15. Each change
is marked with a `PORT:` comment:

- `gym/surrol_env.py`, `gym/surrol_goalenv.py` and `gym/__init__.py` use the Gymnasium API. `gym/surrol_env.py` also
  sets NumPy's random seed on `reset(seed=...)`, so episodes can be repeated, and uses PyBullet's CPU renderer when
  the graphics driver (EGL) is not available.
- `robots/arm.py` makes `roboticstoolbox` optional. Only the camera arm (ECM) needs it, and our tasks use the
  instrument arm (PSM).

SurRoL itself includes `utils/pybullet_utils.py` from
[decentralized-multiarm](https://github.com/columbia-robovision/decentralized-multiarm) and robot meshes adapted from
[AMBF](https://github.com/WPI-AIM/ambf).

**Our code.** We wrote everything in `surgrl/`, `scripts/` and the notebooks ourselves. DDPG, TD3, HER, behaviour
cloning, the Q-filter, TD3+BC and residual RL are implemented from their papers, which are cited in the report.

**Python packages** (versions in `requirements.txt`): PyTorch, NumPy, PyBullet, Gymnasium, SciPy, pandas, Matplotlib,
imageio, Pillow and Jupyter.
