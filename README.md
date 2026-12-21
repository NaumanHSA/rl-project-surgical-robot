# Teaching a Surgical Robot with Reinforcement Learning

We train RL agents on two sparse-reward tasks from [SurRoL](https://github.com/med-air/SurRoL), a PyBullet simulator of the da Vinci Research Kit. In **NeedleReach** the tool tip has to reach a target. In **NeedlePick** the robot has to grasp a needle and carry it to a target. Our RL code is in `surgrl/` and uses PyTorch. The method and analysis are in the report.

![NeedleReach and NeedlePick](figures/tasks.png)

## Results

Each trained agent is tested on 100 held-out episodes without exploration noise. An episode is a success if the goal is within 5 mm of the target at the last step. The numbers are means over 3 training seeds, from `results/<Task>/final_eval.csv`.

| Task | Method | Success | Per seed |
|---|---|---|---|
| NeedleReach | DDPG / TD3 without HER | 0% | 0, 0, 0 |
| NeedleReach | DDPG + HER | 100% | 100, 100, 100 |
| NeedleReach | TD3 + HER | 100% | 100, 100, 100 |
| NeedlePick | TD3 + HER (pure RL) | 0% | 0, 0, 0 |
| NeedlePick | Behaviour cloning, 100 demos | 58% | 50, 66, 59 |
| NeedlePick | **Final method:** BC warm-up + residual TD3 + HER | **95%** | 95, 95, 96 |
| both | Random policy / scripted expert | 0–1% / 100% | N/A |

The other NeedlePick methods we tried (a clock input, learning-rate decay, and a Q-filter) are in the same CSV and in the report.

## Setup

Python 3.11, CPU only.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run everything below from the repository root with the venv active.

## Reproducing the results

The trained models are committed in `results/`, so you can either re-test them or retrain from scratch.

**Re-test the saved models.** This needs no training and overwrites `final_eval.csv`.

```bash
python -m surgrl.evaluate final --env NeedleReach-v0
python -m surgrl.experiments.evaluate final --env NeedlePick-v0   # also loads the clock variants
python scripts/make_figures.py                                    # task renders + plots from results/
```

The re-test is not bit-for-bit identical to the committed CSV, even with the same models and episode seeds. When we re-ran NeedleReach, every success rate matched, but the final distances in some failed episodes changed. NeedlePick involves grasping contacts, so its per-seed success rates may move slightly.

**Retrain from scratch.** Each script trains every method on seeds 0, 1, and 2, then tests them. Runs that already have a `model_final.pt` are skipped, so delete a run's folder to retrain it. `--workers N` trains N runs in parallel, one core each. `--dry-run` prints the commands without running them.

```bash
python scripts/reproduce_needle_reach.py --workers 4                    # DDPG and TD3, with and without HER
python scripts/reproduce_needle_pick.py --workers 4 --no-experiments    # final method + baselines
python scripts/reproduce_needle_pick.py --workers 4                     # + the other methods we tried
python scripts/make_figures.py
```

On one core, one seed takes about 7 minutes for TD3 + HER on NeedleReach, 33 minutes for DDPG, 3 minutes for behaviour cloning, and 17 minutes for the final NeedlePick method (not counting its BC warm-up). These times are from `wall_time` in each `progress.csv`. Console output goes to `logs/`.

**Train one agent with the final method:**

```bash
python -m surgrl.train --env NeedlePick-v0 --algo td3 --her --demos 100 --pretrain 10000 \
    --residual 0.2 --residual-start 0.01 --noise 0.1 --random-eps 0 --steps 30000 \
    --eval-every 2500 --eval-episodes 40 --seed 0 --out runs/final_seed0
```

Without `--out`, the run goes to `results/<Task>/<tag>/seed<k>/` and replaces the committed run.

**Robustness test and video** of a trained agent:

```bash
python -m surgrl.evaluate robust --env NeedlePick-v0 --tags TD3+HER+Demo100+WarmUp+Residual0.2+Ramp
python -m surgrl.evaluate video  --env NeedlePick-v0 --tag  TD3+HER+Demo100+WarmUp+Residual0.2+Ramp
```

The robustness test writes `results/<Task>/robustness.csv`. The video command writes `videos/<Task>_before_after.mp4` and saves sampled frames to `figures/frames/`.

## Notebooks

`needle_reach.ipynb` and `needle_pick.ipynb` go through each task step by step, from the first failed attempt to the final method. Start Jupyter from the repository root with the venv active, so the notebooks use the venv's packages and can import `surgrl/`:

```bash
source .venv/bin/activate
jupyter notebook
```

In VS Code, select `.venv/bin/python` as the kernel instead. To run a notebook top to bottom without opening it:

```bash
jupyter nbconvert --to notebook --execute --inplace needle_pick.ipynb
```

The notebooks train their own shorter runs into `notebook_runs/`, which is git-ignored. `needle_pick.ipynb` also loads the committed runs from `results/`, and it includes a full 30,000-step run of the final method, so running it top to bottom takes a while.

## Repository layout

```
surgrl/               our RL code: agent (DDPG/TD3/residual), networks, HER replay, training, evaluation
  experiments/        methods that did not make the final version (clock, LR decay, Q-filter)
surrol/               SurRoL simulator, ported to Python 3.11 + Gymnasium (MIT licence)
scripts/              reproduce_*.py (train + test) and make_figures.py
results/              trained models, learning curves (progress.csv), and test results (final_eval.csv)
needle_reach.ipynb    NeedleReach walkthrough
needle_pick.ipynb     NeedlePick walkthrough
figures/              plots made by scripts/make_figures.py
assets/               report figures and the agent demo video (agent_demo.mp4)
```

## Third-party code

**SurRoL** (`surrol/`), copyright (c) 2021 Med-AIR@CUHK, MIT licence (`surrol/LICENSE_SurRoL`), from <https://github.com/med-air/SurRoL> at commit `a903fa6`.

> J. Xu, B. Li, B. Lu, Y.-H. Liu, Q. Dou, and P.-A. Heng, "SurRoL: An Open-source Reinforcement Learning Centered and dVRK Compatible Platform for Surgical Robot Learning", IROS 2021. [arXiv:2108.13035](https://arxiv.org/abs/2108.13035)

SurRoL provides the whole environment: the dVRK robot models, the task scenes and physics, the observations and sparse reward, the 5 mm success check, and a scripted expert. We use the expert to record the 100 demonstrations and as the upper baseline. `surgrl/envs.py` imports `surrol.gym` to register the tasks and creates them with `gymnasium.make`. Beyond that, our code only calls `compute_reward` (for HER relabelling), `distance_threshold`, and the expert's `get_oracle_action`.

We changed 4 files so that SurRoL runs on Python 3.11 and Gymnasium instead of Python 3.7 and gym 0.15. Each change is marked with a `PORT:` comment. `gym/surrol_env.py`, `gym/surrol_goalenv.py`, and `gym/__init__.py` move to the Gymnasium API. `gym/surrol_env.py` also seeds NumPy's random generator on `reset(seed=...)` so episodes are reproducible, and falls back to PyBullet's CPU renderer when EGL isn't available. `robots/arm.py` makes `roboticstoolbox` optional. Only the camera-arm (ECM) tasks need it, and ours use the instrument arm (PSM), so we don't install it. All other files are the same as upstream.

SurRoL itself includes `utils/pybullet_utils.py` from [decentralized-multiarm](https://github.com/columbia-robovision/decentralized-multiarm) and dVRK meshes adapted from [AMBF](https://github.com/WPI-AIM/ambf).

**Our code.** We wrote everything in `surgrl/`, `scripts/`, and the notebooks ourselves, implementing DDPG, TD3, HER, behaviour cloning, the Q-filter, TD3+BC, and residual RL from their papers. The papers are cited in the report and in the docstrings of the modules that implement them.

**Python packages** (pinned in `requirements.txt`): PyTorch, NumPy, PyBullet, Gymnasium, SciPy, pandas, Matplotlib, imageio, Pillow, and Jupyter.
