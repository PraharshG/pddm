# Latest Baoding run: code walkthrough and 20-minute presentation guide

This guide covers the **latest learned-dynamics Baoding run** in this workspace: `output/baoding/`, its saved `params.pkl`, checkpoints `model_aggIter0` through `model_aggIter199`, and its metrics. The last checkpoint and metric files were written on **November 23, 2026 (Phoenix time)**.

## 1. The story in one minute

This run teaches a simulated Shadow Hand to rotate two Baoding balls around moving targets. It uses **model-based reinforcement learning**:

1. Collect real MuJoCo experience with random hand actions.
2. Train three neural networks to predict how the observation changes after an action.
3. At each real hand step, use MPPI to imagine 700 possible seven-step action sequences in those networks.
4. Score the imagined sequences by how close the balls stay to their targets and whether they fall.
5. Execute the first action of the preferred sequence, observe the actual result, and plan again.
6. Add the new real trajectory to the dataset and retrain the dynamics model in the next outer iteration.

```text
random MuJoCo rollouts → dataset → 3 dynamics networks
                                ↓
actual observation → MPPI candidates → imagined trajectories → reward scores
        ↑                                      ↓
        └──── execute first chosen action ← weighted action sequence
                                ↓
                 save new rollouts → next training iteration
```

**Key distinction:** the dynamics network predicts the next **observation change**; MPPI chooses actions; MuJoCo supplies the real trajectory. The network is not a direct observation-to-action policy.

## 2. Run identity and the files that matter

The authoritative settings for this run are the saved `output/baoding/params.pkl`. They match the checked-in [Baoding config](pddm/config/baoding.txt).

| Setting | Saved value | Meaning |
| --- | ---: | --- |
| Environment | `pddm_baoding-v0` | Two-ball Shadow Hand task, currently counterclockwise |
| Seed | `70` | Initial NumPy/TensorFlow seeding |
| Outer iterations | `200` | Checkpoints 0 through 199 |
| MPC rollouts per iteration | `40` | New controller trajectories gathered after model training |
| Intended rollout length | `100` actions | Episode may stop early if a ball falls |
| Initial random rollouts | `100` train, `50` validation | Each requests 30 actions |
| Additional random rollouts | `5` per iteration | Added to random training data after MPC collection |
| Model | `3` networks, `2×500` ReLU hidden layers | Each predicts a 40-value observation delta |
| History length | `K=1` | One observation/action pair per model input |
| Training | `40` epochs, batch `512`, Adam `0.001` | Retrained each outer iteration |
| Warm start | `False` | Network variables are reinitialized each iteration |
| Planner | `mppi` | Learned dynamics, not MuJoCo candidate simulation |
| MPPI | `700` samples, `7`-step horizon | `κ=20`, noise `0.9`, smoothing `β=0.7` |

The runtime path is:

```text
pddm/scripts/train.py:main → run_job
    ├─ config_reader + argument conversion
    ├─ create_env → MBEnvWrapper → GymEnv → BaodingEnv → MuJoCo/Robot
    ├─ random rollout sampler → Rollout records
    ├─ DataProcessor → normalized (observation, action, delta) examples
    ├─ Dyn_Model.train → 3 feedforward networks
    ├─ MPCRollout.perform_rollout → MPPI.get_action
    │    ├─ Dyn_Model.do_forward_sim
    │    └─ calculate_costs → BaodingEnv.get_reward
    └─ Saver → checkpoints, rollouts, statistics, plots
```

Use these files for a code walkthrough:

| File | What to point out |
| --- | --- |
| [`train.py`](pddm/scripts/train.py#L39) | Entire outer loop: bootstrap, train, collect, aggregate, save |
| [`baoding_env.py`](pddm/envs/baoding/baoding_env.py#L34) | Hand and ball observations, reward, moving target, action scaling |
| [`data_processor.py`](pddm/utils/data_processor.py#L117) | Converts trajectories to supervised examples; ball-swap augmentation |
| [`dynamics_model.py`](pddm/regressors/dynamics_model.py#L25) | Ensemble training and imagined rollouts |
| [`feedforward_network.py`](pddm/regressors/feedforward_network.py#L19) | Dense ReLU network architecture |
| [`mpc_rollout.py`](pddm/policies/mpc_rollout.py#L64) | Executes one real action at a time |
| [`mppi.py`](pddm/policies/mppi.py#L80) | Action-sequence sampling and weighted update |
| [`calculate_costs.py`](pddm/utils/calculate_costs.py#L35) | Turns predicted states into candidate costs |
| [`saver.py`](pddm/utils/saver.py#L24) | Checkpoints, arrays, plots, and saved trajectories |

## 3. Baoding environment: what the controller sees and does

[`BaodingEnv`](pddm/envs/baoding/baoding_env.py#L34) loads a Shadow Hand MuJoCo model with two balls. The checked-in task selection is `Task.BAODING_CCW`, so target sites move counterclockwise. The goal trajectory advances along a circle with a 60-step period; the two balls start at different phases. The real environment maintains MuJoCo positions, velocities, and goal state, while the controller receives a compact feature vector. [Goal trajectory](pddm/envs/baoding/baoding_env.py#L376).

| Observation slice | Size | Content |
| --- | ---: | --- |
| Hand joint positions | 24 | Robot configuration |
| Ball 1 position and translational velocity | 6 | 3 + 3 |
| Ball 2 position and translational velocity | 6 | 3 + 3 |
| Two target positions | 4 | Two 2D target locations |
| **Total** | **40** | The model's observation dimension |

The **24-dimensional action** is in the normalized range `[-1, 1]`. `BaodingEnv.step` clips and maps it to hand joint targets; [`Robot.step`](pddm/envs/robot.py#L128) applies velocity and position limits, then advances MuJoCo. Each high-level action uses 40 physics frames. [Observation construction](pddm/envs/baoding/baoding_env.py#L316), [action path](pddm/envs/baoding/baoding_env.py#L233).

The planning reward is approximately:

```text
r = −5·distance(ball1_xy, target1_xy)
    −5·distance(ball2_xy, target2_xy)
    −500·1[ball falls]
    −10·1[wrist too high]
```

The environment terminates if either ball falls below its height threshold. Its separately logged **score** is the negative sum of the two ball-to-target distances. Thus a score closer to **zero** is better. Reward totals and scores answer different questions: reward includes fall and wrist penalties and accumulates over the whole rollout; score measures target tracking near the end. [Reward](pddm/envs/baoding/baoding_env.py#L126), [score](pddm/envs/baoding/baoding_env.py#L208).

A useful diagram for the talk:

```text
24 joint positions + 2×(3 ball position + 3 velocity) + 2×(2D target) = 40-D observation
                                    ↓
                        model predicts 40-D change
24-D normalized action ─────────────┘
                                    ↓
                    MuJoCo executes the chosen real action
```

## 4. How the 200-iteration training loop works

### 4.1 Bootstrap with random experience

[`train.py`](pddm/scripts/train.py#L108) creates 100 random training rollouts and 50 validation rollouts at the beginning. A random action policy samples small action increments for this position-controlled hand; here its configured increment magnitude is 0.05–0.15 and it updates the sampled direction every two steps. The sampler named “threaded” actually uses an **eight-process pool**. [Random policy](pddm/policies/policy_random.py#L30), [sampler](pddm/samplers/collect_samples_threaded.py#L33).

### 4.2 Convert rollouts to examples

For an observation `o_t` and action `a_t`, the target is the next change:

```text
input  x_t = concat(o_t, a_t)             shape: 40 + 24 = 64
label  y_t = o_(t+1) − o_t                 shape: 40
model  fθ(x_t) ≈ y_t
predict o_(t+1) = o_t + fθ(x_t)
```

The code supports a past history of `K` pairs, but this saved run uses `K=1`. The converter iterates through stored rollouts, forms observation/action windows, and labels each example with the next observation delta. Because the balls are interchangeable for **model fitting**, it creates a second example with ball 1/2 fields and target 1/2 fields swapped; actions are copied. [Conversion and augmentation](pddm/utils/data_processor.py#L117).

The processor recomputes separate mean and standard deviation vectors for observations, actions, and deltas from the current training datasets. It standardizes the inputs and labels and adds a small amount of training noise to observations and deltas. The saved mean/std must accompany a checkpoint because forward simulation uses them to turn predictions back into observation units. [Normalization](pddm/utils/data_processor.py#L45), [noise](pddm/utils/helper_funcs.py#L96).

### 4.3 Train three dynamics networks

[`Dyn_Model`](pddm/regressors/dynamics_model.py#L25) creates three separate TensorFlow 1.x networks. Each has two 500-unit fully connected ReLU layers and a linear 40-value output. Each network minimizes mean squared error of the **normalized delta** with Adam. The three models have separate weights, but they receive the **same minibatches**; there is no per-model bootstrap resampling. [Forward pass](pddm/regressors/dynamics_model.py#L80), [network definition](pddm/regressors/feedforward_network.py#L19).

The saved run has `warmstart_training=False`. At the start of **every** outer iteration, [`train.py`](pddm/scripts/train.py#L277) reinitializes the TensorFlow variables and then trains for 40 epochs on the current accumulated dataset. “More data over time” is the learning mechanism; network weights are not carried forward between iterations. Iteration 0 trains on initial random data. Iteration 1 is the first to train on iteration 0's MPC rollouts.

### 4.4 Collect new real MPC trajectories

After training, the loop collects up to 40 Baoding trajectories with [`MPCRollout.perform_rollout`](pddm/policies/mpc_rollout.py#L64). At every real control step, MPPI proposes actions using the current trained model; only the selected first action is sent to the actual MuJoCo environment. The next observation updates the controller's state. A rollout may stop before 100 actions if a ball falls.

The model remains fixed throughout those trajectories. After them, the loop collects five new random rollouts, appends them to the random training dataset, splits accepted MPC rollouts approximately 90/10 into training/validation, and saves the iteration. The next outer iteration then retrains on the expanded data. [Aggregation](pddm/scripts/train.py#L380).

**Checkpoint interpretation:** `model_aggIter0.ckpt` is the model trained on random data *before* collecting iteration 0's MPC rollouts. `model_aggIter199.ckpt` is the model trained at the start of iteration 199; the final set of 40 MPC rollouts is saved alongside it for analysis.

## 5. One MPPI decision, step by step

For this run, [`MPPI.get_action`](pddm/policies/mppi.py#L80) does the following at every real action:

1. Shift the planned mean action sequence forward by one step. This reuses the previous solution as the starting point for a new plan.
2. Sample 700 seven-action sequences by adding Gaussian noise to the mean. Smooth neighboring actions with `β=0.7` and clip them to `[-1,1]`.
3. Pass the 700 candidates through all three learned dynamics models. At each imagined time step, add a predicted observation delta to the previous imagined observation. The result has shape `[3 models, 8 observation times, 700 candidates, 40 features]`.
4. [`calculate_costs`](pddm/utils/calculate_costs.py#L35) evaluates Baoding's reward on each predicted next observation. It sums negative reward over seven steps and adds 500 cost at the fall step and each remaining imagined step after a predicted termination, then averages cost over the three models.
5. MPPI converts candidate scores to weights, `w_i = exp(κ·(score_i − best_score))` with `κ=20`, and takes a weighted mean of their seven-action sequences.
6. Execute **only the first action** of that weighted mean in MuJoCo. Observe the real result, then repeat all six steps.

```text
700 candidate sequences × 7 imagined steps × 3 learned models
       ↓ predict 700 possible futures
       ↓ score target tracking and falls
       ↓ weight complete action sequences
execute 1 real hand action → observe → replan
```

The ensemble spread can optionally encourage exploration, but [the training call](pddm/scripts/train.py#L346) sets `take_exploratory_actions=False`. This run selects by **mean predicted cost**. It also sets `use_ground_truth_dynamics=False`, so candidate planning uses the learned networks; MuJoCo is used for the executed trajectory. MPPI's network calculations are batched by imagined step, so the simple product above is a scale intuition, not a count of separate TensorFlow calls.

## 6. What this particular run achieved

The workspace contains all 200 per-iteration metric rows and `model_aggIter199.ckpt`. The values below were read from the saved `.npy` arrays and rollout pickles, not estimated from the figures.

| Saved measure | Iteration 0 | Iteration 99 | Iteration 199 |
| --- | ---: | ---: | ---: |
| Mean rollout reward ± standard deviation | −514.80 ± 2.82 | −441.88 ± 181.43 | **−96.93 ± 193.14** |
| Mean final score ± standard deviation | −0.09483 ± 0.02082 | −0.08606 ± 0.03009 | **−0.03052 ± 0.02621** |
| Rollouts reaching all 100 actions | 0 of 40 | 6 of 40 | **33 of 40** |
| Mean actions executed per rollout | 15.13 | 59.73 | **90.85** |
| Logged training-data count | 3,000 | 209,377 | **492,889** |

**How to explain the plot:** score moves toward zero over the run, which means smaller ball-to-target distance. The controller also increasingly keeps the balls in play for the full 100 actions. The high final reward standard deviation and seven shorter final rollouts show meaningful remaining variability. Performance does not improve monotonically at every iteration.

The “training-data count” is computed from the number of stored observations in training rollouts at the **start** of each iteration. It is not the exact count of network examples after windowing and ball-swap duplication. [Count helper](pddm/utils/helper_funcs.py#L79), [logging site](pddm/scripts/train.py#L423).

![Mean Baoding score by training iteration, with one-standard-deviation shading](output/baoding/scores_perIter.png)

![Mean Baoding reward by training iteration, with one-standard-deviation shading](output/baoding/rewards_perIter.png)

The score is the cleaner headline because its direction is intuitive: **closer to 0 is better**. Follow it with the full-length rollout count to show the physical interpretation. Mention the reward spread so the audience understands that this run still fails on some starts.

### Post-training evaluation of checkpoint 199

The provided evaluation log and `output/baoding/saved_rollouts/rollouts_eval.pickle` record a separate run of **40 new MPC rollouts**, each capped at **40 actions**, using `model_aggIter199.ckpt`. The command ran on the CPU with the evaluation script's default seed of 0:

```bash
python pddm/scripts/eval_iteration.py --job_path output/baoding --iter_num 199 --num_eval_rollouts 40 --eval_run_length 40
```

| Evaluation measure | Result |
| --- | ---: |
| Rollouts reaching all 40 actions | **38 of 40 (95%)** |
| Rollouts ending early | **2**, after 36 and 5 actions |
| Mean total reward ± standard deviation | **−29.30 ± 111.23** |
| Median total reward | **−3.66** |
| Mean final score ± standard deviation | **−0.02515 ± 0.01847** |
| Mean reward for the 38 full-length rollouts | **−3.78** |

The two early rollouts received rewards of **−516.21** and **−512.08**; they explain why the overall mean reward is far below the median and why its standard deviation is large. Baoding terminates when a ball falls, so these are the failure cases to discuss. The score is averaged from each rollout's last five step scores and then summarized across all 40 rollouts. The evaluation uses a **40-action cap**, whereas the saved training trajectories use **100 actions**; their total rewards measure different episode lengths and should be presented in separate tables. [Evaluation script](pddm/scripts/eval_iteration.py#L112), [Baoding termination](pddm/envs/baoding/baoding_env.py#L179).

## 7. Outputs and a safe presentation demo

[`Saver`](pddm/utils/saver.py#L24) writes:

| Output | Purpose |
| --- | --- |
| `output/baoding/params.pkl` | Saved arguments that identify this run |
| `models/model_aggIter199.ckpt*` | Final numbered TensorFlow checkpoint |
| `models/finalModel.ckpt*` | Moving copy of the latest model |
| `training_data/normalization_data_199.pickle` | Mean/std paired with checkpoint 199 |
| `saved_rollouts/rollouts_info_199.pickle` | The 40 real MPC rollouts at iteration 199 |
| `rollouts_scoresPerIter.npy`, `rollouts_rewardsPerIter.npy` | Per-iteration mean and standard deviation |
| `scores_perIter.png`, `rewards_perIter.png` | Presentation-ready plots |
| `datapoints_per_agg.npy` | Logged data count at each training iteration |
| `saved_rollouts/rollouts_eval.pickle` | The separate 40-rollout, 40-action checkpoint-199 evaluation |

To replay **already saved** iteration 199 rollouts, from the repository root:

```bash
conda activate pddm-env
python pddm/scripts/visualize_iteration.py --job_path output/baoding --iter_num 199
```

If your terminal is inside the inner `pddm/` package directory, run `python scripts/visualize_iteration.py --job_path ../output/baoding --iter_num 199`. The path is relative to your terminal's current directory. To replay the separate 40-rollout evaluation instead, replace `--iter_num 199` with `--eval`.

This replay needs a working MuJoCo/OpenGL desktop. Use the plot images if graphics are uncertain. The evaluation above was produced by [`eval_iteration.py`](pddm/scripts/eval_iteration.py#L34), which loads checkpoint 199 and its matching normalization data:

```bash
python pddm/scripts/eval_iteration.py --job_path output/baoding --iter_num 199 --num_eval_rollouts 40 --eval_run_length 40
```

Running it again performs new simulation and replaces `saved_rollouts/rollouts_eval.pickle` with the new evaluation trajectories. The repository's [`BAODING_RUN.md`](BAODING_RUN.md) records setup and graphical troubleshooting. The environment pins Python 3.5, TensorFlow 1.12, Gym 0.10.11, and `mujoco-py` 1.50.1; the full 200-iteration training command is therefore unsuitable as a live demo. [Dependency file](environment.yml).

## 8. Code-specific limits and questions

- **The ensemble shares training batches.** It has three independently initialized networks, but no explicit bootstrap dataset for each. [Code](pddm/regressors/dynamics_model.py#L165).
- **Models restart each iteration.** The saved setting `warmstart_training=False` causes reinitialization before each model-training phase. [Code](pddm/scripts/train.py#L277).
- **The seed does not guarantee an identical rerun.** MPPI and the model training function call `np.random.seed()` without an argument, which re-seeds from external entropy after the run's initial seed is set. [MPPI](pddm/policies/mppi.py#L96), [training](pddm/regressors/dynamics_model.py#L126).
- **The run uses `K=1`.** Describe one-step observation/action input when presenting this run; multi-step history is only a general capability in the code. [Config](pddm/config/baoding.txt).
- **Reward and score differ.** Reward includes penalties and accumulated episode length. The reported score is the mean of the last five step scores within each rollout, then summarized over rollouts. [Rollout code](pddm/policies/mpc_rollout.py#L266).
- **The `mpe_1step` diagnostic is not a pure next-state MSE.** The single-model helper returns both its starting observation and its predicted next observation, and the rollout code averages error over both against the true next observation. Do not use that field as the main accuracy claim. [Prediction helper](pddm/regressors/dynamics_model.py#L396), [metric code](pddm/policies/mpc_rollout.py#L201).
- **This is a saved local run.** It shows improvement under this configuration and seed. One run does not establish how reliably the method performs across seeds or tasks.

### Three likely audience questions

1. **Why predict changes rather than the next observation directly?** The model learns `o_(t+1)−o_t` and adds it to `o_t` during imagined rollouts. This is the representation implemented here.
2. **Why replan after every action?** The real ball motion can differ from the predicted motion. Replanning uses the newest actual observation instead of trusting the remaining imagined actions.
3. **Why three networks?** Their mean predicted cost is the candidate score. Their disagreement is available for an optional exploration bonus, though this run does not enable it.

## 9. A 20-minute presentation plan

| Time | Slide / screen | Speaking notes |
| --- | --- | --- |
| **0:00–2:00** | Title + [Baoding GIF](pddm/gifs/baoding_gif.gif) | State the task: keep two balls moving around targets without dropping them. Introduce model-based RL in one sentence. |
| **2:00–4:00** | Section 1 loop diagram | Explain real MuJoCo data, learned dynamics, MPPI planning, and repeated data collection. |
| **4:00–6:00** | Section 2 config table | Identify this exact run: 200 iterations, 40 rollouts per iteration, three 2×500 networks, MPPI 700×7. |
| **6:00–9:00** | Section 3 observation and reward | Explain the 40-value observation, 24-value action, moving targets, fall condition, and why score closer to zero is better. |
| **9:00–12:00** | Section 4 training example and network | Walk through `(o_t, a_t) → Δo_t`, 64→40 dimensions, normalization, ball-swap augmentation, and retraining each iteration. |
| **12:00–16:00** | Section 5 MPPI diagram | Narrate one decision: sample 700, predict seven steps with three networks, score, weighted mean, execute one action, replan. |
| **16:00–18:30** | Section 6 plot and evaluation table | Report training progress, then the separate 40-action evaluation: 38/40 full-length, two drop failures, and the reward spread. |
| **18:30–20:00** | Section 8 limits and conclusion | Name the old stack and single-seed scope. Close with the learning/planning feedback loop. |

**Closing line:** “In this Baoding run, better real trajectories improve the dynamics model; the improved model lets MPPI choose better trajectories, one action at a time.”
