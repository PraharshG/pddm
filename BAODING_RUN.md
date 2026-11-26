# Baoding balls: CPU and GPU runs

The learned dynamics model uses two 500-unit hidden layers and MPPI beta 0.7, as specified for Baoding balls in [Deep Dynamics Models for Learning Dexterous Manipulation](https://proceedings.mlr.press/v100/nagabandi20a/nagabandi20a.pdf). This is a fresh run; a checkpoint from a 2×250 model cannot be loaded into the 2×500 model.

## CPU run

Run these commands from a terminal with Conda available:

```bash
cd /home/praharsh/Documents/RL_in_robotivs/pddm
conda activate pddm-env
```

### Train

```bash
python pddm/scripts/train.py --config pddm/config/baoding.txt --output_dir output
```

The 200-iteration run writes to `output/baoding/`. Iterations are numbered 0 through 199. This is a CPU-only command and may take a long time.

### Test the trained model

After training completes, evaluate checkpoint 199 with three 100-step rollouts:

```bash
python pddm/scripts/eval_iteration.py --job_path output/baoding --iter_num 199 --num_eval_rollouts 3 --eval_run_length 100
```

The command prints reward and score statistics and saves the evaluation trajectories to `output/baoding/saved_rollouts/rollouts_eval.pickle`. To watch those trajectories in a graphical session:

```bash
python pddm/scripts/visualize_iteration.py --job_path output/baoding --eval
```

### Get the outputs

List the saved files and print the final iteration's reward and score mean and standard deviation:

```bash
find output/baoding -maxdepth 2 -type f | sort
python -c "import numpy as np; p='output/baoding/'; print('reward mean/std:', np.load(p+'rollouts_rewardsPerIter.npy')[-1]); print('score mean/std:', np.load(p+'rollouts_scoresPerIter.npy')[-1])"
```

The main outputs are `output/baoding/models/model_aggIter199.ckpt*` (checkpoint), `output/baoding/rewards_perIter.png` and `scores_perIter.png` (training plots), and `output/baoding/rollouts_rewardsPerIter.npy` and `rollouts_scoresPerIter.npy` (per-iteration mean and standard deviation). If the run stops early, use the last completed iteration number in the evaluation command.

### Plot and visualize the saved run

Run these from the repository root (`/home/praharsh/Documents/RL_in_robotivs/pddm`):

```bash
python pddm/scripts/plot_rewards_vs_datapoints.py --job_path output/baoding
python pddm/scripts/plot_scores_vs_datapoints.py --job_path output/baoding
env -u WAYLAND_DISPLAY -u GTK_PATH -u GSETTINGS_SCHEMA_DIR -u XDG_DATA_DIRS \
  XDG_SESSION_TYPE=x11 GDK_BACKEND=x11 \
  LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libGLEW.so:/usr/lib/x86_64-linux-gnu/libGL.so.1 \
  python pddm/scripts/visualize_iteration.py --job_path output/baoding --iter_num 199
```

If your shell is already in the inner `pddm/` package directory, use `python scripts/visualize_iteration.py --job_path ../output/baoding --iter_num 199` instead. `--job_path` is resolved relative to the shell's current directory.

## GPU setup and full run

Use a Linux machine with an NVIDIA GPU and driver. This repository's `environment_gpu.yml` pins TensorFlow GPU 1.12.0, which requires CUDA 9 and cuDNN 7 according to the [TensorFlow build compatibility table](https://www.tensorflow.org/install/source#gpu). Install those CUDA libraries and MuJoCo 1.50 first; MuJoCo should be at `~/.mujoco/mjpro150` as described in the repository README. The Conda environment file does not install CUDA or cuDNN.

Create the GPU environment and confirm that TensorFlow can see the GPU:

```bash
cd /home/praharsh/Documents/RL_in_robotivs/pddm
nvidia-smi
ls -d "$HOME/.mujoco/mjpro150/bin"
conda env create -f environment_gpu.yml
conda activate pddm-gpu-env
export LD_LIBRARY_PATH="$HOME/.mujoco/mjpro150/bin:/usr/local/cuda-9.0/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m pip install -e .
python -c "import tensorflow as tf; assert tf.test.is_gpu_available(cuda_only=True), 'TensorFlow cannot see a CUDA GPU'; print('TensorFlow', tf.__version__)"
```

If CUDA 9 or cuDNN 7 is installed elsewhere, add its library directory to `LD_LIBRARY_PATH` before the GPU check. Run the complete 200-iteration experiment in a separate output directory so it does not overwrite the CPU run:

```bash
python pddm/scripts/train.py --config pddm/config/baoding.txt --output_dir output_gpu --use_gpu
```

After training finishes, evaluate checkpoint 199 and inspect the results:

```bash
python pddm/scripts/eval_iteration.py --job_path output_gpu/baoding --iter_num 199 --num_eval_rollouts 3 --eval_run_length 100 --use_gpu
python pddm/scripts/visualize_iteration.py --job_path output_gpu/baoding --eval
find output_gpu/baoding -maxdepth 2 -type f | sort
python -c "import numpy as np; p='output_gpu/baoding/'; print('reward mean/std:', np.load(p+'rollouts_rewardsPerIter.npy')[-1]); print('score mean/std:', np.load(p+'rollouts_scoresPerIter.npy')[-1])"
```

The GPU results have the same file names as the CPU results under `output_gpu/baoding/`. `--use_gpu` applies to TensorFlow model computation; MuJoCo simulation still runs on the CPU. Visualization needs a graphical session; if it fails with a GLEW or OpenGL error, use the `MJPL` preload setup in the repository README with library paths for that machine.
