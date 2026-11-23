"""Plots for saved training results."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def _plot_metric_vs_datapoints(datapoints, metric_stats, output_path, ylabel):
    """Plot a rollout metric against each iteration's saved data count.

    Metrics are saved after rollouts, while data counts are saved before them.
    During an active run, the data count array can therefore be one entry ahead.
    """
    datapoints = np.asarray(datapoints).reshape(-1)
    metric_stats = np.asarray(metric_stats)
    if metric_stats.ndim != 2 or metric_stats.shape[1] != 2:
        raise ValueError('metric_stats must contain mean and std columns')

    count = min(len(datapoints), len(metric_stats))
    if count == 0:
        raise ValueError('No completed iterations to plot')

    x = datapoints[:count]
    mean = metric_stats[:count, 0]
    std = metric_stats[:count, 1]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x, mean, color='tab:blue', linewidth=2, marker='o', markersize=3)
    ax.fill_between(x, mean - std, mean + std, color='tab:blue', alpha=0.18)
    ax.set_xlabel('Training data points')
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return count


def plot_rewards_vs_datapoints(datapoints, reward_stats, output_path):
    """Plot mean summed environment reward per rollout."""
    return _plot_metric_vs_datapoints(
        datapoints, reward_stats, output_path, 'Mean task reward per rollout')


def plot_scores_vs_datapoints(datapoints, score_stats, output_path):
    """Plot mean final-position score from each rollout."""
    return _plot_metric_vs_datapoints(
        datapoints, score_stats, output_path, 'Mean final-position score')
