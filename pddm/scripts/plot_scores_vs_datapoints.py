"""Regenerate the final-position score versus data plot for a saved job."""

import argparse
import os

import numpy as np

from pddm.utils.plotting import plot_scores_vs_datapoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job_path', required=True, help='Saved job directory')
    args = parser.parse_args()

    datapoints = np.load(os.path.join(args.job_path, 'datapoints_per_agg.npy'))
    scores = np.load(os.path.join(args.job_path, 'rollouts_scoresPerIter.npy'))
    output_path = os.path.join(args.job_path, 'scores_vs_datapoints.png')
    count = plot_scores_vs_datapoints(datapoints, scores, output_path)
    print('Saved {} ({} completed iterations)'.format(output_path, count))


if __name__ == '__main__':
    main()
