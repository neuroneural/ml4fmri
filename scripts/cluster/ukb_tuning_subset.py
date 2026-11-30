"""
Split the UKB experiment set (never the holdout) in two parts, and log who is in each, so later
experiments can tell which subjects tuning saw:
    - tuning: a subset sampled in the experiment set's proportions of each sex and age bin;
    - remaining: every other subject, for cross-validating the tuned models.

    python scripts/cluster/ukb_tuning_subset.py --subjects 2000

Writes two files per part to --out (default: assets/tune/ukb_<target>):
    - <part>_subjects.csv: a row per subject: exp_row and all_row, its rows in
      ukb_data_exp.npz and ukb_data_all.npz, with its sex, age and age bin;
    - <part>.npz: X, their time series (subjects, 490 time points, 53 components) as float32,
      y, the target labels from 0, and exp_rows, in the same order.
The same seed draws the same subjects again.
"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

UKB = "/data/users2/ppopov1/datasets/ukb_ica"  # the cluster's copy


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subjects", type=int, default=2000, help="subjects to sample for tuning")
    parser.add_argument("--target", choices=["sexes", "age_bins"], default="sexes",
                        help="the labels to tune on")
    parser.add_argument("--seed", type=int, default=0, help="seeds the sample")
    parser.add_argument("--ukb", default=UKB, help="folder of ukb_data_exp.npz and ukb_data_all.npz")
    parser.add_argument("--out", help="folder for both parts; default: assets/tune/ukb_<target>")
    args = parser.parse_args()
    out = args.out or os.path.join("assets", "tune", f"ukb_{args.target}")

    # the experiment set's labels, and where its subjects sit in the file of all subjects
    exp = np.load(os.path.join(args.ukb, "ukb_data_exp.npz"))
    sexes, ages, age_bins = exp["sexes"], exp["ages"], exp["age_bins"]
    all_rows = np.load(os.path.join(args.ukb, "ukb_data_all.npz"))["exp_ids"]  # this array only
    labels = sexes if args.target == "sexes" else age_bins - 1  # bins count from 1

    # sample the tuning subjects in the proportions of each sex and age bin (a stratum per
    # pair); the remaining ones are left for testing
    tuning_rows, remaining_rows = train_test_split(
        np.arange(len(sexes)), train_size=args.subjects, stratify=sexes * 100 + age_bins,
        random_state=args.seed,
    )
    parts = {"tuning": np.sort(tuning_rows), "remaining": np.sort(remaining_rows)}

    # log each part's subjects, then save their data
    os.makedirs(out, exist_ok=True)
    timeseries = exp["data"].astype(np.float32)  # read once: 7.2 GB as float64
    for part, rows in parts.items():
        pd.DataFrame({
            "exp_row": rows, "all_row": all_rows[rows],
            "sex": sexes[rows], "age": ages[rows], "age_bin": age_bins[rows],
        }).to_csv(os.path.join(out, f"{part}_subjects.csv"), index=False)
        np.savez(os.path.join(out, f"{part}.npz"), X=timeseries[rows], y=labels[rows],
                 exp_rows=rows)
        print(f"{len(rows)} {part} subjects logged in {out}/{part}_subjects.csv, "
              f"their data in {out}/{part}.npz")


if __name__ == "__main__":
    main()
