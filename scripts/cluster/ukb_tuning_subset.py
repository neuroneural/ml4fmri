"""
Make a UKB tuning subset: sample subjects from the experiment set (never the holdout), save
their data for tune_model.py, and log who they are, so later experiments can leave them out.

    python scripts/cluster/ukb_tuning_subset.py --subjects 2000

Writes to --out (default: assets/tune/ukb_<target>):
    - subjects.csv: a row per sampled subject: exp_row and all_row, its rows in
      ukb_data_exp.npz and ukb_data_all.npz, with its sex, age and age bin;
    - subset.npz: X, their time series (subjects, 490 time points, 53 components) as float32,
      y, the target labels from 0, and exp_rows, in the same order.
The sample keeps the experiment set's proportions of each sex and age bin. Later experiments
leave the subjects out, e.g. with np.setdiff1d(exp_rows_used, subjects["exp_row"]).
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
    parser.add_argument("--subjects", type=int, default=2000, help="subjects to sample")
    parser.add_argument("--target", choices=["sexes", "age_bins"], default="sexes",
                        help="the labels to tune on")
    parser.add_argument("--seed", type=int, default=0, help="seeds the sample")
    parser.add_argument("--ukb", default=UKB, help="folder of ukb_data_exp.npz and ukb_data_all.npz")
    parser.add_argument("--out", help="folder for the subset; default: assets/tune/ukb_<target>")
    args = parser.parse_args()
    out = args.out or os.path.join("assets", "tune", f"ukb_{args.target}")

    # the experiment set's labels, and where its subjects sit in the file of all subjects
    exp = np.load(os.path.join(args.ukb, "ukb_data_exp.npz"))
    sexes, ages, age_bins = exp["sexes"], exp["ages"], exp["age_bins"]
    all_rows = np.load(os.path.join(args.ukb, "ukb_data_all.npz"))["exp_ids"]  # this array only

    # sample subjects in the proportions of each sex and age bin (a stratum per pair)
    rows, _ = train_test_split(np.arange(len(sexes)), train_size=args.subjects,
                               stratify=sexes * 100 + age_bins, random_state=args.seed)
    rows = np.sort(rows)

    # log the subjects first, then save their data
    os.makedirs(out, exist_ok=True)
    pd.DataFrame({
        "exp_row": rows, "all_row": all_rows[rows],
        "sex": sexes[rows], "age": ages[rows], "age_bin": age_bins[rows],
    }).to_csv(os.path.join(out, "subjects.csv"), index=False)
    labels = sexes[rows] if args.target == "sexes" else age_bins[rows] - 1  # bins count from 1
    np.savez(os.path.join(out, "subset.npz"), X=exp["data"][rows].astype(np.float32), y=labels,
             exp_rows=rows)
    print(f"{len(rows)} subjects logged in {out}/subjects.csv, their data in {out}/subset.npz")


if __name__ == "__main__":
    main()
