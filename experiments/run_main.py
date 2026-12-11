"""Experiment E1: all 15 subjects x 5 seeds x 5 days, all policies.

Writes results/main_daily.csv, results/classifier_loso.csv,
results/eu_lambda_tuning.csv, results/eu_lambda.csv (per subject: the budget-tuned
lambda used by EU-lambda and EU-adapt, and the net-tuned lambda used by EU-net) and
results/example_trace.csv.
"""

import argparse
import multiprocessing as mp
import os
import sys
import time

import pandas as pd

from calm.classifier import fit_loso, loso_table
from calm.runner import main_job, run_main_subject

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=os.path.join(ROOT, "data/processed/wesad_wrist_features.csv"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--procs", type=int, default=4)
    args = ap.parse_args(argv)
    t0 = time.time()
    os.makedirs(args.results, exist_ok=True)

    df = pd.read_csv(args.features)
    folds = fit_loso(df)
    loso = loso_table(folds, df)
    loso.to_csv(os.path.join(args.results, "classifier_loso.csv"), index=False)
    print(f"LOSO classifier: acc {loso.accuracy.mean():.3f}, macro-F1 {loso.macro_f1.mean():.3f}, "
          f"ECE {loso.ece.mean():.3f} ({time.time() - t0:.0f}s)", flush=True)

    jobs = [main_job(df, f, i) for i, f in enumerate(folds)]
    daily, trace, tune, lams = [], [], [], []
    with mp.Pool(args.procs) as pool:
        for rows, tr, tu, lam in pool.imap_unordered(run_main_subject, jobs):
            daily.extend(rows)
            trace.extend(tr)
            tune.extend(tu)
            lams.append(lam)
            print(f"  subject {lam['subject']} done (lambda={lam['lambda']:.3f}, "
                  f"lambda_net={lam['lambda_net']:.3f})", flush=True)

    pd.DataFrame(daily).sort_values(["policy", "subject", "seed", "day"]).to_csv(
        os.path.join(args.results, "main_daily.csv"), index=False, float_format="%.6g")
    pd.DataFrame(tune).to_csv(os.path.join(args.results, "eu_lambda_tuning.csv"), index=False)
    pd.DataFrame([{"subject": l["subject"], "lambda": l["lambda"], "lambda_net": l["lambda_net"]}
                  for l in sorted(lams, key=lambda x: x["subject"])]).to_csv(
        os.path.join(args.results, "eu_lambda.csv"), index=False, float_format="%.6g")
    pd.DataFrame(trace).to_csv(os.path.join(args.results, "example_trace.csv"), index=False,
                               float_format="%.6g")
    print(f"wrote main_daily.csv ({len(daily)} rows) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
