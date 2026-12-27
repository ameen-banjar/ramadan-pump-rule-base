#!/usr/bin/env python3
"""Analyze a sensitivity re-run with the metrics and tests of the primary analysis.

Reads the raw trajectories written by run_sensitivity.py and reports, for the
GM versus G0 contrast, the paired mean difference, the unadjusted 95 percent
percentile bootstrap interval, and the sign-flip permutation P value, using the
same functions and the same number of resamples as analyze.py.

Run (from the repository root):
    python3 code/analyze_sensitivity.py --raw results/raw_decoupled \
        --out results/derived_decoupled

The raw trajectories are not deposited (they are tens of gigabytes), so the
contrasts can also be re-derived from the deposited per-patient metrics:
    python3 code/analyze_sensitivity.py \
        --metrics results/derived_decoupled/patient_arm_metrics.csv \
        --out results/derived_decoupled --restrict-to-primary-28
    python3 code/analyze_sensitivity.py --raw results/raw_overbasal \
        --out results/derived_overbasal --restrict-to-primary-28

By default every patient who completes both arms is analyzed.  With
--restrict-to-primary-28 the analysis is limited to the 28 patients of the
primary complete-case set, which is the comparison reported in the paper.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze import RNG_SEED, boot_ci, patient_metrics, signflip_p

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE = {"child#008"}                       # terminal in every arm
PRIMARY_EXCLUDE = EXCLUDE | {"adolescent#007"}   # also terminal under GM
OUTCOMES = ["TBR70_fast", "TIR", "BreakDays", "TBR70", "TAR250"]
ANALYSIS_SEED = 20260218          # the seed used for the reported sensitivity runs


def collect(raw: Path, exclude: set[str]) -> pd.DataFrame:
    rows = []
    for f in sorted(raw.glob("*/*/Ramadan_*/*_AllDays.csv.gz")):
        d = pd.read_csv(f, parse_dates=["Time"])
        pid = d["Patient"].iat[0]
        if pid in exclude:
            continue
        m = patient_metrics(d)
        m.update(Patient=pid, Role=d["Role"].iat[0],
                 Arm=d["Period"].iat[0].replace("Ramadan_", ""),
                 Days=d["Time"].dt.date.nunique(), Samples=len(d),
                 Terminal=len(d) < 14400)
        rows.append(m)
    if not rows:
        raise SystemExit(f"no trajectories found under {raw}")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--raw", type=Path,
                     help="directory of raw trajectories from run_sensitivity.py")
    src.add_argument("--metrics", type=Path,
                     help="a patient_arm_metrics.csv from an earlier run; use "
                          "this to re-derive the contrasts from the deposited "
                          "derived data, without the raw trajectories")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--restrict-to-primary-28", action="store_true",
                    help="use the 28 complete cases of the primary analysis")
    ap.add_argument("--seed", type=int, default=ANALYSIS_SEED)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # Read the whole cohort first, so that a run which stops at a physiological
    # limit is still reported even when the contrasts are restricted below.
    if args.raw:
        full = collect(args.raw, EXCLUDE)
    else:
        full = pd.read_csv(args.metrics)
        full = full[~full.Patient.isin(EXCLUDE)]
    terminal = full[full.Terminal][["Patient", "Arm", "Days"]].to_dict("records")
    pa = full[~full.Patient.isin(PRIMARY_EXCLUDE)] if args.restrict_to_primary_28 else full
    if args.raw:
        full.to_csv(args.out / "patient_arm_metrics.csv", index=False)

    complete = {p for p, g in pa.groupby("Patient")
                if (~g.Terminal).all() and len(g) == 2}
    cc = pa[pa.Patient.isin(complete)]
    summary = {
        "source": str(args.raw or args.metrics), "n": len(complete), "seed": args.seed,
        "restricted_to_primary_28": bool(args.restrict_to_primary_28),
        "terminal_runs": terminal,
        "means": cc.groupby("Arm")[OUTCOMES + ["Rescues"]].mean().round(3).to_dict(),
    }

    g0 = cc[cc.Arm == "G0"].set_index("Patient")
    gm = cc[cc.Arm == "GM"].set_index("Patient")
    g0, gm = g0.align(gm, join="inner", axis=0)
    rng = np.random.default_rng(args.seed)
    for col in OUTCOMES:
        d = (gm[col] - g0[col]).to_numpy(float)
        lo, hi = boot_ci(d, rng)
        summary[f"GM-G0_{col}"] = {
            "difference": round(float(np.nanmean(d)), 4),
            "ci_low": round(lo, 4), "ci_high": round(hi, 4),
            "permutation_p": round(signflip_p(d, rng), 4),
        }

    print(json.dumps(summary, indent=2, default=str))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
