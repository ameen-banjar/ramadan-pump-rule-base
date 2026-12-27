#!/usr/bin/env python3
"""Sensitivity re-runs of the GM versus G0 comparison.

Two independent options, each off by default, so that with no option this
script reproduces the primary G0 and GM arms exactly:

  --decouple            apply the hypoglycemia suspension to basal delivery
                        alone, so a scheduled meal bolus is still delivered
                        while CGM is below 70 mg/dL.  In the primary run the
                        inherited suspension rule stops both.
  --basal-factor F      multiply each patient's programmed basal rate by F
                        before the run, so that the pump is deliberately not
                        ideally titrated for the fast (the paper uses 1.25).

Everything else -- meals, sensor seeds, rule engine, rescue rule, safety
correction, cohort and exclusions -- is identical to the primary run.

Run (from the repository root):
    nice -n 10 python3 code/run_sensitivity.py --decouple \
        --out results/raw_decoupled --workers 3
    nice -n 10 python3 code/run_sensitivity.py --basal-factor 1.25 \
        --out results/raw_overbasal --workers 3

Each full run is resumable: a patient whose result files already exist in
--out is skipped, so an interrupted run can simply be started again.  A pilot
(--patients and --days) always runs.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hb01_simulator as H
import ramadan_simulator_med01 as M
from ramadan_simulator_med01 import ControllerAction

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("G0", "GM")
EXCLUDE = {"child#008"}          # terminal in every arm of the primary run


def controller_action_basal_only(*, cgm, meal_rate, meal_started, sample_time,
                                 basal_rate, basal_factor, icr, isf,
                                 correction_strategy, safety_correction_due,
                                 target=140.0):
    """The primary controller with the meal bolus exempt from suspension.

    Identical to ramadan_simulator_med01.controller_action for the settings
    HB-01 uses (correction_strategy="none"), except that below 70 mg/dL only
    the basal rate is set to zero; the scheduled meal bolus is still given.
    """
    basal = basal_rate * basal_factor
    carb_bolus_u = meal_rate * sample_time / icr if meal_rate > 0 else 0.0
    correction_u = 0.0
    safety_correction = False
    if cgm >= 300.0 and safety_correction_due:
        correction_u = min(1.0, max(0.0, (cgm - 250.0) / isf))
        safety_correction = True
    total_bolus_u = carb_bolus_u + correction_u
    if cgm < 70.0:
        basal = 0.0              # basal suspension kept; meal bolus delivered
    return (ControllerAction(basal=basal, bolus=total_bolus_u / sample_time),
            carb_bolus_u, correction_u, safety_correction)


def job(pid: str, role: str, row, out: Path, decouple: bool, factor: float,
        days: int = 30):
    # ProcessPoolExecutor starts fresh interpreters, so the override is applied
    # again inside each worker.
    if decouple:
        H.controller_action = controller_action_basal_only
    if factor != 1.0:
        row = row.copy()
        row["Basal_U_per_min"] = float(row["Basal_U_per_min"]) * factor
    results = []
    for arm in ARMS:
        t0 = time.time()
        d = out / role / pid / f"Ramadan_{arm}"
        d.mkdir(parents=True, exist_ok=True)
        r = H.run_period(patient_id=pid, role=role, period=f"Ramadan_{arm}",
                         kind="ramadan", arm_name=arm, days=days,
                         seed=H.BASE_SEED + int(pid.split("#")[1]) * 10,
                         params=row, patient_number=int(pid.split("#")[1]),
                         out_dir=d)
        r["Seconds"] = round(time.time() - t0, 1)
        results.append(r)
    return results


def finished(out: Path, role: str, pid: str) -> bool:
    return all((out / role / pid / f"Ramadan_{a}" /
                f"{pid}_Ramadan_{a}_result.json").exists() for a in ARMS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--decouple", action="store_true",
                    help="suspend basal only; always deliver the meal bolus")
    ap.add_argument("--basal-factor", type=float, default=1.0,
                    help="multiply the programmed basal rate (paper uses 1.25)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "raw_sensitivity")
    ap.add_argument("--workers", type=int, default=3,
                    help="parallel worker processes (default 3)")
    ap.add_argument("--patients", nargs="*", default=None,
                    help="restrict to these patient ids (pilot runs)")
    ap.add_argument("--days", type=int, default=30,
                    help="days per arm; use a small value for a pilot")
    args = ap.parse_args()

    params = M.cohort_parameters()
    params = params[~params["Patient"].isin(EXCLUDE)]
    if args.patients:
        params = params[params["Patient"].isin(args.patients)]
    args.out.mkdir(parents=True, exist_ok=True)
    todo = [r for _, r in params.iterrows()
            if args.days != 30 or not finished(args.out, r["Role"], r["Patient"])]
    print(f"decouple={args.decouple} basal_factor={args.basal_factor} "
          f"out={args.out} patients remaining={len(todo)}", flush=True)

    collected = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(job, r["Patient"], r["Role"], r, args.out,
                          args.decouple, args.basal_factor, args.days): r["Patient"]
                for r in todo}
        for f in as_completed(futs):
            try:
                collected.extend(f.result())
                print("done", futs[f], flush=True)
            except Exception as exc:                      # noqa: BLE001
                print("FAILED", futs[f], repr(exc), flush=True)

    if collected:
        pd.DataFrame(collected).to_csv(args.out / "completion.csv", index=False)
    print("ALL DONE")


if __name__ == "__main__":
    main()
