#!/usr/bin/env python3
"""HB-01 on the Hovorka (Cambridge) model: secondary model-structure check.

Plan: HB-01_Hovorka_Plan.md (committed before any run). The Hovorka model and
the 10-adult cohort come unchanged from MED-05 (code/hovorka_med05.py). The meal
scenario, rule engine, arms, rescue, suspension and safety correction are the
HB-01 code paths. Output files have the HB-01 format, so analyze.py,
exploratory_analyses.py and sensitivity_analyses.py run on them unchanged.

Usage: python3 code/hb01_hovorka.py --replicate 0 --workers 3
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import hovorka_med05 as H  # noqa: E402
from hb01_simulator import RESCUE_G, RESCUE_MIN, day_windows  # noqa: E402
from ramadan_simulator_med01 import build_meals, controller_action, summarize_day  # noqa: E402
from rules import ARMS, RuleEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STEP = 3.0                 # min, as HB-01
NOISE_SD = 5.0             # mg/dL, MED-05 sensor
SEED_BASE = 20261213
REPLICATE_OFFSET = 500_000
UPPER_LIMIT = 600.0        # mg/dL terminal, as simglucose
MGDL = 18.015
PERIODS = [("PreRamadan", "pre", "G0")] + [(f"Ramadan_{a}", "ramadan", a) for a in ARMS]


def patient_setup(row):
    p = H.make_params(row)
    u_b = H.find_basal(p)                  # mU/min
    icr = H.find_icr(p, u_b)               # g/U
    tdd = u_b * 1440 / 1000 + H.CHO_DAY / icr
    cf = 1800.0 / tdd                      # mg/dL per U
    return p, u_b, icr, cf


def run_period(*, row, period, kind, arm_name, days, seed, out_dir):
    pid = row[0]
    done_flag = out_dir / f"{pid}_{period}_DailySummary.csv"
    if done_flag.exists():
        return json.loads((out_dir / f"{pid}_{period}_result.json").read_text())
    p, u_b, icr, cf = patient_setup(row)
    start = dt.datetime(2026, 1, 18) if kind == "pre" else dt.datetime(2026, 2, 18)
    meals = build_meals(kind, "adult", start, days)
    windows = day_windows(meals)
    engine = RuleEngine(ARMS[arm_name], "adult", windows, ramadan=(kind == "ramadan"))
    rng = np.random.default_rng(seed)
    y = H.ss_state(u_b, p)
    basal_u_min = u_b / 1000.0
    records, rescues = [], []
    prev_meal = None
    last_safety = last_rescue = None
    terminal = False
    n_steps = int(days * 1440 / STEP)
    mi = 0
    for k in range(n_steps):
        now = start + dt.timedelta(minutes=k * STEP)
        g_true = max(y[0], 0.0) / (p["VG"] * p["BW"]) * MGDL
        cgm = float(np.clip(g_true + rng.normal(0.0, NOISE_SD), 20.0, 600.0))
        while mi < len(meals) and meals[mi].end <= now:
            mi += 1
        meal = meals[mi] if mi < len(meals) and meals[mi].start <= now < meals[mi].end else None
        meal_rate = meal.grams / ((meal.end - meal.start).total_seconds() / 60.0) if meal else 0.0
        meal_started = meal is not None and (prev_meal is None or prev_meal.start != meal.start)

        engine.break_fast_rules(now, cgm)
        rescue = False
        if cgm < 70.0 and (last_rescue is None or now - last_rescue >= dt.timedelta(minutes=RESCUE_MIN)):
            rescues.append((now, now + dt.timedelta(minutes=RESCUE_MIN)))
            last_rescue = now
            rescue = True
            engine._log(now, cgm, "SIM-RESCUE", f"{RESCUE_G:.0f} g carbohydrate")
        factor = engine.basal_factor(now, cgm)
        safety_due = last_safety is None or now - last_safety >= dt.timedelta(hours=4)
        action, carb_u, corr_u, safety = controller_action(
            cgm=cgm, meal_rate=meal_rate, meal_started=meal_started, sample_time=STEP,
            basal_rate=basal_u_min, basal_factor=factor, icr=icr, isf=cf,
            correction_strategy="none", safety_correction_due=safety_due)
        if meal_started:
            engine._log(now, cgm, "BO-1", f"meal bolus {meal.name}")
        if safety:
            last_safety = now
            engine._log(now, cgm, "BO-2", f"correction {corr_u:.2f} U")
        rescue_rate = sum(RESCUE_G / RESCUE_MIN for a, b in rescues[-3:] if a <= now < b)
        cho_rate = meal_rate + rescue_rate
        t0 = k * STEP
        ins_mU = (action.basal + action.bolus) * STEP * 1000.0
        sol = solve_ivp(H.hovorka_ode, [t0, t0 + STEP], y,
                        args=(p, 0.0, [(t0, t0 + STEP, cho_rate * STEP)], [(t0, t0 + STEP, ins_mU)]),
                        method="RK45", max_step=1.0, rtol=1e-4, atol=1e-7)
        if sol.success:
            y = np.maximum(sol.y[:, -1], 0.0)
        win = engine.fasting_window(now)
        records.append({
            "Time": now, "CGM_mg_dL": cgm, "BG_mg_dL": g_true,
            "BasalFactor": factor if cgm >= 70.0 else 0.0,
            "Basal_U_per_min": float(action.basal),
            "Delivered_Insulin_U": ins_mU / 1000.0,
            "CHO_g_per_min": cho_rate, "Rescue": rescue, "Meal": meal.name if meal else "",
            "InFast": win is not None,
            "HoursToIftar": (win.iftar - now).total_seconds() / 3600.0 if win else np.nan,
            "FastBroken": now.date() in engine.state.broken_days,
        })
        prev_meal = meal
        if y[0] / (p["VG"] * p["BW"]) * MGDL > UPPER_LIMIT:
            terminal = True
            break

    frame = pd.DataFrame(records)
    frame.insert(1, "Patient", pid)
    frame.insert(2, "Role", "adult")
    frame.insert(3, "Period", period)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / f"{pid}_{period}_AllDays.csv.gz", index=False)
    pd.DataFrame(engine.state.log).to_csv(out_dir / f"{pid}_{period}_RuleLog.csv", index=False)
    frame["Date"] = pd.to_datetime(frame["Time"]).dt.date
    daily = frame.groupby("Date", sort=True).apply(summarize_day, include_groups=False).reset_index()
    broken = engine.state.broken_days
    daily["FastBroken"] = daily["Date"].map(lambda d: broken.get(d, ""))
    daily.insert(1, "Patient", pid)
    daily.insert(2, "Role", "adult")
    daily.insert(3, "Period", period)
    result = {
        "Patient": pid, "Role": "adult", "Period": period, "Arm": arm_name,
        "DaysRequested": days, "DaysObserved": int(daily.shape[0]), "Terminal": terminal,
        "MinimumBG": float(frame["BG_mg_dL"].min()), "MaximumBG": float(frame["BG_mg_dL"].max()),
        "FastBrokenHypo": int(sum(v == "hypo" for v in broken.values())),
        "FastBrokenHyper": int(sum(v == "hyper" for v in broken.values())),
        "Rescues": int(frame["Rescue"].sum()), "Seed": seed,
        "Basal_U_day": u_b * 1440 / 1000, "ICR_g_per_U": icr, "CF_mgdl_per_U": cf,
    }
    (out_dir / f"{pid}_{period}_result.json").write_text(json.dumps(result, default=str))
    daily.to_csv(done_flag, index=False)
    return result


def run_patient(i, row, out_root, days, replicate):
    seed = SEED_BASE + (i + 1) * 10 + replicate * REPLICATE_OFFSET
    res = []
    for period, kind, arm in PERIODS:
        t = time.time()
        r = run_period(row=row, period=period, kind=kind, arm_name=arm, days=days, seed=seed,
                       out_dir=out_root / "adult" / row[0] / period)
        r["Seconds"] = round(time.time() - t, 1)
        res.append(r)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--patients", nargs="*")
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    if a.workers > 3:
        sys.exit("At most 3 workers on this Mac.")
    out = a.output or ROOT / "results" / f"raw_hovorka{a.replicate}"
    out.mkdir(parents=True, exist_ok=True)
    rows = [(i, r) for i, r in enumerate(H.PATIENTS_ADULT) if not a.patients or r[0] in a.patients]
    allres = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(run_patient, i, r, out, a.days, a.replicate): r[0] for i, r in rows}
        for f in as_completed(futs):
            try:
                allres.extend(f.result())
                print(f"done {futs[f]}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"FAILED {futs[f]}: {exc!r}", flush=True)
    pd.DataFrame(allres).to_csv(out / "completion.csv", index=False)
    (out / "run_manifest.json").write_text(json.dumps({
        "model": "Hovorka 2004, MED-05 corrected (code/hovorka_med05.py)", "cohort": "10 adults",
        "days": a.days, "replicate": a.replicate, "seed_base": SEED_BASE, "noise_sd": NOISE_SD,
        "step_min": STEP, "arms": list(ARMS)}, indent=2))


if __name__ == "__main__":
    main()
