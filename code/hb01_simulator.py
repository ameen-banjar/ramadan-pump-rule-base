#!/usr/bin/env python3
"""HB-01 simulation: IDF-DAR pump rules executed on 30 UVA/Padova patients.

Reuses the MED-01 simulator (meals, cohort, controller, daily summary;
copied unchanged as ramadan_simulator_med01.py, Zenodo 10.5281/zenodo.21402118)
and adds (1) a time-of-day basal schedule from the rule engine, (2) the
IDF-DAR break-the-fast rules, (3) a rescue-carbohydrate treatment applied
identically in all arms, and (4) an explanation log of every rule firing.

Run (from the HB-01 folder):
    nice -n 10 python3 code/hb01_simulator.py --workers 3
Pilot:
    python3 code/hb01_simulator.py --patients adult#001 child#001 adolescent#001 --days 5
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ramadan_simulator_med01 import (  # noqa: E402
    Meal,
    MealScenario,
    build_meals,
    cohort_parameters,
    controller_action,
    safe_pump,
    summarize_day,
)
from rules import ARMS, DayWindow, RuleEngine  # noqa: E402
from simglucose.patient.t1dpatient import T1DPatient  # noqa: E402
from simglucose.sensor.cgm import CGMSensor  # noqa: E402
from simglucose.simulation.env import T1DSimEnv  # noqa: E402

BASE_SEED = 20260218          # as MED-01
REPLICATE_SEED_OFFSET = 500_000  # as MED-01 sensor robustness
RESCUE_G = 15.0
RESCUE_MIN = 15
ROOT = Path(__file__).resolve().parents[1]


class RescueScenario(MealScenario):
    """MED-01 meal scenario plus rescue carbohydrate added during the run.

    meal_at() returns only scheduled meals (used for bolus decisions), so
    rescue carbohydrate is never bolused. get_action() sums all active
    carbohydrate (scheduled + rescue) for the patient model.
    """

    def __init__(self, meals: list[Meal]):
        super().__init__(meals)
        self.rescues: list[Meal] = []

    def add_rescue(self, when: dt.datetime) -> None:
        self.rescues.append(Meal(when, when + dt.timedelta(minutes=RESCUE_MIN), RESCUE_G, "rescue"))

    def get_action(self, when: dt.datetime):
        rate = 0.0
        meal = self.meal_at(when)
        if meal is not None:
            rate += meal.grams / ((meal.end - meal.start).total_seconds() / 60.0)
        for r in self.rescues[-3:]:
            if r.start <= when < r.end:
                rate += r.grams / RESCUE_MIN
        return SimpleNamespace(meal=rate)


def day_windows(meals: list[Meal]) -> dict[dt.date, DayWindow]:
    windows: dict[dt.date, DayWindow] = {}
    suhoor_end: dict[dt.date, dt.datetime] = {}
    for m in meals:
        if m.name == "suhoor":
            suhoor_end[m.start.date()] = m.end
    for m in meals:
        if m.name == "iftar_fast" and m.start.date() in suhoor_end:
            windows[m.start.date()] = DayWindow(suhoor_end[m.start.date()], m.start)
    return windows


def run_period(*, patient_id: str, role: str, period: str, kind: str, arm_name: str,
               days: int, seed: int, params: pd.Series, out_dir: Path,
               meal_scenario: int = 0, patient_number: int = 0, suspend90: bool = False) -> dict:
    done_flag = out_dir / f"{patient_id}_{period}_DailySummary.csv"
    if done_flag.exists():  # checkpoint: resume
        return json.loads((out_dir / f"{patient_id}_{period}_result.json").read_text())

    start = dt.datetime(2026, 1, 18) if kind == "pre" else dt.datetime(2026, 2, 18)
    end = start + dt.timedelta(days=days)
    if meal_scenario > 0:  # MED-01 seeded meal/timing scenarios (same seed scheme)
        meals = build_meals(kind, role, start, days, stochastic_meals=True,
                            meal_seed=BASE_MEAL_SEED + patient_number * 100 + meal_scenario * 10_000)
    else:
        meals = build_meals(kind, role, start, days)
    scenario = RescueScenario(meals)
    windows = day_windows(meals)
    engine = RuleEngine(ARMS[arm_name], role, windows, ramadan=(kind == "ramadan"))

    patient = T1DPatient.withName(patient_id)
    sensor = CGMSensor.withName("Dexcom", seed=seed)
    env = T1DSimEnv(patient, sensor, safe_pump(), scenario)
    observation = env.reset().observation
    records = []
    previous_meal = None
    last_safety = None
    last_rescue = None
    terminal = False

    while env.time < end:
        now = env.time
        cgm = float(np.asarray(observation.CGM).reshape(-1)[0])
        meal = scenario.meal_at(now)
        meal_rate = 0.0
        if meal is not None:
            meal_rate = meal.grams / ((meal.end - meal.start).total_seconds() / 60.0)
        meal_started = meal is not None and (previous_meal is None or previous_meal.start != meal.start)

        # 1) break-the-fast rules (highest priority)
        engine.break_fast_rules(now, cgm)
        # 2) simulation rescue treatment (all arms, all periods)
        rescue = False
        if cgm < 70.0 and (last_rescue is None or now - last_rescue >= dt.timedelta(minutes=RESCUE_MIN)):
            scenario.add_rescue(now)
            last_rescue = now
            rescue = True
            engine._log(now, cgm, "SIM-RESCUE", f"{RESCUE_G:.0f} g carbohydrate")
        # 3) basal rules
        factor = engine.basal_factor(now, cgm)
        # 4) bolus rules (MED-01 controller: ICR meal bolus; rescue correction
        #    >=300 mg/dL every >=4 h, which satisfies the >=3 h limit of BO-2)
        safety_due = last_safety is None or now - last_safety >= dt.timedelta(hours=4)
        action, carb_u, corr_u, safety = controller_action(
            cgm=cgm, meal_rate=meal_rate, meal_started=meal_started,
            sample_time=float(env.sample_time),
            basal_rate=float(params["Basal_U_per_min"]), basal_factor=factor,
            icr=float(params["ICR_g_per_U"]), isf=float(params["ISF_mg_dL_per_U"]),
            correction_strategy="none", safety_correction_due=safety_due,
        )
        if meal_started:
            engine._log(now, cgm, "BO-1", f"meal bolus {meal.name}")
        if safety:
            last_safety = now
            engine._log(now, cgm, "BO-2", f"correction {corr_u:.2f} U")

        win = engine.fasting_window(now)
        suspended90 = False
        if suspend90 and win is not None and 70.0 <= cgm < 90.0:
            # NE-1 (Ch9 p.174): pump users may try suspending the pump below 90 mg/dL
            # during the fast; below 70 mg/dL SIM-SUSP already applies.
            action = action._replace(basal=0.0, bolus=0.0)
            suspended90 = True
            engine.state.log.append({"Time": now, "CGM_mg_dL": round(cgm, 1), "Rule": "NE-1",
                                     "Family": "basal", "Source": "Ch9 key recommendations, p.174",
                                     "Action": "pump suspended (CGM < 90 mg/dL in fast)"})
        bg = float(env.patient.observation.Gsub)
        step = env.step(action)
        records.append({
            "Time": now, "CGM_mg_dL": cgm, "BG_mg_dL": bg,
            "BasalFactor": factor if (cgm >= 70.0 and not suspended90) else 0.0,
            "Basal_U_per_min": float(action.basal),
            "Delivered_Insulin_U": float(env.insulin_hist[-1]) * float(env.sample_time),
            "CHO_g_per_min": float(step.info["meal"]),
            "Rescue": rescue,
            "Meal": meal.name if meal else "",
            "InFast": win is not None,
            "HoursToIftar": (win.iftar - now).total_seconds() / 3600.0 if win else np.nan,
            "FastBroken": now.date() in engine.state.broken_days,
        })
        observation = step.observation
        previous_meal = meal
        if step.done:
            terminal = True
            break

    frame = pd.DataFrame(records)
    frame.insert(1, "Patient", patient_id)
    frame.insert(2, "Role", role)
    frame.insert(3, "Period", period)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_dir / f"{patient_id}_{period}_AllDays.csv.gz", index=False)
    pd.DataFrame(engine.state.log).to_csv(out_dir / f"{patient_id}_{period}_RuleLog.csv", index=False)

    frame["Date"] = pd.to_datetime(frame["Time"]).dt.date
    daily = frame.groupby("Date", sort=True).apply(summarize_day, include_groups=False).reset_index()
    broken = engine.state.broken_days
    daily["FastBroken"] = daily["Date"].map(lambda d: broken.get(d, ""))
    daily.insert(1, "Patient", patient_id)
    daily.insert(2, "Role", role)
    daily.insert(3, "Period", period)
    result = {
        "Patient": patient_id, "Role": role, "Period": period, "Arm": arm_name,
        "DaysRequested": days, "DaysObserved": int(daily.shape[0]), "Terminal": terminal,
        "MinimumBG": float(frame["BG_mg_dL"].min()), "MaximumBG": float(frame["BG_mg_dL"].max()),
        "FastBrokenHypo": int(sum(v == "hypo" for v in broken.values())),
        "FastBrokenHyper": int(sum(v == "hyper" for v in broken.values())),
        "Rescues": int(frame["Rescue"].sum()), "Seed": seed,
    }
    (out_dir / f"{patient_id}_{period}_result.json").write_text(json.dumps(result, default=str))
    daily.to_csv(done_flag, index=False)  # written last = checkpoint marker
    return result


BASE_MEAL_SEED = 20260614  # as in the MED-01 scenario extension

PERIODS = [("PreRamadan", "pre", "G0")] + [(f"Ramadan_{a}", "ramadan", a) for a in ARMS]


def run_patient(patient_id, role, row, out_root, days, replicate, meal_scenario=0, suspend90=False):
    seed = BASE_SEED + int(patient_id.split("#")[1]) * 10 + replicate * REPLICATE_SEED_OFFSET
    results = []
    for period, kind, arm in PERIODS:
        t0 = time.time()
        r = run_period(patient_id=patient_id, role=role, period=period, kind=kind, arm_name=arm,
                       days=days, seed=seed, params=row, meal_scenario=meal_scenario, suspend90=suspend90,
                       patient_number=int(patient_id.split("#")[1]),
                       out_dir=out_root / role / patient_id / period)
        r["Seconds"] = round(time.time() - t0, 1)
        results.append(r)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "raw_primary")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--replicate", type=int, default=0)
    ap.add_argument("--patients", nargs="*")
    ap.add_argument("--meal-scenario", type=int, default=0,
                    help="0 = fixed meals (primary); 1-3 = MED-01 seeded meal/timing scenarios")
    ap.add_argument("--suspend90", action="store_true",
                    help="secondary analysis: suspend the pump while 70 <= CGM < 90 mg/dL during the fast (NE-1)")
    args = ap.parse_args()
    if args.workers > 3:
        sys.exit("At most 3 workers on this Mac.")

    params = cohort_parameters()
    if args.patients:
        params = params[params["Patient"].isin(args.patients)]
    args.output.mkdir(parents=True, exist_ok=True)
    params.to_csv(args.output / "virtual_cohort_parameters.csv", index=False)

    allres = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(run_patient, r["Patient"], r["Role"], r, args.output, args.days,
                          args.replicate, args.meal_scenario, args.suspend90): r["Patient"] for _, r in params.iterrows()}
        for f in as_completed(futs):
            try:
                allres.extend(f.result())
                print(f"done {futs[f]}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"FAILED {futs[f]}: {exc!r}", flush=True)
    pd.DataFrame(allres).to_csv(args.output / "completion.csv", index=False)
    (args.output / "run_manifest.json").write_text(json.dumps({
        "days": args.days, "replicate": args.replicate, "base_seed": BASE_SEED,
        "meal_scenario": args.meal_scenario, "base_meal_seed": BASE_MEAL_SEED,
        "suspend90": args.suspend90,
        "arms": list(ARMS), "rescue": f"{RESCUE_G} g over {RESCUE_MIN} min, repeat after {RESCUE_MIN} min",
    }, indent=2))


if __name__ == "__main__":
    main()
