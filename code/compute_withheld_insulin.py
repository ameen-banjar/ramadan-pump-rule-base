#!/usr/bin/env python3
"""Supplementary Table S2c: scheduled meal insulin withheld by the suspension rule.

Scheduled meal insulin at each 3-min sample is the recorded scheduled carbohydrate
rate of that sample times the 3-min step, divided by the patient's insulin-to-
carbohydrate ratio. Rescue carbohydrate is never bolused, so it is removed first:
each rescue delivers 1 g/min for five samples starting at the sample flagged
Rescue, and a rescue can run concurrently with a meal, in which case the recorded
rate is the sum of the two. Withheld insulin is the sum of the scheduled meal
insulin over samples at which the inherited suspension rule stopped delivery,
i.e. CGM < 70 mg/dL.

Usage:  python3 compute_withheld_insulin.py [raw_dir] [cohort_csv]
"""
import sys, glob
import numpy as np
import pandas as pd

RAW  = sys.argv[1] if len(sys.argv) > 1 else 'results/raw_primary'
COH  = sys.argv[2] if len(sys.argv) > 2 else 'results/raw_primary/virtual_cohort_parameters.csv'
EXCL = {'child#008', 'adolescent#007'}   # the 28 primary complete cases
STEP = 3.0                               # minutes per sample
RESCUE_RATE, RESCUE_SAMPLES = 1.0, 5     # 15 g delivered at 1 g/min

def scheduled_meal_cho(d):
    """Recorded carbohydrate rate with the concurrent rescue component removed."""
    resc = np.zeros(len(d))
    for i in np.flatnonzero(d.Rescue.to_numpy()):
        resc[i:i + RESCUE_SAMPLES] = RESCUE_RATE
    cho = np.clip(d.CHO_g_per_min.to_numpy() - resc, 0.0, None)
    return np.where(d.Meal.notna().to_numpy(), cho, 0.0)

rows = []
icr = pd.read_csv(COH).set_index('Patient').ICR_g_per_U
for f in sorted(glob.glob(f'{RAW}/*/*/Ramadan*/*AllDays.csv.gz')):
    pid, arm = f.split('/')[-3], f.split('/')[-2]
    if pid in EXCL:
        continue
    d = pd.read_csv(f, usecols=['Time', 'CGM_mg_dL', 'CHO_g_per_min', 'Rescue', 'Meal'])
    dose = pd.Series(scheduled_meal_cho(d) * STEP / icr[pid])
    susp = (d.CGM_mg_dL < 70).to_numpy()
    hit  = d[susp & d.Meal.notna().to_numpy()]
    rows.append({'Arm': arm,
                 'scheduled': dose.sum(),
                 'withheld': dose[susp].sum(),
                 'suhoor':   dose[susp & (d.Meal == 'suhoor').to_numpy()].sum(),
                 'meals_affected': len(set(zip(hit.Time.str[:10], hit.Meal)))})

r = pd.DataFrame(rows).groupby('Arm').sum()
r['other'] = r.withheld - r.suhoor
r['withheld_pct'] = 100 * r.withheld / r.scheduled
r['per_patient'] = r.withheld / 28
order = ['Ramadan_G0', 'Ramadan_F90', 'Ramadan_F80', 'Ramadan_GL',
         'Ramadan_GM', 'Ramadan_GU', 'Ramadan_GM-noRise']
print(r.reindex([a for a in order if a in r.index]).round(4).to_string())
