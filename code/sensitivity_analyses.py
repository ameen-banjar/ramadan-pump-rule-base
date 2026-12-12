#!/usr/bin/env python3
"""HB-01 sensitivity analyses.

NOT pre-specified. Reported as exploratory sensitivity analyses.

Usage: python3 code/sensitivity_analyses.py raw_primary   (or raw_seed1, raw_meal1, ...)
Writes results/<derived dir>/sensitivity/.

  S-A  TBR during scheduled fasting hours, truncated at the first fast-breaking
       signal of the day (the signal sample included).
  S-B  H2 by episodes: runs of >= 5 consecutive CGM samples < 70 mg/dL whose onset
       falls in the scheduled fasting window; share with onset in the last 6 h.
  S-C  H4 comparators: (i) pre-Ramadan hypoglycemia events/week alone;
       (ii) risk score with 1 to < 2 events/week coded 1 point instead of 3.5.
  S-D  Long-fast stratum: days whose scheduled fast lasts >= 16 h.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["G0", "F90", "F80", "GL", "GM", "GU", "GM-noRise"]
RNG = np.random.default_rng(20261212)
NB = 10_000

tag = sys.argv[1] if len(sys.argv) > 1 else "raw_primary"
raw = ROOT / "results" / tag
dname = "derived" if tag == "raw_primary" else "derived_" + tag.replace("raw_", "")
dd = ROOT / "results" / dname
out = dd / "sensitivity"
out.mkdir(parents=True, exist_ok=True)
summ = json.loads((dd / "summary.json").read_text())
EXCL = set(summ["excluded"])


def boot_mean(d):
    d = np.asarray(d, float)
    idx = RNG.integers(0, len(d), (NB, len(d)))
    b = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_ratio(num, den):
    num, den = np.asarray(num, float), np.asarray(den, float)
    idx = RNG.integers(0, len(num), (NB, len(num)))
    b = num[idx].sum(1) / np.maximum(den[idx].sum(1), 1)
    return float(num.sum() / den.sum()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def boot_rho(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if np.unique(x).size < 2 or np.unique(y).size < 2:  # constant score (e.g. Hovorka adults)
        return float("nan"), float("nan"), float("nan")
    rho = spearmanr(x, y).statistic
    bs = []
    for _ in range(NB):
        i = RNG.integers(0, len(x), len(x))
        if np.unique(x[i]).size > 1 and np.unique(y[i]).size > 1:
            bs.append(spearmanr(x[i], y[i]).statistic)
    return float(rho), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def episodes(cgm, fast, h2i, k=5):
    """Return list of (onset_in_fast, onset_last6h) for runs of >= k samples < 70."""
    res, run, start = [], 0, None
    for i, b in enumerate(cgm < 70):
        if b:
            if run == 0:
                start = i
            run += 1
            if run == k:
                res.append((bool(fast[start]), bool(fast[start] and h2i[start] <= 6)))
        else:
            run = 0
    return res


rows = []
for f in sorted(raw.glob("*/*/Ramadan_*/*_AllDays.csv.gz")):
    df = pd.read_csv(f, parse_dates=["Time"])
    pid = df["Patient"].iat[0]
    if pid in EXCL:
        continue
    arm = df["Period"].iat[0].replace("Ramadan_", "")
    cgm = df["CGM_mg_dL"].to_numpy()
    fast = df["InFast"].to_numpy(bool)
    fb = df["FastBroken"].to_numpy(bool)
    h2i = df["HoursToIftar"].to_numpy()
    day = df["Time"].dt.date.to_numpy()
    # S-A: truncate at first break signal (inclusive)
    first = np.zeros(len(df), bool)
    prev = np.r_[False, fb[:-1]] & (np.r_[day[:1], day[:-1]] == day)
    first = fb & ~prev
    pre = fast & (~fb | first)
    # S-D: fast length per day
    flen = pd.Series(fast).groupby(day).sum() * 3 / 60
    longd = set(flen[flen >= 15.95].index)
    lmask = np.isin(day, list(longd))
    ep = episodes(cgm, fast, h2i)
    rows.append({
        "Patient": pid, "Role": df["Role"].iat[0], "Arm": arm,
        "TBR_fast_prebreak": np.mean(cgm[pre] < 70) * 100,
        "FastSamples_prebreak": int(pre.sum()),
        "EpisodesFast": sum(e[0] for e in ep),
        "EpisodesFastLast6h": sum(e[1] for e in ep),
        "LongDays": len(longd),
        "TBR_fast_long": np.mean(cgm[fast & lmask] < 70) * 100 if (fast & lmask).any() else np.nan,
        "TIR_long": np.mean((cgm[lmask] >= 70) & (cgm[lmask] <= 180)) * 100 if lmask.any() else np.nan,
        "HypoFast_long": int(np.sum((cgm < 70) & fast & lmask)),
        "HypoFastLast6h_long": int(np.sum((cgm < 70) & fast & lmask & (h2i <= 6))),
    })
pa = pd.DataFrame(rows)
pa.to_csv(out / "sensitivity_patient_arm.csv", index=False)

R = {"raw": tag, "n": int(pa["Patient"].nunique()), "excluded": sorted(EXCL)}
w = pa.pivot(index="Patient", columns="Arm")

# S-A
R["SA_mean_TBR_fast_prebreak"] = {a: float(w["TBR_fast_prebreak"][a].mean()) for a in ARMS}
for a in ["GM", "F80"]:
    R[f"SA_{a}-G0"] = boot_mean(w["TBR_fast_prebreak"][a] - w["TBR_fast_prebreak"]["G0"])
# S-B (G0)
R["SB_G0_episode_share_last6h"] = boot_ratio(w["EpisodesFastLast6h"]["G0"], w["EpisodesFast"]["G0"])
R["SB_G0_episodes"] = [int(w["EpisodesFastLast6h"]["G0"].sum()), int(w["EpisodesFast"]["G0"].sum())]
R["SB_GM_episode_share_last6h"] = boot_ratio(w["EpisodesFastLast6h"]["GM"], w["EpisodesFast"]["GM"])
# S-C
rs = pd.read_csv(dd / "risk_scores.csv").set_index("Patient").loc[w.index]
pm = pd.read_csv(dd / "patient_arm_metrics.csv")
bd = pm[pm["Arm"] == "GM"].set_index("Patient").loc[w.index, "BreakDays"]
R["SC_rho_score"] = boot_rho(rs["RiskScore"], bd)
R["SC_rho_hypo_rate_alone"] = boot_rho(rs["HypoEventsPerWeek"], bd)
ev = rs["HypoEventsPerWeek"]
alt = rs["RiskScore"] - rs["HypoPts"] + np.where(ev == 0, 0, np.where(ev < 2, 1.0, 3.5))
R["SC_alt_coding_changed"] = int((alt != rs["RiskScore"]).sum())
R["SC_rho_score_alt_coding"] = boot_rho(alt, bd)
# S-D
R["SD_long_days_per_patient"] = float(w["LongDays"]["G0"].mean())
for v in ["TBR_fast_long", "TIR_long"]:
    R[f"SD_GM-G0_{v}"] = boot_mean(w[v]["GM"] - w[v]["G0"])
R["SD_G0_share_last6h_long"] = boot_ratio(w["HypoFastLast6h_long"]["G0"], w["HypoFast_long"]["G0"])

(out / "sensitivity_summary.json").write_text(json.dumps(R, indent=2))
print(json.dumps(R, indent=1))
