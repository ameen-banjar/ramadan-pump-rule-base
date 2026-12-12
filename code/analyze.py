#!/usr/bin/env python3
"""HB-01 pre-specified analysis (H1-H4). Reads results/raw_primary, writes results/derived."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
ARMS = ["G0", "F90", "F80", "GL", "GM", "GU", "GM-noRise"]
RNG_SEED = 20261211
N_PERM = 10_000
N_BOOT = 10_000


def load(raw: Path):
    rows, frames = [], {}
    for f in sorted(raw.glob("*/*/*/*_AllDays.csv.gz")):
        df = pd.read_csv(f, parse_dates=["Time"])
        pid, period = df["Patient"].iat[0], df["Period"].iat[0]
        frames[(pid, period)] = df
    comp = pd.read_csv(raw / "completion.csv")
    return frames, comp


def hypo_events(cgm: np.ndarray, min_samples: int = 5) -> int:
    """Events of CGM < 70 mg/dL lasting >= 15 min (5 samples of 3 min)."""
    below = cgm < 70
    n, run = 0, 0
    for b in below:
        run = run + 1 if b else 0
        if run == min_samples:
            n += 1
    return n


def patient_metrics(df: pd.DataFrame) -> dict:
    cgm = df["CGM_mg_dL"].to_numpy()
    fast = df["InFast"].to_numpy(bool)
    date = df["Time"].dt.date
    broken = df.groupby(date)["FastBroken"].max()
    fb_type = None
    m = {
        "TIR": np.mean((cgm >= 70) & (cgm <= 180)) * 100,
        "TBR70": np.mean(cgm < 70) * 100,
        "TBR54": np.mean(cgm < 54) * 100,
        "TAR250": np.mean(cgm > 250) * 100,
        "TAR300": np.mean(cgm > 300) * 100,
        "MeanCGM": float(cgm.mean()),
        "TBR70_fast": np.mean(cgm[fast] < 70) * 100 if fast.any() else np.nan,
        "BreakDays": int(broken.sum()),
        "Rescues": int(df["Rescue"].sum()),
        "HypoSamplesFast": int(np.sum(cgm[fast] < 70)),
        "HypoSamplesFastLast6h": int(np.sum((cgm < 70) & fast & (df["HoursToIftar"].to_numpy() <= 6))),
    }
    f = 1.509 * ((np.log(np.clip(cgm, 1, None)) ** 1.084) - 5.381)
    r = 10 * f ** 2
    m["LBGI"] = float(np.where(f < 0, r, 0).mean())
    m["HBGI"] = float(np.where(f > 0, r, 0).mean())
    return m


def risk_score(pre: pd.DataFrame) -> dict:
    cgm = pre["CGM_mg_dL"].to_numpy()
    days = len(cgm) * 3 / 1440
    ev_week = hypo_events(cgm) / days * 7
    hypo_pts = 0.0 if ev_week == 0 else (1.0 if ev_week < 1 else 3.5)
    gmi = 3.31 + 0.02392 * cgm.mean()
    gly_pts = 0.0 if gmi < 7.5 else (1.0 if gmi <= 9 else 2.0)
    score = 1.0 + 2.5 + hypo_pts + gly_pts  # T1D + pump + derived; others fixed at 0
    cat = "low" if score <= 3 else ("moderate" if score <= 6 else "high")
    return {"HypoEventsPerWeek": ev_week, "GMI": gmi, "HypoPts": hypo_pts,
            "GlyPts": gly_pts, "RiskScore": score, "RiskCategory": cat}


def signflip_p(d: np.ndarray, rng) -> float:
    d = d[~np.isnan(d)]
    obs = abs(d.mean())
    if np.allclose(d, 0):
        return 1.0
    signs = rng.choice([-1.0, 1.0], size=(N_PERM, d.size))
    null = np.abs((signs * d).mean(axis=1))
    return (np.sum(null >= obs - 1e-12) + 1) / (N_PERM + 1)


def boot_ci(d: np.ndarray, rng, stat=np.mean):
    d = d[~np.isnan(d)]
    idx = rng.integers(0, d.size, size=(N_BOOT, d.size))
    bs = np.array([stat(d[i]) for i in idx])
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "results" / "raw_primary")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "derived")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    frames, comp = load(args.raw)
    ram = comp[comp["Period"].str.startswith("Ramadan")]
    bad = set(ram.loc[ram["Terminal"] | (ram["DaysObserved"] < 30), "Patient"])
    patients = sorted({p for p, _ in frames} - bad)

    recs, risk = [], []
    for pid in sorted({p for p, _ in frames}):
        role = pid.split("#")[0]
        risk.append({"Patient": pid, "Role": role, **risk_score(frames[(pid, "PreRamadan")])})
        for arm in ARMS:
            key = (pid, f"Ramadan_{arm}")
            if key in frames:
                recs.append({"Patient": pid, "Role": role, "Arm": arm,
                             "Complete": pid in patients, **patient_metrics(frames[key])})
    met = pd.DataFrame(recs)
    risk = pd.DataFrame(risk)
    met.to_csv(args.out / "patient_arm_metrics.csv", index=False)
    risk.to_csv(args.out / "risk_scores.csv", index=False)

    cc = met[met["Complete"]]
    wide = {v: cc.pivot(index="Patient", columns="Arm", values=v) for v in
            ["TIR", "TBR70_fast", "BreakDays", "TBR70", "TAR250"]}
    role_of = cc.drop_duplicates("Patient").set_index("Patient")["Role"]

    # ---- pre-specified contrast family (Holm) ----
    contrasts = [("H1", "GM", "G0", "TBR70_fast", "all"), ("H1", "GM", "G0", "BreakDays", "all"),
                 ("H1", "GM", "G0", "TIR", "all"), ("H1", "GM", "F80", "TIR", "all")]
    for role in ["child", "adolescent", "adult"]:
        contrasts += [("H3", "GU", "GL", "TIR", role), ("H3", "GU", "GL", "TBR70_fast", role)]
    out = []
    for hyp, a, b, var, grp in contrasts:
        w = wide[var]
        if grp != "all":
            w = w[role_of.reindex(w.index) == grp]
        d = (w[a] - w[b]).to_numpy(float)
        if d.size == 0:  # group absent (e.g. adults-only Hovorka cohort)
            continue
        lo, hi = boot_ci(d, rng)
        out.append({"Hypothesis": hyp, "Contrast": f"{a} - {b}", "Outcome": var, "Group": grp,
                    "n": int(np.sum(~np.isnan(d))), "MeanDiff": float(np.nanmean(d)),
                    "CI_low": lo, "CI_high": hi, "P_perm": signflip_p(d, rng)})
    res = pd.DataFrame(out)
    res["P_holm"] = holm(res["P_perm"].tolist())
    res.to_csv(args.out / "prespecified_contrasts.csv", index=False)

    # H3 decision rule
    h3 = res[res["Hypothesis"] == "H3"].copy()
    h3["Relevant"] = np.where(h3["Outcome"] == "TIR", h3["MeanDiff"].abs() >= 5,
                              h3["MeanDiff"].abs() >= 1) & ((h3["CI_low"] > 0) | (h3["CI_high"] < 0))

    # ---- H2: share of fasting hypoglycemia in last 6 h (G0, pooled) ----
    g0 = cc[cc["Arm"] == "G0"].set_index("Patient")
    num, den = g0["HypoSamplesFastLast6h"].to_numpy(float), g0["HypoSamplesFast"].to_numpy(float)
    share = num.sum() / den.sum() if den.sum() > 0 else np.nan
    idx = rng.integers(0, len(num), size=(N_BOOT, len(num)))
    bs = np.array([num[i].sum() / den[i].sum() if den[i].sum() > 0 else np.nan for i in idx])
    h2 = {"Share": share, "CI_low": float(np.nanpercentile(bs, 2.5)),
          "CI_high": float(np.nanpercentile(bs, 97.5)), "HypoSamplesFast": int(den.sum()),
          "PatientsWithFastHypo": int((den > 0).sum())}
    h2["Supported"] = bool(h2["CI_low"] > 0.5)

    # ---- H4: risk score vs fast-breaking days under GM ----
    gm = cc[cc["Arm"] == "GM"].merge(risk, on=["Patient", "Role"])
    x, y = gm["RiskScore"].to_numpy(float), gm["BreakDays"].to_numpy(float)
    rho = spearmanr(x, y).statistic if np.ptp(x) > 0 else np.nan
    bsr = []
    for i in rng.integers(0, len(x), size=(N_BOOT, len(x))):
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            bsr.append(spearmanr(x[i], y[i]).statistic)
    h4 = {"rho": float(rho), "CI_low": float(np.percentile(bsr, 2.5)) if bsr else np.nan,
          "CI_high": float(np.percentile(bsr, 97.5)) if bsr else np.nan, "n": len(x),
          "ScoreCounts": risk["RiskCategory"].value_counts().to_dict()}

    # ---- descriptive tables ----
    desc_cols = ["TIR", "TBR70", "TBR54", "TBR70_fast", "TAR250", "TAR300", "BreakDays",
                 "Rescues", "LBGI", "HBGI", "MeanCGM"]
    cc.groupby("Arm")[desc_cols].mean().reindex(ARMS).round(2).to_csv(args.out / "arm_means_all.csv")
    cc.groupby(["Role", "Arm"])[desc_cols].mean().round(2).to_csv(args.out / "arm_means_by_role.csv")

    # ---- rule firing summary ----
    logs = []
    for f in args.raw.glob("*/*/Ramadan_*/*_RuleLog.csv"):
        lg = pd.read_csv(f)
        if lg.empty:
            continue
        lg["Arm"] = f.parent.name.replace("Ramadan_", "")
        lg["Role"] = f.parent.parent.parent.name
        logs.append(lg)
    if logs:
        lg = pd.concat(logs)
        lg.pivot_table(index="Rule", columns="Arm", values="Time", aggfunc="count",
                       fill_value=0).reindex(columns=ARMS).to_csv(args.out / "rule_firings_by_arm.csv")
        # timing of BF-1 events: hours before Iftar
        bf = lg[lg["Rule"] == "BF-1"].copy()
        bf["Hour"] = pd.to_datetime(bf["Time"]).dt.hour + pd.to_datetime(bf["Time"]).dt.minute / 60
        bf[["Arm", "Role", "Time", "Hour", "CGM_mg_dL"]].to_csv(args.out / "bf1_events.csv", index=False)

    summary = {"n_patients_total": len({p for p, _ in frames}), "n_complete": len(patients),
               "excluded": sorted(bad), "H2": h2, "H4": h4,
               "H3_relevant_any": bool(h3["Relevant"].any()),
               "H3_detail": h3[["Group", "Outcome", "MeanDiff", "CI_low", "CI_high", "Relevant"]]
               .to_dict("records")}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    print(res.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
