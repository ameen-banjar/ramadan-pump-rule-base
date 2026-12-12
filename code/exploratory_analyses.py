#!/usr/bin/env python3
"""HB-01 exploratory analyses (not pre-specified).
1) Clock time of fasting-hour hypoglycemia (CGM<70) by arm.
2) Break-the-fast counts under a sustained definition (CGM<70 for >=15 min or
   >300 for >=15 min) instead of a single CGM reading. Breaking does not alter
   glucose in the simulation (rescue is applied in all periods), so counts can
   be recomputed from the traces.
3) Hypoglycemia by period of day: fasting, post-Iftar evening (Iftar-24:00), night (00:00-suhoor).
4) Same metrics on true BG (no sensor noise)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
raw = ROOT/"results"/(sys.argv[1] if len(sys.argv)>1 else "raw_primary")
_tag = (sys.argv[1] if len(sys.argv)>1 else "raw_primary"); out = ROOT/"results"/("derived" if _tag=="raw_primary" else "derived_"+_tag.replace("raw_",""))/"exploratory"; out.mkdir(parents=True, exist_ok=True)
EXCL = {"child#008","adolescent#007"}
import json as _json
_sj = out.parent / "summary.json"
if _sj.exists():  # also drop any run-specific incomplete patients (union keeps earlier results unchanged)
    EXCL |= set(_json.loads(_sj.read_text())["excluded"])
def runs(mask, k=5):
    n=0; r=0; first=[]
    for i,b in enumerate(mask):
        r = r+1 if b else 0
        if r==k: n+=1; first.append(i)
    return first
rows=[]; hours=[]
for f in sorted(raw.glob("*/*/Ramadan_*/*_AllDays.csv.gz")):
    d=pd.read_csv(f, parse_dates=["Time"]); pid=d.Patient.iat[0]
    if pid in EXCL: continue
    arm=d.Period.iat[0].replace("Ramadan_",""); role=pid.split("#")[0]
    cgm=d.CGM_mg_dL.to_numpy(); bg=d.BG_mg_dL.to_numpy(); fast=d.InFast.to_numpy(bool)
    h=(d.Time.dt.hour+d.Time.dt.minute/60).to_numpy()
    evening=(~fast)&(h>=18.5); night=(~fast)&(h<18.5)&~d.Meal.astype(str).isin(["suhoor"]).to_numpy()&(h<6)
    date=d.Time.dt.date.to_numpy()
    # sustained break days
    sb=set()
    for lo in (True,False):
        m=fast&((cgm<70) if lo else (cgm>300))
        for i in runs(m): sb.add(date[i])
    sbh=set(date[i] for i in runs(fast&(cgm<70)))
    rows.append(dict(Patient=pid,Role=role,Arm=arm,
        BreakDays_single=int(d.groupby(d.Time.dt.date).FastBroken.max().sum()),
        BreakDays_sustained=len(sb), BreakDaysHypo_sustained=len(sbh),
        TBR_fast=np.mean(cgm[fast]<70)*100, TBR_evening=np.mean(cgm[evening]<70)*100,
        TBR_night=np.mean(cgm[night]<70)*100,
        TBR_fast_BG=np.mean(bg[fast]<70)*100, TBR_all_BG=np.mean(bg<70)*100,
        TIR_BG=np.mean((bg>=70)&(bg<=180))*100))
    hh=h[fast&(cgm<70)]
    hours.append(pd.DataFrame({"Arm":arm,"Role":role,"Hour":np.floor(hh)}))
R=pd.DataFrame(rows); R.to_csv(out/"exploratory_patient_arm.csv",index=False)
order=["G0","F90","F80","GL","GM","GU","GM-noRise"]
print(R.groupby("Arm").mean(numeric_only=True).reindex(order).round(2).to_string())
H=pd.concat(hours); t=H.groupby(["Arm","Hour"]).size().unstack(0).fillna(0)[order]
t=(t/t.sum()*100).round(1); t.to_csv(out/"fast_hypo_by_clock_hour.csv"); print(t.to_string())

# ---- exploratory paired contrasts (exploratory; no multiplicity claim) ----
rng=np.random.default_rng(7)
def ci(d):
    b=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(10000)]; return np.percentile(b,[2.5,97.5])
W={c:R.pivot(index="Patient",columns="Arm",values=c) for c in ["TBR_night","TBR_evening","BreakDays_sustained","TBR_fast_BG","TIR_BG"]}
lines=[]
for c,a,b in [("TBR_night","GM","GM-noRise"),("TBR_night","GM","G0"),("TBR_evening","GM","GM-noRise"),
              ("BreakDays_sustained","GM","G0"),("BreakDays_sustained","F80","G0"),("TBR_fast_BG","GM","G0"),("TIR_BG","GM","G0")]:
    d=(W[c][a]-W[c][b]).to_numpy(); lo,hi=ci(d)
    lines.append(f"{c}: {a}-{b} = {d.mean():.2f} (95% CI {lo:.2f} to {hi:.2f}), n={len(d)}")
(out/"exploratory_contrasts.txt").write_text("\n".join(lines)); print("\n".join(lines))
