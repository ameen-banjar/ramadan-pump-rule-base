"""Night-time TBR (00:00 to suhoor) for GM vs GM-noRise on CGM and on noise-free
model glucose, primary UVA/Padova run and Hovorka seeds 0-2; also the sequential
TIR split (GM-noRise - G0, GM - GM-noRise). Bootstrap 95% CIs (10,000 resamples)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[1]
for tag,der in [("raw_primary","derived"),("raw_hovorka0","derived_hovorka0"),("raw_hovorka1","derived_hovorka1"),("raw_hovorka2","derived_hovorka2")]:
    EX={"child#008","adolescent#007"}
    sj=ROOT/"results"/der/"summary.json"
    if sj.exists(): EX|=set(json.loads(sj.read_text())["excluded"])
    rows=[]
    for f in sorted((ROOT/"results"/tag).glob("*/*/Ramadan_*/*_AllDays.csv.gz")):
        d=pd.read_csv(f,parse_dates=["Time"]); pid=d.Patient.iat[0]
        if pid in EX: continue
        arm=d.Period.iat[0].replace("Ramadan_","")
        if arm not in ("GM","GM-noRise","G0"): continue
        cgm=d.CGM_mg_dL.to_numpy(); bg=d.BG_mg_dL.to_numpy(); fast=d.InFast.to_numpy(bool)
        h=(d.Time.dt.hour+d.Time.dt.minute/60).to_numpy()
        night=(~fast)&(h<18.5)&~d.Meal.astype(str).isin(["suhoor"]).to_numpy()&(h<6)
        rows.append(dict(P=pid,Arm=arm,cgm=np.mean(cgm[night]<70)*100,bg=np.mean(bg[night]<70)*100,
             tir=np.mean((cgm>=70)&(cgm<=180))*100))
    R=pd.DataFrame(rows); rng=np.random.default_rng(7)
    def s(c,a,b):
        W=R.pivot(index="P",columns="Arm",values=c); x=(W[a]-W[b]).to_numpy()
        bs=[x[rng.integers(0,len(x),len(x))].mean() for _ in range(10000)]
        lo,hi=np.percentile(bs,[2.5,97.5]); return f"{x.mean():+.3f} ({lo:+.3f} to {hi:+.3f}) n={len(x)}"
    print(tag,"night CGM",s("cgm","GM","GM-noRise"),"| night BG",s("bg","GM","GM-noRise"))
    print("   TIR noRise-G0",s("tir","GM-noRise","G0"),"| GM-noRise",s("tir","GM","GM-noRise"),"| GM-G0",s("tir","GM","G0"))
