#!/usr/bin/env python3
"""HB-01 figures (print, light). Palette: validated default categorical slots."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/"results"/"derived"; F=ROOT/"manuscript"/"figures"
BLUE,ORANGE,AQUA="#257de0","#f47230","#00b894"; INK="#222222"; GRID="#e5e5e5"
plt.rcParams.update({"font.size":9,"axes.edgecolor":"#888888","axes.labelcolor":INK,"xtick.color":INK,
  "ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False,"font.family":"DejaVu Sans"})
ORDER=["G0","F90","F80","GL","GM","GU","GM-noRise"]
def save(fig,name):
    fig.savefig(F/f"{name}.png",dpi=300,bbox_inches="tight"); fig.savefig(F/f"{name}.tiff",dpi=300,bbox_inches="tight"); plt.close(fig)

# Fig 2: clock hour of fasting-hour CGM<70 under G0
t=pd.read_csv(D/"exploratory"/"fast_hypo_by_clock_hour.csv").set_index("Hour")["G0"]
hrs=np.arange(2,19); vals=t.reindex(hrs).fillna(0).to_numpy()
fig,ax=plt.subplots(figsize=(6.3,3.0))
ax.axvspan(14.0,18.5,color="#efefef",zorder=0); ax.axvspan(15.0,18.5,color="#dcdcdc",zorder=0)
ax.bar(hrs+0.5,vals,width=0.85,color=BLUE,zorder=2)
ax.text(14.1,max(vals)*0.97,"GM cut window\nchildren and\nadolescents\n14:00–18:30",fontsize=7.5,va="top",color=INK)
ax.text(15.1,max(vals)*0.62,"adults\n15:00–18:30",fontsize=7.5,va="top",color=INK)
ax.set_xlim(2,19); ax.set_xticks(range(2,20,2)); ax.set_xticklabels([f"{h:02d}:00" for h in range(2,20,2)])
ax.set_ylabel("Share of scheduled fasting-hour\nCGM < 70 mg/dL samples (%)"); ax.set_xlabel("Clock time (iftar at 18:30)")
ax.yaxis.grid(True,color=GRID,zorder=1); ax.set_axisbelow(True)
ax.set_title("When scheduled fasting-hour hypoglycemia occurred under unchanged settings (G0), n = 28",fontsize=9,loc="left")
save(fig,"Figure2_hypo_clock_time")

# Fig 3: TBR by period of day per arm
p=pd.read_csv(D/"exploratory"/"exploratory_patient_arm.csv").groupby("Arm")[["TBR_fast","TBR_evening","TBR_night"]].mean().reindex(ORDER)
x=np.arange(len(ORDER)); w=0.26
fig,ax=plt.subplots(figsize=(6.3,3.0))
for i,(c,col,lab) in enumerate([("TBR_fast",BLUE,"Fasting hours"),("TBR_evening",ORANGE,"Iftar to midnight"),("TBR_night",AQUA,"Midnight to suhoor")]):
    ax.bar(x+(i-1)*w,p[c],width=w-0.03,color=col,label=lab,zorder=2)
ax.set_xticks(x); ax.set_xticklabels(ORDER); ax.set_ylabel("Mean time < 70 mg/dL (%)")
ax.yaxis.grid(True,color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False,fontsize=8,ncol=3,loc="upper left")
ax.set_ylim(0,max(p.max())*1.25)
ax.set_title("Time below 70 mg/dL by part of the day and arm (CGM), n = 28",fontsize=9,loc="left")
save(fig,"Figure3_tbr_by_period")

# Fig 4: risk score vs fast-breaking days (GM)
m=pd.read_csv(D/"patient_arm_metrics.csv"); r=pd.read_csv(D/"risk_scores.csv")
g=m[(m.Arm=="GM")&m.Complete].merge(r,on=["Patient","Role"])
rng=np.random.default_rng(1)
fig,ax=plt.subplots(figsize=(4.2,3.0))
for role,col,mk in [("child",BLUE,"o"),("adolescent",ORANGE,"s"),("adult",AQUA,"^")]:
    s=g[g.Role==role]; ax.scatter(s.RiskScore+rng.uniform(-0.08,0.08,len(s)),s.BreakDays,s=30,color=col,marker=mk,
        edgecolor="white",linewidth=1,label=role.capitalize(),zorder=3)
ax.axvline(6,color="#888888",lw=0.8,ls="--"); ax.text(6.05,1,"high risk > 6",fontsize=7.5,color=INK)
ax.set_xlabel("Partial 2021 IDF–DAR risk score (pre-Ramadan)"); ax.set_ylabel("Days meeting a fast-breaking\ncriterion (GM, of 30)")
ax.yaxis.grid(True,color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False,fontsize=8)
ax.set_title("Partial 2021 risk score and fast-breaking-criterion days, n = 28",fontsize=9,loc="left")
save(fig,"Figure4_risk_score")
print("ok")
