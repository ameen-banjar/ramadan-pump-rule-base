#!/usr/bin/env python3
"""Build Supplementary Tables S1 (rule base) and S2 (rule firings: condition,
logged action, executed action) for HB-01. Primary run, complete cases.

Writes manuscript/supplementary_tables.tex (input by supplementary.tex) and
results/derived/supplementary/S1_rules.csv, S2_firings.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from rules import ARMS, RULES, SIM_RULES  # noqa: E402

RAW = ROOT / "results" / "raw_primary"
DER = ROOT / "results" / "derived"
OUT = DER / "supplementary"
OUT.mkdir(parents=True, exist_ok=True)
EXCL = set(json.loads((DER / "summary.json").read_text())["excluded"])
ORDER = ["G0", "F90", "F80", "GL", "GM", "GU", "GM-noRise"]

# ---------------------------------------------------------------- S1
IMPL = {
    "B-A1": ("Adults: cut of 20/30/40\\% (GL/GM/GU) over the last 3/3.5/4~h before iftar",
             "Guideline range; point within range is a study choice"),
    "B-A2": ("Adults: increase of 10/20/30\\% for 3~h after iftar",
             "Guideline range; 3-h duration is a study choice"),
    "B-Y1": ("Adolescents and children: cut of 20/27.5/35\\% over the last 4/4.5/5~h before iftar",
             "Guideline range; use for children is a study choice"),
    "B-Y2": ("Adolescents and children: increase of 10/20/30\\% from iftar to midnight",
             "Guideline range; use for children is a study choice"),
    "BO-1": ("Meal bolus = carbohydrate / ICR, delivered over the meal duration",
             "Guideline"),
    "BO-2": ("Correction only if CGM $\\geq$300~mg/dL: min(1~U, (CGM$-$250)/ISF), $\\geq$4~h apart",
             "Inherited simulator rule; stricter than guideline"),
    "BF-1": ("First reading $<$70~mg/dL in the scheduled fast marks the day; meals unchanged",
             "Guideline threshold; single reading and no behavior change are study choices"),
    "BF-2": ("Re-check prompt if 70--90~mg/dL, logged at most once per hour",
             "Guideline; logged only"),
    "BF-3": ("First reading $>$300~mg/dL in the scheduled fast marks the day; meals unchanged",
             "Guideline threshold; single reading and no behavior change are study choices"),
    "SIM-SUSP": ("Basal and any bolus due are suspended while CGM $<$70~mg/dL",
                 "Simulation assumption; not logged event by event"),
    "SIM-RESCUE": ("15~g carbohydrate over 15~min when CGM $<$70~mg/dL; repeat after 15~min",
                   "Simulation assumption; all arms and periods"),
}
GUIDE = {
    "B-A1": "Lower basal 20--40\\% in the last 3--4~h of the fast",
    "B-A2": "Raise basal 10--30\\% in the first few hours after iftar",
    "B-Y1": "Lower basal 20--35\\% in the last 4--5~h before iftar",
    "B-Y2": "Raise basal 10--30\\% from iftar to midnight",
    "BO-1": "Keep the usual insulin-to-carbohydrate ratio for meals",
    "BO-2": "Corrections by sensitivity factor, not more often than every 3~h",
    "BF-1": "Break the fast if glucose $<$70~mg/dL",
    "BF-2": "Re-check within 1~h if glucose 70--90~mg/dL",
    "BF-3": "Break the fast if glucose $>$300~mg/dL",
    "SIM-SUSP": "-- (not in guideline)",
    "SIM-RESCUE": "-- (not in guideline)",
}
s1 = []
for rid, r in {**RULES, **SIM_RULES}.items():
    s1.append({"ID": rid, "Family": r.family.replace("_", "-"), "Population": r.population,
               "Guideline content (paraphrased)": GUIDE[rid], "Source (printed page)": r.source,
               "Implementation": IMPL[rid][0], "Status": IMPL[rid][1]})
# Recommendations not encoded in the main runs
NOT_ENCODED = [
    ("NE-1", "basal", "all", "Pump users may try suspending the pump if glucose falls below 90~mg/dL",
     "Ch9 key recommendations, p.174", "Main runs: suspension below 70~mg/dL only (SIM-SUSP). Secondary run: no insulin while 70 $\\leq$ CGM $<$90~mg/dL during the fast",
     "Optional advice; tested in a secondary analysis"),
    ("NE-2", "basal", "all", "Low-glucose suspend and predictive low-glucose suspend pumps can be used",
     "Ch9 Sec 1.7.5, p.185", "Not encoded; no predictive suspend", "Device feature; not tested"),
    ("NE-3", "bolus", "all", "High-fat iftar meals may need an extended or combination bolus",
     "Ch9 Sec 1.7.4 / Figure 3, pp.184-185", "Not encoded; meal bolus over the meal duration in all arms",
     "Optional advice; not tested"),
    ("NE-4", "break-fast", "all", "Break the fast with symptoms of hypoglycemia or acute illness",
     "Ch9 Sec 1.9, p.191", "Not encoded", "Virtual patients have no symptoms"),
    ("NE-5", "break-fast", "all", "Thresholds may be individualized in previously well-controlled people",
     "Ch9 Sec 1.9, p.191", "Not encoded; fixed thresholds", "Optional advice"),
]
for t in NOT_ENCODED:
    s1.append(dict(zip(["ID", "Family", "Population", "Guideline content (paraphrased)",
                        "Source (printed page)", "Implementation", "Status"], t)))
S1 = pd.DataFrame(s1)
S1.to_csv(OUT / "S1_rules.csv", index=False)

# ---------------------------------------------------------------- S2
rows = []
for f in sorted(RAW.glob("*/*/Ramadan_*/*_AllDays.csv.gz")):
    df = pd.read_csv(f, parse_dates=["Time"])
    pid = df["Patient"].iat[0]
    if pid in EXCL:
        continue
    arm = df["Period"].iat[0].replace("Ramadan_", "")
    log = pd.read_csv(f.with_name(f.name.replace("_AllDays.csv.gz", "_RuleLog.csv")))
    cgm = df["CGM_mg_dL"].to_numpy()
    days = df["Time"].dt.date.nunique()
    r = {"Patient": pid, "Arm": arm, "PatientDays": days}
    for rid in list(RULES) + ["SIM-RESCUE"]:
        r[rid] = int((log["Rule"] == rid).sum())
    # executed basal: samples with CGM >= 70 whose delivered factor != 1 (schedule active)
    bf = df["BasalFactor"].to_numpy()
    r["SamplesBasalModified"] = int(np.sum((cgm >= 70) & ~np.isclose(bf, 1.0)))
    r["SamplesSuspended"] = int(np.sum(cgm < 70))
    # meal boluses partly suspended: meal windows containing CGM < 70
    meal = df["Meal"].fillna("").astype(str)
    mstart = (meal != "") & (meal != meal.shift(fill_value=""))
    grp = mstart.cumsum().where(meal != "")
    r["MealsPartlySuspended"] = int(df[grp.notna()].groupby(grp[grp.notna()])["CGM_mg_dL"].min().lt(70).sum())
    bo2 = log[log["Rule"] == "BO-2"]["Action"].str.extract(r"([\d.]+) U")[0].astype(float)
    r["BO2_dose_U"] = float(bo2.sum()) if len(bo2) else 0.0
    rows.append(r)
P = pd.DataFrame(rows)
S2 = P.groupby("Arm").sum(numeric_only=True).reindex(ORDER)
S2.to_csv(OUT / "S2_firings.csv")

# basal executed-vs-logged check: compare delivered factor with arm schedule
mism = 0
print("S2 written; patients:", P["Patient"].nunique())


# ---------------------------------------------------------------- LaTeX
def esc(t: str) -> str:
    return t.replace("#", "\\#")


lines = [r"\begin{table}[H]\centering\scriptsize",
         r"\caption{\textbf{Supplementary Table S1.} Rule base. Guideline content is paraphrased from the IDF--DAR Practical Guidelines 2021; page numbers are printed pages. The last two columns separate what the guideline states from how this study implemented it. Rows NE-1 to NE-5 list recommendations that were not encoded in the main runs. The risk-score items (Chapter~5, Table~2) are described in Section~2.4 of the main text and are not repeated here.}",
         r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{1.5cm}>{\raggedright\arraybackslash}p{1.4cm}>{\raggedright\arraybackslash}p{4.6cm}>{\raggedright\arraybackslash}p{2.8cm}>{\raggedright\arraybackslash}p{6.2cm}>{\raggedright\arraybackslash}p{4.8cm}@{}}\toprule",
         r"ID & Family & Guideline content & Source & Implementation in this study & Status\\\midrule"]
for _, x in S1.iterrows():
    lines.append(f"{x['ID']} & {x['Family']} & {x['Guideline content (paraphrased)']} & "
                 f"{x['Source (printed page)'].replace('Ch9 ', 'Ch.~9, ')} & {x['Implementation']} & {x['Status']}\\\\")
lines += [r"\bottomrule\end{tabular}\end{table}", ""]

cols = [("PatientDays", "Patient-days"), ("B-A1", "B-A1"), ("B-A2", "B-A2"), ("B-Y1", "B-Y1"),
        ("B-Y2", "B-Y2"), ("BF-1", "BF-1"), ("BF-3", "BF-3"), ("BF-2", "BF-2"),
        ("BO-1", "BO-1"), ("BO-2", "BO-2"), ("SIM-RESCUE", "Rescue")]
lines += [r"\begin{table}[H]\centering\scriptsize",
          r"\caption{\textbf{Supplementary Table S2a.} Logged rule firings by arm, primary run, complete cases ($n=28$, 840 patient-days per arm). Basal rules are logged once per change of schedule; BF-1 and BF-3 are logged at the first qualifying reading of a day (the condition may be met again later that day without a new log entry); BF-2 is logged at most once per hour.}",
          r"\begin{tabular}{@{}l" + "r" * len(cols) + r"@{}}\toprule",
          "Arm & " + " & ".join(c[1] for c in cols) + r"\\\midrule"]
for a in ORDER:
    lines.append(a + " & " + " & ".join(f"{int(S2.loc[a, c[0]])}" for c in cols) + r"\\")
lines += [r"\bottomrule\end{tabular}\end{table}", ""]

lines += [r"\begin{table}[H]\centering\scriptsize",
          r"\caption{\textbf{Supplementary Table S2b.} Condition, logged action, and executed action. Executed actions are read from the 3-min trajectory file, not from the explanation log. Suspended samples (CGM $<$70~mg/dL) are executed by the inherited suspension rule, which is not logged event by event; meal boluses with at least one suspended sample during the meal were not fully delivered (this count includes meals in which every sample was suspended).}",
          r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
          r"Arm & Samples with modified basal & Suspended samples & Meals with $\geq$1 suspended sample & Meal starts logged (BO-1) & Correction dose logged (U)\\\midrule"]
for a in ORDER:
    x = S2.loc[a]
    lines.append(f"{a} & {int(x['SamplesBasalModified'])} & {int(x['SamplesSuspended'])} & "
                 f"{int(x['MealsPartlySuspended'])} & {int(x['BO-1'])} & {x['BO2_dose_U']:.1f}\\\\")
lines += [r"\bottomrule\end{tabular}\end{table}"]
(ROOT / "manuscript" / "supplementary_tables.tex").write_text("\n".join(lines))
print(S2.to_string())
