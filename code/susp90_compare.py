#!/usr/bin/env python3
"""Secondary NE-1 analysis (optional pump suspension below 90 mg/dL): paired cross-run contrasts
susp90 vs primary, same patients complete in both runs. Writes
results/derived_susp90/susp90_vs_primary.json."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
RNG = np.random.default_rng(20261211)
NB = 10_000


def boot(d):
    d = np.asarray(d, float)
    bs = [d[RNG.integers(0, d.size, d.size)].mean() for _ in range(NB)]
    return [float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


p = pd.read_csv(R / "derived" / "patient_arm_metrics.csv")
s = pd.read_csv(R / "derived_susp90" / "patient_arm_metrics.csv")
ex = set(json.loads((R / "derived" / "summary.json").read_text())["excluded"]) | \
     set(json.loads((R / "derived_susp90" / "summary.json").read_text())["excluded"])
out = {"excluded": sorted(ex)}
for arm in ("G0", "GM", "F80"):
    a = p[p.Arm == arm].set_index("Patient")
    b = s[s.Arm == arm].set_index("Patient")
    ids = sorted(set(a.index) & set(b.index) - ex)
    out[arm] = {"n": len(ids)}
    for m in ("TBR70_fast", "TIR", "TBR70", "TAR250", "BreakDays", "Rescues"):
        out[arm][m + "_primary"] = float(a.loc[ids, m].mean())
        out[arm][m + "_susp90"] = float(b.loc[ids, m].mean())
        out[arm][m + "_diff"] = boot(b.loc[ids, m].to_numpy() - a.loc[ids, m].to_numpy())
    hs, hl = b.loc[ids, "HypoSamplesFast"], b.loc[ids, "HypoSamplesFastLast6h"]
    out[arm]["share_last6h_susp90"] = float(hl.sum() / hs.sum()) if hs.sum() else None
(R / "derived_susp90").mkdir(exist_ok=True)
(R / "derived_susp90" / "susp90_vs_primary.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
