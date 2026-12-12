"""HB-01 rule base and forward-chaining engine for IDF-DAR 2021 pump rules.

Every rule carries its source in: International Diabetes Federation and DAR
International Alliance. Diabetes and Ramadan: Practical Guidelines 2021.
Page numbers are the printed page numbers of that document. Rule text is
paraphrased; the guideline's tables are not reproduced.

The engine is evaluated once per 3-min simulator sample. Priority order:
break-the-fast rules, then basal rules, then bolus rules. Each firing is
written to an explanation log (time, CGM, rule id, source, action).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Rule:
    rule_id: str
    family: str
    population: str
    text: str
    source: str


RULES: dict[str, Rule] = {
    r.rule_id: r
    for r in (
        Rule("B-A1", "basal", "adult",
             "Reduce basal rate by 20-40% in the last 3-4 h of the fast",
             "Ch9 Table 7 / Sec 1.8.3, pp.190-191"),
        Rule("B-A2", "basal", "adult",
             "Increase basal rate by 10-30% in the first few hours after Iftar",
             "Ch9 Table 7 / Sec 1.8.3, pp.190-191"),
        Rule("B-Y1", "basal", "adolescent",
             "Reduce basal rate by 20-35% in the last 4-5 h before Iftar",
             "Ch9 Figure 3, p.185"),
        Rule("B-Y2", "basal", "adolescent",
             "Increase basal rate by 10-30% from Iftar until midnight",
             "Ch9 Figure 3, p.185"),
        Rule("BO-1", "bolus", "all",
             "Meal bolus from usual insulin-to-carbohydrate ratio",
             "Ch9 Sec 1.7.4 / Table 7, pp.184,191"),
        Rule("BO-2", "bolus", "all",
             "Correction bolus by ISF; not more often than every 3 h",
             "Ch9 Sec 1.7.2, p.179"),
        Rule("BF-1", "break_fast", "all",
             "Break the fast if glucose < 70 mg/dL",
             "Ch9 Sec 1.9, p.191"),
        Rule("BF-2", "break_fast", "all",
             "Re-check within 1 h if glucose 70-90 mg/dL",
             "Ch9 Sec 1.9, p.191"),
        Rule("BF-3", "break_fast", "all",
             "Break the fast if glucose > 300 mg/dL",
             "Ch9 Sec 1.9, p.191"),
    )
}

# Non-guideline simulation safety behaviors (logged, flagged as such).
SIM_RULES: dict[str, Rule] = {
    "SIM-SUSP": Rule("SIM-SUSP", "simulator", "all",
                     "Suspend basal and bolus while CGM < 70 mg/dL (inherited from MED-01)",
                     "Simulation assumption"),
    "SIM-RESCUE": Rule("SIM-RESCUE", "simulator", "all",
                       "15 g fast-acting carbohydrate over 15 min when CGM < 70 mg/dL; "
                       "repeat if still < 70 mg/dL after 15 min",
                       "Simulation assumption"),
}


@dataclass(frozen=True)
class Arm:
    """One pre-specified Ramadan arm. Values chosen inside guideline ranges."""

    name: str
    kind: str  # "unchanged", "flat", "guideline"
    flat_factor: float = 1.0
    # (reduction fraction, reduction window hours) per population
    adult_cut: tuple[float, float] = (0.0, 0.0)
    youth_cut: tuple[float, float] = (0.0, 0.0)
    rise: float = 0.0  # post-Iftar increase fraction (0 = none)


ARMS: dict[str, Arm] = {
    a.name: a
    for a in (
        Arm("G0", "unchanged"),
        Arm("F90", "flat", flat_factor=0.90),
        Arm("F80", "flat", flat_factor=0.80),
        Arm("GL", "guideline", adult_cut=(0.20, 3.0), youth_cut=(0.20, 4.0), rise=0.10),
        Arm("GM", "guideline", adult_cut=(0.30, 3.5), youth_cut=(0.275, 4.5), rise=0.20),
        Arm("GU", "guideline", adult_cut=(0.40, 4.0), youth_cut=(0.35, 5.0), rise=0.30),
        Arm("GM-noRise", "guideline", adult_cut=(0.30, 3.5), youth_cut=(0.275, 4.5), rise=0.0),
    )
}

ADULT_RISE_HOURS = 3.0  # "first few hours" after Iftar: study assumption


@dataclass
class DayWindow:
    fast_start: dt.datetime  # end of suhoor meal
    iftar: dt.datetime       # start of iftar_fast meal


@dataclass
class EngineState:
    broken_days: dict = field(default_factory=dict)      # date -> "hypo"/"hyper"
    last_recheck_log: dt.datetime | None = None
    active_basal_rule: str | None = None
    log: list = field(default_factory=list)


class RuleEngine:
    def __init__(self, arm: Arm, role: str, windows: dict[dt.date, DayWindow], ramadan: bool):
        self.arm = arm
        self.role = role
        self.population = "adult" if role == "adult" else "adolescent"
        self.windows = windows
        self.ramadan = ramadan
        self.state = EngineState()

    # ---- helpers -------------------------------------------------------
    def _log(self, when, cgm, rule_id, action):
        rule = RULES.get(rule_id) or SIM_RULES[rule_id]
        self.state.log.append({
            "Time": when, "CGM_mg_dL": round(cgm, 1), "Rule": rule_id,
            "Family": rule.family, "Source": rule.source, "Action": action,
        })

    def fasting_window(self, when: dt.datetime) -> DayWindow | None:
        if not self.ramadan:
            return None
        w = self.windows.get(when.date())
        if w and w.fast_start <= when < w.iftar:
            return w
        return None

    def _post_iftar(self, when: dt.datetime) -> bool:
        w = self.windows.get(when.date())
        if not w or when < w.iftar:
            return False
        if self.population == "adult":
            return when < w.iftar + dt.timedelta(hours=ADULT_RISE_HOURS)
        midnight = dt.datetime.combine(w.iftar.date() + dt.timedelta(days=1), dt.time(0, 0))
        return when < midnight

    # ---- rule families ---------------------------------------------------
    def break_fast_rules(self, when: dt.datetime, cgm: float) -> None:
        w = self.fasting_window(when)
        if w is None or when.date() in self.state.broken_days:
            return
        if cgm < 70.0:
            self.state.broken_days[when.date()] = "hypo"
            self._log(when, cgm, "BF-1", "fast broken (hypoglycemia)")
        elif cgm > 300.0:
            self.state.broken_days[when.date()] = "hyper"
            self._log(when, cgm, "BF-3", "fast broken (hyperglycemia)")
        elif cgm <= 90.0:
            last = self.state.last_recheck_log
            if last is None or when - last >= dt.timedelta(hours=1):
                self.state.last_recheck_log = when
                self._log(when, cgm, "BF-2", "re-check within 1 h")

    def basal_factor(self, when: dt.datetime, cgm: float) -> float:
        arm = self.arm
        if not self.ramadan or arm.kind == "unchanged":
            return 1.0
        if arm.kind == "flat":
            return arm.flat_factor
        cut, hours = arm.adult_cut if self.population == "adult" else arm.youth_cut
        w = self.windows.get(when.date())
        rule = None
        factor = 1.0
        if w and w.iftar - dt.timedelta(hours=hours) <= when < w.iftar:
            factor = 1.0 - cut
            rule = "B-A1" if self.population == "adult" else "B-Y1"
        elif arm.rise > 0 and self._post_iftar(when):
            factor = 1.0 + arm.rise
            rule = "B-A2" if self.population == "adult" else "B-Y2"
        if rule != self.state.active_basal_rule:
            if rule is not None:
                self._log(when, cgm, rule, f"basal x{factor:.3f}")
            self.state.active_basal_rule = rule
        return factor
