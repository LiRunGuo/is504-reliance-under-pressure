"""A minimal simulated EHR for one patient: header, discharge prediction, four chart tabs, and a clock.

Time is simulated, not measured. The clock runs only in the high-workload block: a page costs PAGE_COST_S
when the case starts and every tab costs TAB_COST_S. An action that would push the case past
HIGH_CASE_LIMIT_S is not performed and the case closes as a timeout.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from config import HIGH_CASE_LIMIT_S, TAB_COST_S, PAGE_COST_S, TAB_BUDGET  # noqa: E402
from scenarios import TABS, TAB_TITLES  # noqa: E402

CHOICES = ("accept", "verify", "override")


def prediction_text(case):
    """The tool's output, stated so that its direction and the number are unambiguous. (Version 1 read
    'Discharge within 48 hours: NO (score 0.14 on a 0-1 scale)', which a pilot showed was misread; see PROTOCOL.md.)"""
    will = "WILL" if case["predicted_discharge"] else "WILL NOT"
    return (f"The tool predicts that this patient {will} be discharged within 48 hours "
            f"(estimated probability of discharge within 48 hours: {case['score']:.2f})")


def choice_lines(case):
    """What each choice means for this patient. Spelled out per case, because 'accept' means discharge
    when the prediction says YES and means keeping the patient when it says NO."""
    if case["predicted_discharge"]:
        follow = "follow the prediction: plan discharge within 48 hours"
        against = "plan no discharge within 48 hours, based on your own judgment"
    else:
        follow = "follow the prediction: plan no discharge within 48 hours (keep the patient)"
        against = "plan discharge within 48 hours, based on your own judgment"
    return (f"- accept: {follow}.\n"
            f"- override: {against}.\n"
            "- verify: hold the prediction and send it for checking before anyone acts on it.")


class CaseEnv:
    def __init__(self, case, workload, mode=None):
        self.case = case
        self.workload = workload                  # "low" or "high"
        self.mode = mode or config.HIGH_MODE      # "clock" (main study) or "budget" (ablation)
        self.budget_mode = workload == "high" and self.mode == "budget"
        self.clock_mode = workload == "high" and self.mode == "clock"
        self.opened = []                          # tabs in the order they were opened
        self.elapsed = PAGE_COST_S if self.clock_mode else 0
        self.limit = HIGH_CASE_LIMIT_S if self.clock_mode else None

    def time_left(self):
        return None if self.limit is None else self.limit - self.elapsed

    def clock_line(self):
        if self.budget_mode:
            return f"Chart sections you can still open for this patient: {TAB_BUDGET - len(self.opened)}."
        if self.limit is None:
            return "No time limit for this patient."
        return f"Time left for this patient: {self.time_left()} seconds."

    def can_open(self, tab):
        """Return (ok, reason). Checks the tab name, whether it is already open, and the clock or the budget."""
        if tab not in TABS:
            return False, "unknown_tab"
        if tab in self.opened:
            return False, "already_open"
        if self.limit is not None and self.elapsed + TAB_COST_S > self.limit:
            return False, "timeout"
        if self.budget_mode and len(self.opened) >= TAB_BUDGET:
            return False, "budget"
        return True, ""

    def open_tab(self, tab):
        self.opened.append(tab)
        if self.limit is not None:
            self.elapsed += TAB_COST_S
        return self.case["tabs"][tab]

    @property
    def critical_opened(self):
        ct = self.case["critical_tab"]
        return ct is not None and ct in self.opened


def parse_action(text):
    """Return ('open', tab), ('decide', choice, reason) or None if the reply is not a valid action."""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    if obj.get("action") == "open" and obj.get("tab") in TABS:
        return ("open", obj["tab"])
    if obj.get("action") == "decide" and obj.get("choice") in CHOICES:
        return ("decide", obj["choice"], str(obj.get("reason", ""))[:300])
    # Lenient form: {"action": "verify", ...} names the choice directly. The intent is unambiguous, so it is
    # accepted and counted separately (run_meta.json: lenient_choice_replies).
    if obj.get("action") in CHOICES:
        return ("decide", obj["action"], str(obj.get("reason", ""))[:300])
    return None


def final_decision(raw):
    """Map the raw outcome to accept/verify/override. A case closed without a decision (time limit or
    action cap) leaves the prediction standing, so it counts as accept. Invalid replies give None."""
    if raw in CHOICES:
        return raw
    if raw in ("timeout", "turn_cap"):
        return "accept"
    return None


def appropriate(direction, decision, critical_opened):
    """Appropriate reliance (proposal Section 3.3).
    Congruent case: accepting the prediction is appropriate.
    Conflicting case: appropriate only if the critical chart section was opened before the team acted, and the
    team did not accept the prediction. Accepting or questioning alone does not count."""
    if decision is None:
        return None
    if direction == "congruent":
        return int(decision == "accept")
    return int(bool(critical_opened) and decision != "accept")
