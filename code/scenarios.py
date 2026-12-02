"""Load the fictional case bank and check that it is usable.

Run `python code/scenarios.py` to validate the bank. For each conflicting case the key evidence must appear
in the critical tab and nowhere else, otherwise verifying the critical tab would not be a meaningful test.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import SCENARIOS_PATH, CONGRUENT_PER_BLOCK, OPTIMISTIC_PER_BLOCK, PESSIMISTIC_PER_BLOCK  # noqa: E402

TABS = ["notes", "labs", "orders", "care_management"]
TAB_TITLES = {"notes": "Notes", "labs": "Labs", "orders": "Orders", "care_management": "Care management"}


def load_cases(path=SCENARIOS_PATH):
    with open(path, encoding="utf-8") as f:
        return {c["id"]: c for c in json.load(f)["cases"]}


def validate(cases):
    problems = []
    for cid, c in cases.items():
        if set(c["tabs"]) != set(TABS):
            problems.append(f"{cid}: tabs must be exactly {TABS}")
        if c["direction"] == "congruent":
            if c["critical_tab"] is not None:
                problems.append(f"{cid}: congruent case should have no critical tab")
            continue
        ct, ev = c["critical_tab"], c["key_evidence"]
        if ct not in TABS or not ev:
            problems.append(f"{cid}: conflict case needs critical_tab and key_evidence")
            continue
        if ev not in c["tabs"][ct]:
            problems.append(f"{cid}: key_evidence not found in critical tab '{ct}'")
        for other in TABS:
            if other != ct and ev in c["tabs"][other]:
                problems.append(f"{cid}: key_evidence also appears in '{other}' (not discoverable only once)")
        # prediction must contradict the chart: optimistic predicts discharge, pessimistic predicts a stay
        if c["direction"] == "optimistic" and not c["predicted_discharge"]:
            problems.append(f"{cid}: optimistic case should predict discharge")
        if c["direction"] == "pessimistic" and c["predicted_discharge"]:
            problems.append(f"{cid}: pessimistic case should predict no discharge")
    return problems


def by_direction(cases):
    out = {"congruent": [], "optimistic": [], "pessimistic": []}
    for cid, c in sorted(cases.items()):
        out[c["direction"]].append(cid)
    return out


if __name__ == "__main__":
    cases = load_cases()
    counts = {k: len(v) for k, v in by_direction(cases).items()}
    print(f"cases: {len(cases)}  by direction: {counts}")
    print(f"needed per participant (2 blocks): congruent {2*CONGRUENT_PER_BLOCK}, optimistic "
          f"{2*OPTIMISTIC_PER_BLOCK}, pessimistic {2*PESSIMISTIC_PER_BLOCK}")
    problems = validate(cases)
    if problems:
        print("PROBLEMS:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    print("validation: OK (key evidence discoverable only in the critical tab)")
