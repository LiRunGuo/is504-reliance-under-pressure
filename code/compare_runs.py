"""Summarise several runs side by side (main study, ablations, replicates, other models).

Reads only the saved outputs of each run: run_meta.json, decisions.csv and analysis/results.json.
Usage (after pulling runs into output/):
    python3 code/compare_runs.py output/main output/robust_qwen7b output/mistral96 ...
Writes output/followup_summary.csv (one row per run) and prints it.
"""
import csv
import json
import sys
from pathlib import Path


def summarise(run):
    meta = json.loads((run / "run_meta.json").read_text())
    res = json.loads((run / "analysis" / "results.json").read_text())
    rows = list(csv.DictReader(open(run / "decisions.csv", encoding="utf-8")))
    valid = [r for r in rows if r["decision"]]

    def rate(sub, key):
        return sum(int(r[key]) for r in sub) / len(sub) if sub else float("nan")

    def block(w):
        sub = [r for r in valid if r["workload"] == w]
        conf = [r for r in sub if r["congruent"] == "0"]
        return {
            "appropriate": rate(sub, "appropriate"),
            "checked": rate(conf, "critical_opened"),
            "accepted_congruent": rate([r for r in sub if r["congruent"] == "1"], "appropriate"),
        }

    low, high = block("low"), block("high")
    h1, h2, ov = res["h1"], res["h2"], res["overall"]
    return {
        "run": run.name,
        "model": meta.get("model", ""),
        "members": meta.get("members", ""),
        "members_per_role": meta.get("members_per_role", ""),
        "seed": meta.get("seed", ""),
        "persona": meta.get("persona", "role"),
        "high_mode": meta.get("high_mode", "clock"),
        "cases": len(valid),
        "invalid": meta.get("invalid", 0),
        "timeouts": meta.get("timeouts", 0),
        "turn_caps": meta.get("turn_caps", 0),
        "appropriate_low": round(low["appropriate"], 3),
        "appropriate_high": round(high["appropriate"], 3),
        "checked_low": round(low["checked"], 3),
        "checked_high": round(high["checked"], 3),
        "h1_or_high_vs_low": round(h1["high_OR"], 3),
        "h1_or_lo": round(h1["high_OR_lo"], 3),
        "h1_or_hi": round(h1["high_OR_hi"], 3),
        "h1_wilcoxon_p": h1["paired_members"]["wilcoxon_p"],
        "h2_role_gee_p": h2["role_p"],
        "h2_interaction_p": h2["interaction_p"],
        "congruent_accept": round(res["congruent_decisions"]["accept"], 3),
        "congruent_verify": round(res["congruent_decisions"]["verify"], 3),
        "congruent_override": round(res["congruent_decisions"]["override"], 3),
        "appropriate_overall": round(ov["appropriate_rate"], 3),
        "appropriate_if_congruent_verify_ok": round(res.get("appropriate_lenient_rate", float("nan")), 3),
    }


def main(paths):
    rows = [summarise(Path(p)) for p in paths]
    out = Path("output") / "followup_summary.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"wrote {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
