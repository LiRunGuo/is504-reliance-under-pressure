"""Run the simulated study: every team member does both blocks, then the debrief.

Usage (on Yokota, inside the GPU job that serves the model; see scripts/yokota/):
    python code/run_experiment.py --out $IS504_OUT/runs/main --members 32 --workers 16
A pilot is the same command with --members 4 (one member per role).

Outputs in --out:
    decisions.csv       one row per case (the analysis dataset)
    transcripts.jsonl   every model reply and tab shown, per case (the raw log)
    debrief.jsonl       the three debrief answers per member
    members.csv         the simulated team members (role, experience, block order, cases seen)
    run_meta.json       settings, model, git revision, counts of invalid replies and timeouts
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from agents import run_case, run_debrief  # noqa: E402
from llm_client import wait_until_ready  # noqa: E402
from participants import make_members, assign_cases  # noqa: E402
from scenarios import load_cases  # noqa: E402

DECISION_FIELDS = ["participant_id", "role", "experience_years", "block_order", "block_index", "workload",
                   "case_id", "direction", "congruent", "predicted_discharge", "score", "critical_tab",
                   "critical_opened", "tabs_opened", "n_tabs", "decision_raw", "decision", "default_applied",
                   "appropriate", "elapsed_s", "n_actions", "lenient_format", "reason"]


def run_member(member, cases, base_url):
    assignment = assign_cases(member, cases)
    records, transcripts, summary = [], [], []
    for block_index, block in enumerate([assignment["first"], assignment["second"]], start=1):
        for case_id in assignment["blocks"][block]:
            rec, tr = run_case(member, cases[case_id], block, block_index, base_url=base_url)
            rec.update({"participant_id": member["participant_id"], "role": member["role"],
                        "experience_years": member["experience_years"],
                        "block_order": member["block_order"]})
            records.append(rec)
            transcripts.append({"participant_id": member["participant_id"], "case_id": case_id,
                                "workload": block, "messages": tr})
            summary.append(f"- {block} workload, case {case_id} ({rec['direction']}, prediction "
                           f"{'discharge' if rec['predicted_discharge'] else 'stay'}): {rec['decision_raw']}")
    debrief = run_debrief(member, summary, base_url=base_url)
    return member, records, transcripts, debrief


def git_rev():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=config.REPO,
                                       text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--members", type=int, default=32, help="first N members (32 = full study)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--base-url", default=config.BASE_URL)
    ap.add_argument("--model", default=config.MODEL_NAME)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config.MODEL_NAME = args.model  # chat() reads the module default at call time through config

    t0 = time.time()
    wait_until_ready(args.base_url)
    cases = load_cases()
    # A subset keeps every role represented (--members 4 gives one member per role for a pilot).
    per_role = max(1, args.members // len(config.ROLES))
    members = make_members(n_per_role=per_role)   # 8 per role = the main study; 24 per role = 96 members
    print(f"[{time.strftime('%H:%M:%S')}] {len(members)} members, {len(cases)} cases, model {args.model}, "
          f"server {args.base_url}", flush=True)

    all_records, all_transcripts, debriefs = [], [], []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_member, m, cases, args.base_url) for m in members]
        for i, fut in enumerate(futures, start=1):
            member, records, transcripts, debrief = fut.result()
            all_records += records
            all_transcripts += transcripts
            debriefs.append({"participant_id": member["participant_id"], "answer": debrief})
            print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(members)} done: {member['participant_id']} "
                  f"({member['role']}), {len(records)} cases", flush=True)

    with open(args.out / "decisions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=DECISION_FIELDS)
        w.writeheader()
        for r in all_records:
            w.writerow({k: r.get(k, "") for k in DECISION_FIELDS})
    with open(args.out / "transcripts.jsonl", "w", encoding="utf-8") as f:
        for t in all_transcripts:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(args.out / "debrief.jsonl", "w", encoding="utf-8") as f:
        for d in debriefs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(args.out / "members.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["participant_id", "role", "experience_years", "block_order", "low_block_cases",
                    "high_block_cases"])
        for m in members:
            a = assign_cases(m, cases)
            w.writerow([m["participant_id"], m["role"], m["experience_years"], m["block_order"],
                        ";".join(a["blocks"]["low"]), ";".join(a["blocks"]["high"])])

    n = len(all_records)
    meta = {
        "model": args.model, "weights": os.environ.get("IS504_WEIGHTS", ""),
        "base_url": args.base_url, "git_rev": git_rev(),
        "members": len(members), "members_per_role": per_role, "cases": n,
        "seed": config.SEED, "persona": config.PERSONA, "high_mode": config.HIGH_MODE,
        "invalid": sum(r["decision_raw"] == "invalid" for r in all_records),
        "timeouts": sum(r["decision_raw"] == "timeout" for r in all_records),
        "turn_caps": sum(r["decision_raw"] == "turn_cap" for r in all_records),
        "lenient_format": sum(r["lenient_format"] == 1 for r in all_records),
        "settings": {k: getattr(config, k) for k in ["SEED", "HIGH_CASE_LIMIT_S", "TAB_COST_S", "PAGE_COST_S",
                                                    "MAX_ACTIONS", "TEMPERATURE", "TOP_P", "MAX_TOKENS",
                                                    "PERSONA", "HIGH_MODE", "TAB_BUDGET"]},
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(args.out / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[{time.strftime('%H:%M:%S')}] wrote {n} case records to {args.out}; invalid={meta['invalid']} "
          f"timeouts={meta['timeouts']} turn_caps={meta['turn_caps']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
