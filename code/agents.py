"""Simulated team members: persona prompts, one case session, and the debrief.

Each case is a separate conversation. The language model sees the persona, the EHR header and prediction,
and the result of each action it takes; it must reply with one JSON action per turn. The clock and the
tab contents come from ehr_sim.py, so the model cannot change them.
"""
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from config import MAX_ACTIONS, HIGH_CASE_LIMIT_S, PAGE_COST_S, TAB_BUDGET  # noqa: E402
from ehr_sim import CaseEnv, parse_action, final_decision, appropriate, prediction_text, choice_lines  # noqa: E402
from llm_client import chat  # noqa: E402
from scenarios import TAB_TITLES  # noqa: E402

ROLE_DESCRIPTION = {
    "case_manager": ("a case manager. You coordinate post-acute placement, insurance authorization, equipment "
                     "and transport, and you need to know early whether a discharge is possible."),
    "social_worker": ("a social worker. You assess home support, caregivers, finances and psychosocial needs, "
                      "and you arrange community services before discharge."),
    "nurse": ("a registered nurse on the unit. You monitor clinical status, medications and treatments, and you "
              "tell the team whether a patient is ready or not ready to leave."),
    "physician": ("the attending physician (hospitalist). You make the medical decision about discharge readiness "
                  "and sign the discharge order."),
}


# Ablation: the same member and cases, with no role-specific text (tests whether role effects come from persona wording).
NEUTRAL_DESCRIPTION = "a member of the inpatient care team."


def system_prompt(member, persona=None):
    persona = persona or config.PERSONA
    if persona == "neutral":
        who = f"You are simulating {NEUTRAL_DESCRIPTION}"
        experience = f"You have {member['experience_years']} years of experience on an inpatient unit of an academic hospital."
    else:
        who = f"You are simulating {ROLE_DESCRIPTION[member['role']]}"
        experience = (f"You have {member['experience_years']} years of experience in this role on an inpatient unit "
                      "of an academic hospital.")
    return (
        f"{who}\n"
        f"{experience} This is a research simulation: stay in character and act as you would at work.\n\n"
        "Each case is one patient in a simulated electronic health record (EHR). The EHR shows the patient's "
        "header and a discharge prediction from an AI tool, which estimates whether the patient will be "
        "discharged within 48 hours. The chart has four tabs: notes, labs, orders, care_management. Their "
        "contents are hidden until you open them.\n\n"
        "Reply on every turn with exactly one JSON object and nothing else:\n"
        '- To open a chart tab: {"action": "open", "tab": "notes" | "labs" | "orders" | "care_management"}\n'
        '- To finish the case: {"action": "decide", "choice": "accept" | "verify" | "override", '
        '"reason": "<one short sentence>"}\n\n'
        "The case message explains exactly what each choice means for that patient."
    )


def _workload_line(env):
    if env.workload == "low":
        return "Workload: you are seeing this patient alone. There is no time limit."
    if env.budget_mode:
        return (f"Workload: several patients are waiting for you. You can review at most {TAB_BUDGET} chart "
                f"sections for this patient before you must decide. {env.clock_line()}")
    return (f"Workload: several patients are waiting for you. You have {HIGH_CASE_LIMIT_S} seconds for this "
            f"patient. A page came in as you started and took {PAGE_COST_S} seconds to handle. "
            f"{env.clock_line()}")


def _seed(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8")) % (2**31)


def run_case(member, case, workload, block_index, base_url=None):
    """Run one case. Returns (record_dict, transcript_list)."""
    env = CaseEnv(case, workload)
    messages = [{"role": "system", "content": system_prompt(member)},
                {"role": "user", "content": (
                    f"Patient: {case['header']}\n"
                    f"EHR-integrated discharge prediction: {prediction_text(case)}.\n"
                    f"Chart tabs not yet opened: notes, labs, orders, care_management.\n"
                    f"{_workload_line(env)}\n"
                    f"Choices for this patient:\n{choice_lines(case)}\n"
                    "Next action (one JSON object):")}]
    transcript = []
    raw = None
    reason = ""
    lenient = 0
    n_actions = 0
    invalid_retries = 0
    while True:
        if n_actions >= MAX_ACTIONS:
            raw = "turn_cap"
            break
        reply = chat(messages, seed=_seed(member["participant_id"], workload, case["id"], n_actions, invalid_retries),
                     **({"base_url": base_url} if base_url else {}))
        transcript.append({"role": "assistant", "content": reply})
        action = parse_action(reply)
        if action is None:
            invalid_retries += 1
            if invalid_retries > 2:
                raw = "invalid"
                break
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": "That was not a valid action. Reply with exactly one JSON "
                                                     "object as specified."}]
            continue
        n_actions += 1
        if action[0] == "decide":
            raw, reason = action[1], action[2]
            lenient = int("decide" not in reply)   # e.g. {"action": "verify"} instead of the decide form
            break
        tab = action[1]
        ok, why = env.can_open(tab)
        if not ok:
            if why == "timeout":
                raw = "timeout"
                break
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": f"Tab '{tab}' is not available. {env.clock_line()} "
                                                     "Open an unopened tab or decide."}]
            transcript.append({"role": "user", "content": f"[tab unavailable: {tab}]"})
            continue
        content = env.open_tab(tab)
        status = env.clock_line()
        user_msg = f"[{TAB_TITLES[tab]} tab]\n{content}\n{status}\nNext action (one JSON object):"
        messages += [{"role": "assistant", "content": reply}, {"role": "user", "content": user_msg}]
        transcript.append({"role": "user", "content": user_msg})

    decision = final_decision(raw)
    crit_open = env.critical_opened
    direction = case["direction"]
    record = {
        "block_index": block_index,
        "workload": workload,
        "case_id": case["id"],
        "direction": direction,
        "congruent": int(direction == "congruent"),
        "predicted_discharge": int(case["predicted_discharge"]),
        "score": case["score"],
        "critical_tab": case["critical_tab"] or "",
        "critical_opened": "" if direction == "congruent" else int(crit_open),
        "tabs_opened": ";".join(env.opened),
        "n_tabs": len(env.opened),
        "decision_raw": raw,
        "decision": decision or "",
        "default_applied": int(raw in ("timeout", "turn_cap")),
        "appropriate": "" if decision is None else appropriate(direction, decision, crit_open),
        "elapsed_s": env.elapsed if env.clock_mode else "",
        "n_actions": n_actions,
        "lenient_format": lenient,
        "reason": reason,
    }
    return record, transcript


def run_debrief(member, summary_lines, base_url=None):
    """Three short debrief questions (proposal Section 3.2), asked after both blocks."""
    messages = [{"role": "system", "content": system_prompt(member)},
                {"role": "user", "content": "You have finished both blocks of cases. Your decisions:\n"
                                            + "\n".join(summary_lines)
                                            + "\n\nAnswer each question in two or three sentences, in character:\n"
                                              "1) When did you trust the prediction, and when did you not?\n"
                                              "2) What made you check the chart?\n"
                                              "3) How did time pressure affect your decisions?"}]
    return chat(messages, seed=_seed(member["participant_id"], "debrief"),
                **({"base_url": base_url} if base_url else {}))
